"""Discrete legal placement moves for the controlled Phase 2 comparison."""

from collections import defaultdict
from itertools import product
from math import hypot
from time import monotonic

from shapely.geometry import box
from shapely.ops import unary_union

from .._geometry import courtyard_world, pad_center_world, pose_digest
from ..eval._intent_eval import primitive_evaluation
from ..eval.auditor import AuditReportV2, _outline, _placement_checks, _record_defect_geometry
from ..eval.copper import _pad_copper, nearby_copper
from ..protocol import (
    BBox2D, ComponentPoseV2, EngineCapabilities, PlacementEngineV2, PlacementPlanV2, resolve_mobility_policies,
)
from ..protocol.constraints import policy_fixed_ids
from ..protocol.rules import resolve_effective_rules
from ..waivers import effective_contract
from .channel_graph import build_channel_graph, current_cuts, price_channel_congestion
from .mating import plug_access_clear, resolve_edge_locks
from .topology import evaluate_port_inversions, rotate_rigid_group


def pose_map(board, placement):
    return {c.id: ComponentPoseV2.from_component(c) for c in board.components} | {
        p.comp_id: p for p in (placement.poses if placement is not None else ())
    }


def component_refs(board):
    return {ref: c.id for c in board.components for ref in (c.designator, c.id)}


def fixed_components(board, contract, *, movable_edges=()):
    refs = component_refs(board)
    policies = resolve_mobility_policies(board, contract)
    return {c.id for c in board.components if c.locked} | {
        refs[lock.comp_ref] for lock in contract.spatial_locks
        if lock.comp_ref in refs and (lock.lock_type == "fixed" or
            lock.lock_type == "board_edge" and refs[lock.comp_ref] not in movable_edges)
    } | policy_fixed_ids(contract, refs, policies)


def elastic_members(board, contract, group):
    """Only legacy candidates require a template offset and hull contact."""
    refs = component_refs(board)
    policies = resolve_mobility_policies(board, contract)
    members = {refs[r] for r in group.members if r in refs}
    anchor = group.anchor_ref or next((r for r, v in sorted(group.template_offsets_mm.items())
                                      if v == (0, 0, 0)), "")
    protected = fixed_components(board, contract) | {refs.get(anchor)}
    core = {refs.get(r) for r in group.core_locked_members}
    parts = {c.id: c for c in board.components if c.id in members}
    eligible = {i for i in members - protected
                if group.supports_elastic_shift(parts[i].designator, policies.get(i))}
    explicit = eligible & policies.keys()
    legacy = {i for i in eligible - explicit - core
              if i in group.template_offsets_mm or parts[i].designator in group.template_offsets_mm}
    if not legacy:
        return explicit
    shapes = {i: courtyard_world(c, ComponentPoseV2.from_component(c)) for i, c in parts.items()}
    hull = unary_union(list(shapes.values())).convex_hull.boundary
    return explicit | {i for i in legacy if shapes[i].distance(hull) < 1e-7}


def translate(placement, members, dx, dy):
    return placement.model_copy(update={"poses": [
        pose.model_copy(update={"x_mm": pose.x_mm + dx, "y_mm": pose.y_mm + dy})
        if pose.comp_id in members else pose for pose in placement.poses
    ]})


def rotate_component(placement, member, angle):
    return placement.model_copy(update={"poses": [
        pose.model_copy(update={"angle_deg": (pose.angle_deg + angle) % 360})
        if pose.comp_id == member else pose for pose in placement.poses
    ]})


def movable_blocks(board, contract, target_nets=None):
    refs = component_refs(board)
    fixed = fixed_components(board, contract)
    policies = resolve_mobility_policies(board, contract)
    relevant = {c.id for c in board.components if target_nets is None or any(
        p.net in target_nets for p in c.pads
    )}
    grouped = set()
    for group in contract.module_groups:
        if group.mode != "rigid":
            continue
        members = {refs[ref] for ref in group.members if ref in refs}
        grouped.update(members)
        if members & relevant and not members & fixed:
            yield group, members
    grouped.difference_update(i for i, p in policies.items() if p.mode == "free")
    grouped.update(i for i, p in policies.items() if p.mode == "rigid_member")
    for ref in sorted(relevant - fixed - grouped):
        yield None, {ref}


def cut_boxes(request):
    refs = component_refs(request.board)
    previous = pose_map(request.board, request.previous_placement)
    for cut in request.benders_cuts:
        box = {}
        for ref in cut.witness.blocking_comp_ids:
            if ref not in refs:
                raise ValueError(f"Unknown blocking component {ref}")
            p = previous[refs[ref]]
            box[p.comp_id] = cut.blocking_poses.get(ref, cut.blocking_poses.get(
                p.comp_id, (p.x_mm, p.y_mm, p.angle_deg)))
        yield cut.witness, box


class PlacementScorer:
    def __init__(self, request):
        from ..placer.packing import preserved_via_bounds

        self.board, self.contract = request.board, effective_contract(request.board, request.contract)
        self.request = request
        if request.benders_cuts:
            valid = current_cuts(self.board, self.contract, request.previous_placement, request.benders_cuts)
            self.request = request.model_copy(update={"benders_cuts": valid})
        self._via_obstacles = [box(*bounds) for bounds in preserved_via_bounds(self.board)]
        self.mobility = resolve_mobility_policies(self.board, self.contract)
        self.outline, self.cutouts = _outline(self.board)
        locks = resolve_edge_locks(self.board, self.contract.spatial_locks, self.outline)
        self.contract = self.contract.model_copy(update={"spatial_locks": locks})
        refs = component_refs(self.board)
        self.mating = {refs[l.comp_ref]: l for l in locks
                       if l.lock_type == "board_edge" and l.facing == "OUTWARD" and l.mating_clearance_mm
                       and l.comp_ref in refs}
        rules = resolve_effective_rules(self.board, self.contract)
        # Synthetic IR with no fabrication metadata uses a 0.25 mm land
        # envelope. Native jobs require at least the full 10 mil setback.
        self.edge_gap = max(rules.copper_to_edge_mm, .254 if self.board.native_rules else .25,
                            rules.native_edge_mm)
        self.pad_gap = max(.20, self.board.default_clearance_mm, rules.native_contact_mm)
        self._fixed = fixed_components(self.board, self.contract)
        self._fixed.difference_update(self.mating)
        self._anchors = {refs[h.comp_ref]: h for h in self.contract.anchor_hints if h.comp_ref in refs}
        self._prior = pose_map(self.board, request.previous_placement) if (
            self._anchors and request.previous_placement and (request.local_window or request.iteration)
        ) else {}
        self._edge_boundary = self.outline.boundary if self.outline is not None else None
        self._pose_keys = {}
        self._courtyards = {}
        self._copper = {}
        self._channel_cache = {}
        self.pads = {}
        narrowed = {e.net for e in request.target_endpoints}
        explicit = {(e.comp_id, e.pad_number, e.pad_id, e.net) for e in request.target_endpoints}
        for comp in self.board.components:
            for pad in comp.pads:
                key = comp.id, pad.pad_number, pad.pad_id, pad.net
                if (pad.net in narrowed and key not in explicit and (*key[:2], "", key[-1]) not in explicit):
                    continue
                if pad.net and (request.target_nets is None or pad.net in request.target_nets):
                    self.pads[key] = pad

    def rotation_allowed(self, members):
        return all(self.mobility[i].allowed_rotation for i in members if i in self.mobility)

    def mating_legal(self, poses, courtyards=None, *, rigid_fallback=False):
        if not self.mating:
            return True
        if self.outline is None:
            return False
        if courtyards is None:
            courtyards = {c.id: courtyard_world(c, poses[c.id]) for c in self.board.components}
        # An internally conflicting rigid template cannot be repaired by
        # translation. Only a retained source pose can use its fallback inset.
        inset = {}
        if rigid_fallback:
            refs = component_refs(self.board)
            for group in self.contract.module_groups:
                if group.mode == "rigid" and group.allow_edge_fallback_elastic:
                    inset.update((refs.get(ref), group.edge_fallback_tolerance_mm) for ref in group.members)
        return all(plug_access_clear(c, poses[c.id], self.mating[c.id], courtyards, poses, self.outline,
                                     max_inset=inset.get(c.id, .02))
                   for c in self.board.components if c.id in self.mating)

    def legal(self, plan, unlocks=(), affected_nets=None, *, source_audit=None):
        poses = pose_map(self.board, plan)
        for i, hint in self._anchors.items():
            if i in self._fixed:
                continue
            pose = poses[i]
            if (hint.lock_rotation and hint.angle_deg is not None and i not in self.mating
                    and self.rotation_allowed([i]) and abs((pose.angle_deg-hint.angle_deg+180)%360-180) > 1e-6):
                return False
            if i in self._prior:
                prior = self._prior[i]
                radius = max(hint.radius_mm, hypot(prior.x_mm-hint.x_mm, prior.y_mm-hint.y_mm))
                if hypot(pose.x_mm-hint.x_mm, pose.y_mm-hint.y_mm) > radius + 1e-6:
                    return False
        # Keep only the last pose per component. Recheck all spatial pairs with
        # the auditor's and nearby_copper's STRtrees, including unchanged defects.
        for comp in self.board.components:
            pose = poses[comp.id]
            key = pose.x_mm, pose.y_mm, pose.angle_deg, pose.layer
            if self._pose_keys.get(comp.id) != key:
                courtyard = courtyard_world(comp, pose)
                if any(courtyard.intersects(hole) for hole in self._via_obstacles):
                    return False
                self._courtyards[comp.id] = courtyard
                self._copper.pop(comp.id, None)
                self._pose_keys[comp.id] = key
        if not self.mating_legal(poses, self._courtyards):
            return False
        # Seed fallback, local improvements and alignment can bypass the CP model.
        # Recheck hard templates and exact distances on their resulting world poses.
        for item in self.contract.intents:
            if item.strength in ("H0", "H1") and item.kind != "region_constraint":
                evidence = primitive_evaluation(item, self.board, poses, self._courtyards)
                if evidence.status != "SATISFIED":
                    return False
        report = AuditReportV2()
        _placement_checks(self.board, self.board, poses, self.contract, self.outline, self.cutouts, report, unlocks,
                          courtyards=self._courtyards)
        if report.lexicographic_key()[:2] != (0, 0):
            if source_audit is None:
                return False
            _record_defect_geometry(report, poses, ())
            changes = report.compare_defects(source_audit)
            if changes.new or changes.worsened:
                return False
        # Defer pad construction until after courtyard/lock rejection.
        missing = [c for c in self.board.components if c.id not in self._copper]
        if missing:
            changed = self.board.model_copy(update={"components": missing})
            by_component = {c.id: [] for c in missing}
            for pad in _pad_copper(changed, poses):
                by_component[pad.endpoint[0]].append(pad)
            self._copper.update(by_component)
        pads = [pad for c in self.board.components for pad in self._copper[c.id]]
        fixed = self._fixed.difference(unlocks)
        for pad in pads:
            if not pad.layers or pad.endpoint[0] in fixed:
                continue
            if self.outline is not None and (not self.outline.covers(pad.geometry)
                    or pad.geometry.distance(self._edge_boundary) < self.edge_gap - 1e-8):
                return False
            if not self.cutouts.is_empty and pad.geometry.distance(self.cutouts) < self.edge_gap - 1e-8:
                return False
        for a, b, _ in nearby_copper(pads, self.pad_gap):
            first, second = pads[a], pads[b]
            if first.net == second.net:
                continue
            i, j = first.endpoint[0], second.endpoint[0]
            if i != j and (i not in fixed or j not in fixed):
                if first.geometry.distance(second.geometry) < self.pad_gap - 1e-8:
                    return False
            elif first.geometry.intersects(second.geometry):
                return False
        for witness, blocked in cut_boxes(self.request):
            if blocked and all(abs(poses[i].x_mm - x) <= .25 and abs(poses[i].y_mm - y) <= .25
                               and abs((poses[i].angle_deg - a + 180) % 360 - 180) < 1e-6
                               for i, (x, y, a) in blocked.items()):
                return False
            if (witness.pose_digest and witness.blocking_comp_ids
                    and witness.pose_digest == pose_digest(poses, witness.blocking_comp_ids)):
                return False
        return True

    def positions(self, plan):
        poses = pose_map(self.board, plan)
        return {key: pad_center_world(pad, poses[key[0]]) for key, pad in self.pads.items()}

    @staticmethod
    def hpwl(positions):
        points = defaultdict(list)
        for key, point in positions.items():
            points[key[-1]].append((point.x, point.y))
        return sum(max(xs) - min(xs) + max(ys) - min(ys) for xs, ys in
                   (tuple(zip(*group)) for group in points.values()))

    def decoupling_score(self, positions):
        unambiguous = defaultdict(list)
        for (comp, pin, _, net), point in positions.items():
            unambiguous[comp, pin, net].append(point)

        def center(endpoint):
            key = endpoint.comp_id, endpoint.pad_number, endpoint.net
            if endpoint.pad_id:
                return positions.get((*key[:2], endpoint.pad_id, key[-1]))
            matches = unambiguous[key]
            return matches[0] if len(matches) == 1 else None

        excess = total = 0.0
        for pair in self.contract.decoupling:
            if not pair.cap_endpoint or not pair.target_endpoint:
                continue
            ends = [center(e) for e in (pair.cap_endpoint, pair.target_endpoint)]
            if all(p is not None for p in ends):
                length = ends[0].distance(ends[1])
                total += length
                excess += max(0, length - pair.max_dist_mm)
        return excess, total

    def coarse(self, plan):
        inversions = evaluate_port_inversions(self.board, plan, self.contract, self.request.target_nets,
                                             target_endpoints=self.request.target_endpoints)
        positions = self.positions(plan)
        excess, decoupling = self.decoupling_score(positions)
        return inversions.polarity_crossings, round(excess, 8), (
            inversions.inversions + 0.03 * self.hpwl(positions) + 0.12 * decoupling
        )

    def channel_score(self, plan, window: BBox2D | None = None):
        key = pose_digest(plan.poses), window.bounds if window is not None else None
        if key in self._channel_cache:
            return self._channel_cache[key]
        graph = build_channel_graph(self.board, plan, self.contract, self.request.target_nets,
                                    target_endpoints=self.request.target_endpoints, window=window)
        pricing = price_channel_congestion(graph)
        disconnected = sum(w.demand_mm for w in pricing.witnesses if w.witness_id.startswith("corridor:"))
        value = sum(load.overflow_mm for load in pricing.loads) + disconnected + len(graph.unavailable_ports) * 0.2
        self._channel_cache[key] = value
        return value


class HPWLOnlyPlacerV2(PlacementEngineV2):
    """A deterministic translation-only wirelength baseline."""

    def describe(self):
        return EngineCapabilities(engine_name="hpwl_only_placer", engine_version="0.2.0", role="placement",
                                  supports_polygon_regions=True, supports_typed_endpoints=True,
                                  supports_rigid_rotation=True, supports_benders_cuts=True)

    def place(self, request):
        deadline = monotonic() + request.time_budget_s if request.time_budget_s else float("inf")
        scorer = PlacementScorer(request)
        plan = request.previous_placement or PlacementPlanV2.from_board(request.board)
        score = scorer.hpwl(scorer.positions(plan))
        for _, members in movable_blocks(request.board, request.contract, request.target_nets):
            if monotonic() >= deadline:
                break
            for step in (0.75, 0.35):
                best, best_score = plan, score
                for x, y in product((-step, 0.0, step), repeat=2):
                    if not (x or y):
                        continue
                    candidate = translate(plan, members, x, y)
                    value = scorer.hpwl(scorer.positions(candidate))
                    if value < best_score - 1e-8 and scorer.legal(candidate):
                        best, best_score = candidate, value
                plan, score = best, best_score
        return plan.model_copy(update={"engine_name": self.describe().engine_name,
                                       "iteration": request.iteration, "score": score})


class PortChannelPlacerV2(HPWLOnlyPlacerV2):
    """Select legal rotations and short moves with topology, decoupling and capacity costs."""

    def describe(self):
        return super().describe().model_copy(update={"engine_name": "port_channel_placer"})

    def place(self, request):
        deadline = monotonic() + request.time_budget_s if request.time_budget_s else float("inf")
        scorer = PlacementScorer(request)
        plan = request.previous_placement or PlacementPlanV2.from_board(request.board)
        score = scorer.coarse(plan)
        for group, members in movable_blocks(request.board, request.contract, request.target_nets):
            if monotonic() >= deadline:
                break
            candidates = []
            if (group is None or group.allow_rotation) and scorer.rotation_allowed(members):
                candidates.extend(rotate_rigid_group(request.board, plan, group, angle) if group else
                                  rotate_component(plan, next(iter(members)), angle) for angle in (90, 180, 270))
            candidates.extend(translate(plan, members, x, y)
                              for x, y in ((0.5, 0), (0, 0.5), (-0.5, 0), (0, -0.5)))
            for pair in request.contract.decoupling:
                cap, target = pair.cap_endpoint, pair.target_endpoint
                if not cap or not target or cap.comp_id not in members or target.comp_id in members:
                    continue
                points = scorer.positions(plan)
                a, b = [points.get((e.comp_id, e.pad_number, e.pad_id, e.net)) for e in (cap, target)]
                if a is not None and b is not None:
                    dx, dy = b.x - a.x, b.y - a.y
                    factor = 0.5 / max(0.5, hypot(dx, dy))
                    candidates.append(translate(plan, members, dx * factor, dy * factor))
            legal = [(value, candidate) for candidate in candidates
                     if (value := scorer.coarse(candidate)) < score and scorer.legal(candidate)]
            if legal:
                value, best = min(legal, key=lambda item: item[0])
                if value[:2] < score[:2]:
                    plan, score = best, value
                else:
                    # Reserve exact channel scoring for the two best coarse placements.
                    poses_a, poses_b = pose_map(request.board, plan), pose_map(request.board, best)
                    pts = [(p.x_mm, p.y_mm) for i in members for p in (poses_a[i], poses_b[i])]
                    xs, ys = zip(*pts)
                    local_win = BBox2D.from_bounds((min(xs) - 6, min(ys) - 6, max(xs) + 6, max(ys) + 6))
                    old_overflow = scorer.channel_score(plan, window=local_win)
                    new_overflow = scorer.channel_score(best, window=local_win)
                    if (*value[:2], value[2] + new_overflow) < (*score[:2], score[2] + old_overflow):
                        plan, score = best, value
        return plan.model_copy(update={"engine_name": self.describe().engine_name,
                                       "iteration": request.iteration, "score": score[2]})
