"""Bounded counterfactual placement and routing trials."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from hashlib import blake2s
from math import hypot
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

from ..protocol.rules import routable_layers
from .._geometry import courtyard_world, pad_center_world, pose_digest, silkscreen_overlaps
from .._timing import accumulate, measure
from ..eval import AuditReportV2, audit_board_v2
from ..eval._manufacturing import digest
from .hotspots import FairScheduler, conflict_clusters, priority as witness_priority
from ..planner.channel_graph import build_channel_graph, price_channel_congestion
from ..planner.placement import (
    HPWLOnlyPlacerV2, PlacementScorer, PortChannelPlacerV2, component_refs, elastic_members, movable_blocks,
    resolve_mobility_policies,
    pose_map, rotate_component, translate,
)
from ..planner.topology import assign_layer_hints, port_face_misalignments, rank_port_orientations, rotate_rigid_group
from ..protocol import (
    BBox2D, BendersCut, ConflictWitness, Contractv2, EquityWaiver, PlacementPlanV2, PlacementRequestV2, RoutingOutputV2,
    RoutingRequestV2, RoutingResultV2, assert_capabilities_compatible,
)
from ..protocol.feedback import DecouplingFeedback
from ..protocol.spi import PourRealizationMode

if TYPE_CHECKING:
    from ..advisor import AdvisorDecisionLog, TwoTierAdvisor


@dataclass
class Trial:
    action: str
    placement: PlacementPlanV2
    nets: set[str] = field(default_factory=set)
    unlocks: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Solution:
    placement: PlacementPlanV2
    routing: RoutingOutputV2
    audit: AuditReportV2
    unlocks: frozenset[str] = frozenset()


@dataclass
class CoOptResult:
    placement: PlacementPlanV2
    routing: RoutingOutputV2
    audit: AuditReportV2
    trials: list[dict] = field(default_factory=list)
    benders_cuts: list[BendersCut] = field(default_factory=list)
    rigid_edge_unlocks: frozenset[str] = frozenset()
    advisor_decisions: list["AdvisorDecisionLog"] = field(default_factory=list)
    equity_waivers: list[EquityWaiver] = field(default_factory=list)
    snapshots: list[dict] = field(default_factory=list)
    contract: Contractv2 | None = None
    source_audit: AuditReportV2 | None = None
    best_safe_partial: Solution | None = None
    working_branch: Solution | None = None
    best_complete: Solution | None = None
    scheduling: list[dict] = field(default_factory=list)
    local_exact_exhaustions: list[dict] = field(default_factory=list)

    @property
    def local_exact_commits(self):
        return sum(t["action"] == "local_exact_coupled" and t["accepted"] for t in self.trials)

    def promote(self):
        candidate = self.working_branch
        self.working_branch = None
        if candidate is None or _unsafe(candidate.audit, candidate.audit.compare_defects(self.source_audit)):
            raise ValueError("Cannot promote unsafe routing branch")
        self.best_safe_partial = candidate
        if complete(candidate.audit):
            self.best_complete = candidate
        self.placement, self.routing, self.audit = candidate.placement, candidate.routing, candidate.audit
        self.rigid_edge_unlocks = candidate.unlocks

    def solution_states(self):
        def summary(state):
            return None if state is None else dict(score=global_score(state.audit),
                                                    connected_endpoints=state.audit.connected_endpoints)
        return dict(best_safe_partial=summary(self.best_safe_partial), best_complete=summary(self.best_complete),
                    working_branch=summary(self.working_branch), branches_attempted=len(self.trials),
                    depth_two_trials=sum(t.get("working_branch_depth") == 2 for t in self.trials))


def complete(audit):
    return (audit.lexicographic_key()[:2] == (0, 0)
            and audit.certain_connected_endpoints == audit.total_endpoints
            and not audit.unconnected_endpoints and not audit.unrouted_nets
            and audit.manufacturing_status in {"resolved", "fallback_used"}
            and not audit.unverified_manufacturing_checks
            and not any(d.length_uncertain for d in audit.decoupling_reports))


def global_score(audit):
    """Independent of dynamic prices and solver timing. Missing measurements rank after finite excess."""
    hard, statute, _, nets, *cost = audit.lexicographic_key()
    missing = audit.total_endpoints - audit.connected_endpoints
    excess = sorted((max(0, item.routed_path_len_mm - item.max_routed_len_mm)
                     for item in audit.decoupling_reports if item.routed_path_len_mm is not None), reverse=True)
    return (hard, missing, statute - missing, len(audit.decoupling_reports) - len(excess),
            tuple(excess), nets, *cost)


def _unsafe(audit, changes):
    if not audit.pin_net_invariant:
        return "pin_net_invariant"
    if audit.preserved_feature_violations:
        return "protected_feature_violation"
    if audit.locked_copper_violations:
        return "locked_copper_violation"
    if changes.new:
        return "new_defect"
    if changes.worsened:
        return "worsened_defect"
    return ""


class TrialDecision(NamedTuple):
    accepted: bool
    rejection_reason: str
    deltas: dict

    def __bool__(self):
        return self.accepted


def accepts_trial(best: AuditReportV2, trial: AuditReportV2, source_audit=None, *, allow_equal=False) -> TrialDecision:
    changes = trial.compare_defects(source_audit if source_audit is not None else best)
    before, after = global_score(best), global_score(trial)
    deltas = dict(connected_endpoints=trial.connected_endpoints - best.connected_endpoints,
                  tier0=after[0] - before[0], tier1=trial.lexicographic_key()[1] - best.lexicographic_key()[1],
                  length_mm=trial.total_track_length_mm - best.total_track_length_mm,
                  vias=trial.via_count - best.via_count, defects=changes.model_dump(mode="json"),
                  global_before=before, global_after=after)

    def reject(reason):
        return TrialDecision(False, reason, deltas)

    failure = _unsafe(trial, changes)
    if failure:
        return reject(failure)
    if complete(best) and not complete(trial):
        return reject("complete_regression")
    # Match physical constraint identities even if reports were reordered.
    def cap_key(d):
        # An explicit intent ID must not mask a substitution of physical pads.
        if d.endpoint_digest:
            return d.constraint_id, d.endpoint_digest
        return d.constraint_id or (d.cap_ref, d.target_ic, d.target_pin, d.power_net)

    def pair_key(p):
        return p.constraint_id or p.pair_name

    for originals, candidates, key in ((best.decoupling_reports, trial.decoupling_reports, cap_key),
                                       (best.diff_pair_reports, trial.diff_pair_reports, pair_key)):
        if Counter(map(key, originals)) != Counter(map(key, candidates)):
            return reject("constraint_identity_changed")
        for old, new in zip(sorted(originals, key=lambda d: str(key(d))),
                            sorted(candidates, key=lambda d: str(key(d))), strict=True):
            if key is cap_key:
                if old.geom_pass and not new.geom_pass or old.routed_pass and not new.routed_pass:
                    return reject("decoupling_regression")
            elif (old.via_pass and not new.via_pass or old.flow_chain_pass and not new.flow_chain_pass
                  or set(new.polarity_crossings) - set(old.polarity_crossings)
                  or any(bypass not in old.bypass_violations for bypass in new.bypass_violations)
                  or new.connected_endpoints < old.connected_endpoints):
                return reject("diff_pair_regression")
    if after > before:
        return reject("global_regression")
    if not allow_equal and after == before:
        return reject("no_improvement")
    return TrialDecision(True, "", deltas)


def _observations(board, contract, plan, output, audit):
    """Supplement local routing evidence with every independently failed length check."""
    observations = [w for w in output.feedback.witnesses if w.kind != "decoupling_detour"]
    poses = pose_map(board, plan)
    refs = component_refs(board)
    covered = {ref for w in observations if w.kind == "unconnected_endpoint" for ref in w.object_refs}
    missing = set(audit.unconnected_endpoints)
    for comp in board.components:
        counts = Counter(pad.pad_number for pad in comp.pads)
        for index, pad in enumerate(comp.pads):
            label = f"{comp.designator}.{pad.pad_number}"
            if counts[pad.pad_number] > 1:
                label += f"/{pad.pad_id or index}"
            if not pad.net or label not in missing or pad.net in covered:
                continue
            point = pad_center_world(pad, poses[comp.id])
            observations.append(ConflictWitness(
                witness_id=f"terminal:{label}", kind="unconnected_endpoint",
                evidence_level="OBSERVED_GEOM_VIOLATION", object_refs=[pad.net, comp.id, label],
                region_bbox=BBox2D.from_bounds(point.bounds), suggested_actions=["reroute_branch"],
            ))
    constraints = {digest(["decoupling", p.model_dump()]): p for p in contract.decoupling}
    detours = [w for w in output.feedback.witnesses if w.kind == "decoupling_detour"]
    for item in audit.decoupling_reports:
        if item.routed_pass:
            continue
        pair = constraints.get(item.constraint_id)
        ids = [e.comp_id for e in (pair.cap_endpoint, pair.target_endpoint) if e] if pair else []
        ids = ids or [refs[k] for k in (item.cap_ref, item.target_ic) if k in refs]
        points = [(poses[k].x_mm, poses[k].y_mm) for k in ids if k in poses] or [(0, 0)]
        x, y = zip(*points)
        bounds = BBox2D.from_bounds((min(x), min(y), max(x), max(y)))
        length = item.routed_path_len_mm
        excess = None if length is None else max(0., length - item.max_routed_len_mm)
        previous = next((w for w in detours if item.constraint_id and w.constraint_id == item.constraint_id
                         or pair and w.cap_endpoint and w.cap_endpoint == pair.cap_endpoint
                         and w.target_endpoint == pair.target_endpoint), None)
        observations.append(ConflictWitness(
            witness_id=f"length:{item.constraint_id or item.cap_ref}", constraint_id=item.constraint_id,
            kind="decoupling_detour", evidence_level="OBSERVED_GEOM_VIOLATION" if length is not None
            else "HEURISTIC_CONGESTION", object_refs=[item.power_net, *ids],
            blocking_comp_ids=previous.blocking_comp_ids if previous else [],
            blocking_object_ids=previous.blocking_object_ids if previous else [],
            cap_endpoint=pair.cap_endpoint if pair else None, target_endpoint=pair.target_endpoint if pair else None,
            actual_len_mm=length, max_routed_len_mm=item.max_routed_len_mm, excess_mm=excess,
            demand_mm=length or 0, capacity_mm=item.max_routed_len_mm, overflow_mm=excess or 0,
            layer_ids=previous.layer_ids if previous else [], region_bbox=previous.region_bbox if previous else bounds,
            suggested_actions=previous.suggested_actions if previous else ["reroute_branch", "relocate_passive"],
        ))
    from ..advisor.engine import blocking_nets_for_witness
    for idx, witness in enumerate(observations):
        if witness.kind in {"unconnected_endpoint", "pad_escape_blocked", "diff_pair_sweep_blocked"} and not witness.blocking_object_ids:
            obj_ids, _ = blocking_nets_for_witness(board, output.result, witness)
            if obj_ids:
                observations[idx] = witness.model_copy(update={"blocking_object_ids": obj_ids})
    return observations


def _witness_components(board, contract, witness):
    components = component_refs(board)
    refs = set(witness.object_refs) | set(witness.blocking_comp_ids)
    affected = {components[ref] for ref in refs if ref in components}
    if any(pair.name in refs for pair in contract.diff_pairs):
        affected.update(stage.comp_id for pair in contract.diff_pairs if pair.name in refs for stage in pair.stages)
    fanout = Counter(p.net for c in board.components for p in c.pads if p.net)
    affected.update(c.id for c in board.components if any(p.net in refs and fanout[p.net] < 8 for p in c.pads))
    return affected


def eligible_edge_passives(board, contract, witness, consecutive):
    policies = resolve_mobility_policies(board, contract)
    if consecutive < 2 and not policies:
        return set()
    refs = component_refs(board)
    implicated = _witness_components(board, contract, witness)
    candidates = set()
    for group in contract.module_groups:
        members = {refs[ref] for ref in group.members if ref in refs}
        if group.mode == "rigid" and (group.pack_id in witness.object_refs or implicated & members):
            candidates.update(ref for ref in elastic_members(board, contract, group)
                              if consecutive >= 2 or ref in policies)
    return candidates


def _route_request(board, contract, placement, target_nets, target_endpoints, *,
                   previous=None, window=None, branch=False, iteration=0, time_budget_s=None):
    hints = assign_layer_hints(board, placement, contract, target_nets, target_endpoints=target_endpoints)
    if branch:
        for net, layer in hints.items():
            layers = routable_layers(board, contract, net)
            hints[net] = layers[(layers.index(layer) + 1) % len(layers)]
    graph = build_channel_graph(board, placement, contract, target_nets, hints,
                                target_endpoints=target_endpoints, window=window)
    pricing = price_channel_congestion(graph, eta=2.0 if branch else 1.0)
    prices = {edge_id: price for edge_id, price in pricing.prices.items() if price}
    region_layers = {key: graph.edges[key].layer_id for key in prices if graph.edges[key].layer_id is not None}
    regions = {edge_id: BBox2D.from_bounds(graph.edges[edge_id].geometry.buffer(0.25).bounds) for edge_id in prices}
    loads = [load.model_copy(update={"price": prices.get(load.edge_id, 0)}) for load in pricing.loads]
    return RoutingRequestV2(
        board=board, contract=contract, placement=placement, iteration=iteration, previous_routing=previous,
        local_window=window, target_nets=target_nets, target_endpoints=target_endpoints, layer_hints=hints,
        channel_loads=loads, channel_prices=prices, channel_regions=regions, channel_region_layers=region_layers,
        time_budget_s=time_budget_s,
    ), pricing.witnesses


def route_and_audit(router, board, contract, placement, target_nets=None, target_endpoints=(),
                    *, affected_nets=None, previous=None, window=None, branch=False, iteration=0,
                    time_budget_s=None, unlocks=(), stop=None, ablation=None,
                    pour_realization_mode: PourRealizationMode = "disabled"):
    started = monotonic()
    request, witnesses = _route_request(
        board, contract, placement, affected_nets if affected_nets is not None else target_nets, list(target_endpoints),
        previous=previous, window=window, branch=branch, iteration=iteration, time_budget_s=time_budget_s,
    )
    if time_budget_s is not None:
        request.time_budget_s = max(0.001, time_budget_s - (monotonic() - started))
    assert_capabilities_compatible(router.describe(), board, contract)
    if stop is not None:
        remaining = stop - monotonic()
        if remaining < .001:
            raise TimeoutError("Local routing deadline")
        request.time_budget_s = min(request.time_budget_s or remaining, remaining)
    request.pour_realization_mode = pour_realization_mode
    request.ablation = dict(ablation or {})
    output = router.route(request)
    accumulate(output.result.metrics)
    audit = audit_board_v2(board, placement, output.result, contract, target_nets=target_nets,
                           target_endpoints=target_endpoints, rigid_edge_unlocks=unlocks,
                           pour_realization_mode=pour_realization_mode)
    # A via near a through-stage can bridge incoming and outgoing copper
    # outside the stage mask. Retry the same window with one mil more
    # pad/via breathing room, retaining the original physical audit rules.
    if (window is not None and board.native_rules and time_budget_s
            and any(p.bypass_violations for p in audit.diff_pair_reports)):
        remaining = min(started + time_budget_s, stop or float("inf")) - monotonic()
        if remaining > monotonic() - started:
            native = board.native_rules.model_copy(update={
                "native_contact_mm": max(board.default_clearance_mm, board.native_rules.native_contact_mm) + .0254,
            })
            retry = request.model_copy(update={
                "board": request.board.model_copy(update={"native_rules": native}),
                "time_budget_s": remaining,
            })
            alternative = router.route(retry)
            accumulate(alternative.result.metrics)
            checked = audit_board_v2(board, placement, alternative.result, contract, target_nets=target_nets,
                                     target_endpoints=target_endpoints, rigid_edge_unlocks=unlocks,
                                     pour_realization_mode=pour_realization_mode)
            if checked.lexicographic_key() < audit.lexicographic_key():
                output, audit = alternative, checked
    _refresh_feedback(output, audit)
    feedback = output.feedback
    existing = {w.signature for w in feedback.witnesses}
    feedback.witnesses.extend(w for w in witnesses if w.signature not in existing)
    if affected_nets is not None and audit.unconnected_endpoints:
        # A local router reports on its own request. Retain evidence for frozen nets too.
        missing = set(audit.unconnected_endpoints)
        frozen = defaultdict(set)
        for comp in board.components:
            counts = Counter(pad.pad_number for pad in comp.pads)
            for pad in comp.pads:
                label = f"{comp.designator}.{pad.pad_number}"
                if counts[pad.pad_number] > 1:
                    label += f"/{pad.pad_id}"
                if label in missing and pad.net not in affected_nets:
                    frozen[pad.net].add(comp.id)
        poses = pose_map(board, placement)
        for net, refs in sorted(frozen.items()):
            xs, ys = zip(*((poses[ref].x_mm, poses[ref].y_mm) for ref in refs))
            feedback.witnesses.append(ConflictWitness(
                witness_id=f"frozen-endpoints:{net}", kind="unconnected_endpoint",
                evidence_level="HEURISTIC_CONGESTION", object_refs=[net, *sorted(refs)],
                region_bbox=BBox2D.from_bounds((min(xs), min(ys), max(xs), max(ys))),
                pose_digest=pose_digest(poses, refs), suggested_actions=["reroute_branch"],
            ))
    feedback.witnesses = _observations(board, contract, placement, output, audit)
    return output, audit


def _refresh_feedback(output, audit):
    """Refresh audit-derived fields in place, retaining all router search evidence."""
    feedback = output.feedback
    feedback.connected_endpoints = audit.connected_endpoints
    feedback.total_endpoints = audit.total_endpoints
    feedback.unconnected_endpoints = audit.unconnected_endpoints
    feedback.unrouted_nets = audit.unrouted_nets
    feedback.routed_ratio = audit.net_routed_ratio
    feedback.converged = complete(audit)
    feedback.decoupling_stats = [DecouplingFeedback(
        cap_ref=item.cap_ref, target=f"{item.target_ic}.{item.target_pin}", geom_dist_mm=item.pad_geom_dist_mm,
        routed_len_mm=item.routed_path_len_mm,
    ) for item in audit.decoupling_reports]


def _joint_window(board, contract, plan, witness):
    """Cover the conflict, its blockers and up to four nearby movable blocks."""
    poses = pose_map(board, plan)
    refs = component_refs(board)
    blockers = {refs.get(ref, ref) for ref in witness.blocking_comp_ids}
    if not blockers:
        blockers = _witness_components(board, contract, witness)
    x0, y0, x1, y1 = witness.region_bbox.bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    selected, nearby = set(), []
    for group, members in movable_blocks(board, contract):
        if members & blockers or group and group.pack_id in witness.object_refs:
            selected.update(members)
        else:
            distance = min(hypot(poses[ref].x_mm - cx, poses[ref].y_mm - cy) for ref in members)
            nearby.append((distance, sorted(members)))
    for _, members in sorted(nearby)[:4]:
        selected.update(members)
    for ref in selected:
        pose = poses[ref]
        x0, y0 = min(x0, pose.x_mm), min(y0, pose.y_mm)
        x1, y1 = max(x1, pose.x_mm), max(y1, pose.y_mm)
    return BBox2D.from_bounds((x0 - 2, y0 - 2, x1 + 2, y1 + 2))


def _rank_trials(advisor, checked, scorer, best, witness, repeats, channel_scores, score_window=None):
    """Move one legal proposal forward. Keep the deterministic order for all others."""
    if len(checked) < 2 or (repeats < 2 and not advisor.config.design_intents):
        return None
    refs = component_refs(scorer.board)
    rigid = {refs[ref] for group in scorer.contract.module_groups if group.mode == "rigid"
             for ref in group.members if ref in refs}
    original = pose_map(scorer.board, best.placement)
    baseline = scorer.channel_score(best.placement, window=score_window)
    choices = []
    crossings = scorer.coarse(best.placement)[0] if "prioritize_diff_pair" in advisor.config.design_intents else 0
    for coarse, trial, token, _, _ in checked:
        changed = any(p.comp_id in rigid and p != original[p.comp_id] for p in trial.placement.poses)
        # Cache identities follow the action, poses and affected nets, not the shortlist position.
        identity = repr((trial.action, token)).encode()
        action = trial.action + ("_diff_pair_uncross" if coarse[0] < crossings else "")
        choices.append(dict(id=blake2s(identity, digest_size=3).hexdigest(), action=action,
                            disturbs_verified_module=changed,
                            delta_overflow_mm=round(channel_scores[token] - baseline, 3)))
    selected = advisor.rank_stagnation_choices(witness, repeats, choices, advisor.config.design_intents)
    for i, choice in enumerate(choices):
        if choice["id"] == selected:
            checked.insert(0, checked.pop(i))
            return advisor.decisions[-1]
    return None


def _docket_board(board, plan):
    """Locate nearby components at the incumbent, preserving the input audit baseline."""
    poses = pose_map(board, plan)
    return board.model_copy(update={"components": [
        c.model_copy(update=poses[c.id].model_dump(include={"x_mm", "y_mm", "angle_deg", "layer"}))
        for c in board.components
    ]})


def _silkscreen_guard(board, placement):
    """Reuse the incumbent overlap set across a batch of proposals."""
    components = {c.id: c for c in board.components if c.silkscreen_bbox is not None}
    original = pose_map(board, placement)
    base_ink = None

    def allowed(plan):
        nonlocal base_ink
        if plan is placement or len(components) < 2:
            return True
        poses = pose_map(board, plan)
        moved = {i for i in components if poses[i] != original[i]}
        if not moved:
            return True
        if base_ink is None:
            base_ink = silkscreen_overlaps(components, original)
        return not (silkscreen_overlaps(components, poses, moved) - base_ink)

    return allowed


def _joint_shifts(board, rotated, members, vector, step):
    """Try edge push-in, a separating displacement and witness repulsion."""
    from ..placer.micro_perturb import _separate

    poses = pose_map(board, rotated)
    shapes = {c.id: courtyard_world(c, poses[c.id]) for c in board.components if c.id in members}
    if board.board_outline_bbox:
        left, bottom, right, top = board.board_outline_bbox.bounds
        xs, ys, us, vs = zip(*(shape.bounds for shape in shapes.values()))
        dx = max(0., left - min(xs)) + min(0., right - max(us))
        dy = max(0., bottom - min(ys)) + min(0., top - max(vs))
        length = hypot(dx, dy)
        if length > 1e-8:
            for margin in (board.default_clearance_mm, step):
                yield dx * (1 + margin / length), dy * (1 + margin / length)
    for comp in board.components:
        if comp.id in members:
            continue
        obstacle = courtyard_world(comp, poses[comp.id])
        for ref, shape in shapes.items():
            if poses[ref].layer == poses[comp.id].layer and shape.intersects(obstacle):
                nx, ny, depth = _separate(shape, obstacle, board.default_clearance_mm)
                if depth > 0:
                    yield nx * depth, ny * depth
    dx, dy = vector
    length = hypot(dx, dy)
    if length:
        for distance in (step, 2 * step):
            yield dx * distance / length, dy * distance / length


def large_preview(board, mode):
    return mode == "conservative_preview" and len(board.components) >= 32


def repair_cap(board, mode):
    return 10. if large_preview(board, mode) else 2.


def _spread_trials(best, request, cutoff):
    """Free a via lane near the components with the most stranded terminals."""
    from shapely.ops import nearest_points
    from .._geometry import courtyard_world

    board, contract = request.board, request.contract
    poses = pose_map(board, best.placement)
    missing = set(best.audit.unconnected_endpoints)
    failed = defaultdict(list)
    for c in board.components:
        counts = Counter(p.pad_number for p in c.pads)
        for j, p in enumerate(c.pads):
            label = f"{c.designator}.{p.pad_number}"
            if counts[p.pad_number] > 1:
                label += f"/{p.pad_id or j}"
            if label in missing:
                failed[c.id].append((p.net, pad_center_world(p, poses[c.id])))
    movable = {i: members for _, members in movable_blocks(board, contract) for i in members}
    shapes = {c.id: courtyard_world(c, poses[c.id]) for c in board.components}
    pitch = board.default_via_diameter_mm + 2 * board.default_clearance_mm
    for i in sorted(failed, key=lambda key: (-len(failed[key]), key))[:4]:
        if monotonic() >= cutoff:
            break
        # Push the nearest blocking neighbour first. A fixed neighbour instead
        # requires shifting the failed endpoint's own block in the opposite direction.
        nearby = sorted((min(shape.distance(pt) for _, pt in failed[i]), j)
                        for j, shape in shapes.items() if poses[i].layer == poses[j].layer
                        and j != i and j not in movable.get(i, ()))
        for _, j in nearby[:2]:
            a, b = nearest_points(shapes[i], shapes[j])
            dx, dy = b.x-a.x, b.y-a.y
            if hypot(dx, dy) < 1e-6:
                dx, dy = poses[j].x_mm-poses[i].x_mm, poses[j].y_mm-poses[i].y_mm
            length = hypot(dx, dy)
            if not length:
                continue
            for ref, sign in ((j, 1), (i, -1)):
                if ref not in movable:
                    continue
                for factor in (1., .5):
                    if monotonic() >= cutoff:
                        return
                    scale = sign * pitch * factor / length
                    plan = translate(best.placement, movable[ref], dx*scale, dy*scale)
                    yield Trial("spread_escape", plan, {n for n, _ in failed[i]}, best.rigid_edge_unlocks)


class CounterfactualOrchestratorV2:
    def __init__(self, router, placer=None, *, rounds=3, candidate_limit=6, polish=False, sync_isomorphic: bool = False,
                 pour_realization_mode: PourRealizationMode = "disabled", ablation: dict[str, bool] | None = None):
        self.ablation = dict(ablation or {})
        self.pour_realization_mode = pour_realization_mode
        self.router = router
        self.placer = placer or PortChannelPlacerV2()
        self.rounds = rounds
        self.polish = polish
        self.sync_isomorphic = sync_isomorphic
        self.candidate_limit = min(max(1, candidate_limit), 6)

    def run(self, board, contract, initial_placement=None, *, target_nets=None, target_endpoints=(),
            time_budget_s=90.0, initial_routing=None, initial_audit=None,
            advisor: "TwoTierAdvisor | None" = None, trial_budget: int | None = None,
            capture_snapshots=False, source_audit=None):
        if advisor is not None and advisor.config.mode == "off":
            advisor = None
        if advisor is not None:
            advisor.reset()
            capture_snapshots = True
            if advisor.config.enable_pass0_urban:
                hints = advisor.advise_urban_zones(board, contract)
                if hints:
                    contract = contract.model_copy(update={"zone_hints": [*contract.zone_hints, *hints]})
                    advisor.decisions[-1].applied = True
        for engine, role in ((self.placer, "placement"), (self.router, "routing")):
            capabilities = engine.describe()
            # Frozen-route polishing may never request a route. Negotiate routing
            # semantics at dispatch, including for external in-process engines.
            if role == "placement":
                assert_capabilities_compatible(capabilities.model_copy(update={"role": role}), board, contract)
            if capabilities.role not in (role, "both"):
                raise ValueError(f"{capabilities.engine_name} does not provide {role}")
            if role == "routing" and not capabilities.supports_local_window:
                raise ValueError(f"{capabilities.engine_name} lacks local routing windows")
        started = monotonic()
        deadline = started + time_budget_s - min(2., .10 * time_budget_s)
        if source_audit is None:
            source_audit = audit_board_v2(board, contract=contract, target_nets=target_nets,
                                          target_endpoints=target_endpoints)
        initial = initial_placement or PlacementPlanV2.from_board(board)
        cap = repair_cap(board, self.pour_realization_mode)
        if initial_routing is None or initial_audit is None:
            fraction = .65 if large_preview(board, self.pour_realization_mode) else 1 / 3
            initial_routing, initial_audit = route_and_audit(
                self.router, board, contract, initial, target_nets, target_endpoints,
                ablation=self.ablation, pour_realization_mode=self.pour_realization_mode,
                time_budget_s=min(time_budget_s * fraction, max(.001, deadline - monotonic())),
            )
        # Never seed the incumbent from a branch with new physical defects.
        initial_changes = initial_audit.compare_defects(source_audit)
        rejection = _unsafe(initial_audit, initial_changes)
        if rejection:
            rejected_score = initial_audit.lexicographic_key()
            initial = PlacementPlanV2.from_board(board)
            initial_routing = RoutingOutputV2(result=RoutingResultV2.from_board(board))
            initial_audit = audit_board_v2(board, initial, initial_routing.result, contract,
                                           pour_realization_mode=self.pour_realization_mode,
                                           target_nets=target_nets, target_endpoints=target_endpoints)
            _refresh_feedback(initial_routing, initial_audit)
        initial_routing.feedback.witnesses = _observations(board, contract, initial, initial_routing, initial_audit)
        best = CoOptResult(initial, initial_routing, initial_audit, contract=contract, source_audit=source_audit)
        if rejection:
            best.trials.append(dict(round=0, action="initial_route", accepted=False, rejection_reason=rejection,
                                    deltas=dict(defects=initial_changes.model_dump(mode="json")),
                                    score=rejected_score, witness=None, nets=target_nets))
        best.working_branch = Solution(initial, initial_routing, initial_audit)
        best.promote()
        if advisor is not None:
            best.advisor_decisions = advisor.decisions
        if capture_snapshots:
            from ..viz import build_snapshot

            best.snapshots.append(build_snapshot(board, contract, initial, initial_routing, initial_audit,
                                                 0, "initial", True, next(iter(best.advisor_decisions), None)))

        def budget_left():
            return trial_budget is None or len(best.trials) < trial_budget

        # Low-cost untouched-copper harvest: directly connect any unrouted net that fits
        # without ripping up existing copper before spending counterfactual placement trials.
        if (target_nets is None and len(board.components) >= 10 and best.audit.unconnected_endpoints
                and self.router.describe().supports_local_window and budget_left()
                and deadline - monotonic() > 6.0):
            self._harvest_frozen_direct_routes(best, board, contract, target_endpoints, deadline, budget_left)
            if best.audit is not initial_audit:
                best.routing.feedback.witnesses = _observations(board, contract, best.placement, best.routing, best.audit)

        from ..placer.scoped_master_slave import proven_cuts, solve_scoped_master_slave

        previous_counts, tabu = {}, set()
        refined = False
        observations = best.routing.feedback.witnesses
        scheduler = FairScheduler()
        active = set(target_nets) if target_nets is not None else {
            pad.net for comp in board.components for pad in comp.pads if pad.net
        }
        for iteration in range(1, self.rounds + 1):
            if not budget_left() or monotonic() >= deadline:
                break
            counts = {w.signature: previous_counts.get(w.signature, 0) + 1 for w in observations}
            best.benders_cuts.extend(proven_cuts(board, best.placement, observations, best.benders_cuts, contract))
            clusters = conflict_clusters(board, best.placement, observations, best.audit, best.routing.result)
            selected = scheduler.select(clusters, best.audit, iteration)
            if not clusters and iteration == 1:
                selected = [None]  # Keep the initial placement preview even on a clean board.
            served = set()
            while selected:
                cluster = selected.pop(0)
                begin = monotonic()
                if not budget_left() or begin >= deadline:
                    break
                # Split the remaining wall budget. Auditing and dispatch are non-preemptive.
                remaining_trials = None if trial_budget is None else max(1, trial_budget - len(best.trials))
                slots = len(selected) + 1 if remaining_trials is None else min(len(selected) + 1, remaining_trials)
                initial_preview = iteration == 1 and not best.scheduling
                slice_cap = 15. if (slots == 1 or initial_preview) else 8.
                slice_s = min(slice_cap, (deadline - begin) / slots)
                stop = begin + slice_s
                key = cluster.signature if cluster else "preview"
                served.add(key)
                top = self._prioritize(cluster.witnesses, best.audit) if cluster else None
                if top:
                    counts.setdefault(top.signature, previous_counts.get(top.signature, 0) + 1)
                placement_s = min(8., .55 * slice_s) if initial_preview else min(2., .30 * slice_s)
                request = PlacementRequestV2(ablation=self.ablation,
                    board=board, contract=contract, iteration=iteration, previous_placement=best.placement,
                    feedback=best.routing.feedback, time_budget_s=placement_s,
                    rigid_edge_unlocks=sorted(best.rigid_edge_unlocks), benders_cuts=best.benders_cuts,
                    target_nets=target_nets, target_endpoints=list(target_endpoints))
                log_start = len(best.advisor_decisions)
                first_trial = len(best.trials)
                improved = None
                stagnant = top and (counts[top.signature] >= 2 or best.benders_cuts)
                if stagnant and self.placer.describe().supports_local_window and stop - monotonic() > .05:
                    result = solve_scoped_master_slave(
                        request, self.router, best, top, time_budget_s=min(slice_s * .75, cap),
                        pour_realization_mode=self.pour_realization_mode,
                        stop=stop, max_iterations=min(3, remaining_trials or 3), trial_log=best.trials,
                        sync_isomorphic=self.sync_isomorphic,
                    )
                    for entry in best.trials[first_trial:]:
                        entry["cluster"] = key
                    best.benders_cuts.extend(result.cuts_added)
                    request.benders_cuts = list(best.benders_cuts)
                    if (result.audit is not best.audit
                            and _silkscreen_guard(board, best.placement)(result.placement)):
                        improved = Trial("scoped_master_slave", result.placement, unlocks=best.rigid_edge_unlocks)
                        best.working_branch = Solution(result.placement, result.routing, result.audit,
                                                       improved.unlocks)
                checked = []
                if not improved and budget_left() and monotonic() < stop:
                    request.time_budget_s = min(placement_s, max(.001, stop - monotonic()))
                    checked, ranked, scorer, score_window = self._shortlist(
                        best, request, top, counts, active, advisor, tabu, key, begin + slice_s * .6, stop,
                    )
                rejected = []
                for depth in (1, 2):
                    parent = best.routing
                    focus = top
                    if depth == 2:
                        if (top and best.audit.unconnected_endpoints and budget_left()
                                and not request.ablation.get("ablate_local_exact") and stop - monotonic() > .05):
                            improved = self._local_exact(best, request, top, key, stop, budget_left)
                            if improved:
                                break
                        if not rejected or not budget_left() or monotonic() >= stop:
                            break
                        seed = self._progress_branch(best, rejected, scorer, score_window, stop)
                        if seed is None or monotonic() >= stop:
                            break
                        parent_index, best.working_branch = seed
                        parent = best.working_branch.routing
                        focus, checked = self._followups(best, request, top, active, key, tabu, stop)
                    for coarse, trial, token, subset, window in checked:
                        remaining = stop - monotonic()
                        if remaining < .002 or not budget_left():
                            break
                        if token in tabu:
                            continue
                        tabu.add(token)
                        # The repair cap also applies to the last candidate.
                        # A wide preview may rebuild a whole coupled pair plus
                        # several buses. Share the remaining slice by net count
                        # while keeping the ordinary branch cap unchanged.
                        paired = any({p.positive_net, p.negative_net} <= subset for p in contract.diff_pairs)
                        route_cap = max(cap, min(10., 2. + len(subset))) if paired else cap
                        route_budget = min(route_cap, remaining * .8)
                        routing, audit = route_and_audit(
                            self.router, board, contract, trial.placement, target_nets, target_endpoints,
                            ablation=self.ablation, pour_realization_mode=self.pour_realization_mode,
                            affected_nets=sorted(subset), previous=parent.result, window=window,
                            branch=trial.action == "reroute_branch", iteration=iteration,
                            time_budget_s=route_budget, unlocks=trial.unlocks,
                        )
                        candidate = Solution(trial.placement, routing, audit, trial.unlocks)
                        accept, reason, deltas = accepts_trial(best.audit, audit, source_audit)
                        if ranked is not None:
                            ranked.applied = True
                            ranked.verified_improved = accept
                            ranked = None
                        best.trials.append(dict(round=iteration, action=trial.action, accepted=accept,
                                                rejection_reason=reason, deltas=deltas, cluster=key,
                                                nets=sorted(subset), score=audit.lexicographic_key(),
                                                working_branch_depth=depth,
                                                witness=focus.signature if focus else None))
                        if depth == 2:
                            best.trials[-1]["parent_trial_index"] = parent_index
                        if accept:
                            best.working_branch = candidate
                            improved = trial
                            break
                        if (depth == 1 and top and trial.placement.poses != best.placement.poses
                                and not _unsafe(audit, audit.compare_defects(source_audit))):
                            rejected.append((len(best.trials) - 1, coarse, candidate))
                    if improved:
                        break
                    best.working_branch = None
                if (not improved and advisor and advisor.config.max_l2_calls and top and budget_left()
                        and best.audit.lexicographic_key()[1] and monotonic() < stop):
                    failed = [item["action"] for item in best.trials[first_trial:]]
                    waiver = advisor.issue_equity_waiver(_docket_board(board, best.placement), contract, top,
                                                         failed, advisor.config.design_intents,
                                                         routing=best.routing.result, audit=best.audit)
                    if waiver and monotonic() < stop:
                        accepted = self._try_waiver(best, request, top, waiver, stop)
                        # The equity trial has a different explicit permission set. Keep the
                        # original resource's cooldown and bill all time to its service slot.
                        best.trials[-1]["cluster"] = f"{key}/{waiver.waiver_id}"
                        if accepted:
                            improved, routing, audit = accepted
                            best.working_branch = Solution(improved.placement, routing, audit, improved.unlocks)
                            contract = best.contract
                            tabu.clear()
                if improved:
                    best.promote()
                    observations = _observations(board, contract, best.placement, best.routing, best.audit)
                    best.routing.feedback.witnesses = observations
                if capture_snapshots:
                    event = best.advisor_decisions[-1] if len(best.advisor_decisions) > log_start else None
                    action = improved.action if improved else "rollback"
                    best.snapshots.append(build_snapshot(board, contract, best.placement, best.routing, best.audit,
                                                         iteration, action, bool(improved), event))
                now = monotonic()
                scheduler.charge(key, iteration, 1000 * (now - begin), bool(improved))
                service = scheduler.history[key]
                best.scheduling.append(dict(round=iteration, cluster=key, slice_ms=slice_s * 1000,
                                            elapsed_ms=(now - begin) * 1000, total_ms=service.elapsed_ms,
                                            attempts=len(best.trials) - first_trial, improved=bool(improved),
                                            cooldown_until=service.cooldown_until))
                if (not refined and best.audit.lexicographic_key()[:2] == (0, 0)
                        and best.audit.total_track_length_mm > 0 and budget_left() and monotonic() < deadline
                        and (best.placement.poses != initial.poses or any("detour" in w.kind for w in observations))
                        and any(movable_blocks(board, contract, target_nets))):
                    refined = True
                    seed = request.model_copy(update=dict(
                        contract=contract, previous_placement=best.placement, feedback=best.routing.feedback,
                        rigid_edge_unlocks=sorted(best.rigid_edge_unlocks), benders_cuts=best.benders_cuts))
                    refinement = self._refine_feasible(best, seed, active, tabu, deadline, budget_left)
                    if refinement:
                        improved = refinement
                        observations = _observations(board, contract, best.placement, best.routing, best.audit)
                        best.routing.feedback.witnesses = observations
                        if capture_snapshots:
                            best.snapshots.append(build_snapshot(board, contract, best.placement, best.routing,
                                                                 best.audit, iteration, improved.action, True, None))
                if improved and selected:
                    # Discard stale placement evidence before dispatching another cluster.
                    fresh = conflict_clusters(board, best.placement, observations, best.audit, best.routing.result)
                    selected = scheduler.select([c for c in fresh if c.signature not in served],
                                                best.audit, iteration, limit=len(selected))
            previous_counts = counts
        if self.polish and budget_left() and monotonic() < deadline:
            from ..placer.alignment import apply_tex_box_glue_alignment

            scorer = PlacementScorer(PlacementRequestV2(
                ablation=self.ablation, board=board, contract=contract, benders_cuts=best.benders_cuts))
            aligned = apply_tex_box_glue_alignment(board, best.placement, contract,
                                                   rigid_edge_unlocks=best.rigid_edge_unlocks, scorer=scorer)
            if aligned != best.placement:
                audit = audit_board_v2(board, aligned, best.routing.result, contract, target_nets=target_nets,
                                       pour_realization_mode=self.pour_realization_mode,
                                       target_endpoints=target_endpoints, rigid_edge_unlocks=best.rigid_edge_unlocks)
                best.working_branch = Solution(aligned, best.routing, audit, best.rigid_edge_unlocks)
                accept, reason, deltas = accepts_trial(best.audit, audit, source_audit, allow_equal=True)
                best.trials.append(dict(round=self.rounds + 1, action="tex_box_glue", accepted=accept,
                                        rejection_reason=reason, deltas=deltas,
                                        nets=[], score=audit.lexicographic_key(), witness=None))
                if accept:
                    best.promote()
                    _refresh_feedback(best.routing, audit)
                    best.routing.feedback.witnesses = _observations(board, contract, aligned, best.routing, audit)
                else:
                    best.working_branch = None
                if capture_snapshots:
                    best.snapshots.append(build_snapshot(board, contract, best.placement, best.routing, best.audit,
                                                         self.rounds + 1, "tex_box_glue", accept))
        return best

    @staticmethod
    def _progress_branch(best, rejected, scorer, window, stop):
        """Rank only independent physical progress, never routing price or elapsed time."""
        def defects(audit):
            return sum(map(len, (audit.out_of_board_comps, audit.copper_out_of_board_violations,
                                 audit.component_keepout_violations, audit.copper_keepout_violations)))

        baseline = scorer.coarse(best.placement)
        chosen = priority = None
        for index, coarse, candidate in rejected:
            if monotonic() >= stop:
                break
            gains = (baseline[0] - coarse[0], defects(best.audit) - defects(candidate.audit),
                     baseline[1] - coarse[1])
            overflow = 0.
            if max(gains) <= 0:
                overflow = (scorer.channel_score(best.placement, window=window)
                            - scorer.channel_score(candidate.placement, window=window))
                if overflow <= .05:
                    continue
            rank = (*gains, overflow)
            if priority is None or rank > priority:
                priority, chosen = rank, (index, candidate)
        return chosen

    def _local_exact(self, best, request, top, key, stop, budget_left):
        from ..placer.local_exact import local_exact_candidates
        from ..protocol.spi import dispatch_deadline

        mode = self.pour_realization_mode
        cap = repair_cap(request.board, mode)
        deadline = min(stop, monotonic() + cap)
        action = "local_exact_coupled"
        scorer = PlacementScorer(request)
        ink_ok = _silkscreen_guard(request.board, best.placement)
        for plan, nets, window in local_exact_candidates(request, best, top, deadline):
            if not budget_left() or deadline - monotonic() < .002:
                break
            if (not nets or not ink_ok(plan)
                    or not scorer.legal(plan, best.rigid_edge_unlocks, source_audit=best.source_audit)):
                continue
            try:
                with dispatch_deadline(deadline):
                    routing, audit = route_and_audit(
                        self.router, request.board, request.contract, plan, request.target_nets,
                        request.target_endpoints, affected_nets=sorted(nets), previous=best.routing.result,
                        window=window, iteration=request.iteration, unlocks=best.rigid_edge_unlocks,
                        time_budget_s=max(.001, .8 * (deadline - monotonic())), stop=deadline,
                        ablation=request.ablation, pour_realization_mode=mode)
            except TimeoutError:
                break
            accept, reason, deltas = accepts_trial(best.audit, audit, best.source_audit)
            if monotonic() >= deadline:
                accept, reason = False, "budget_exhausted"
            best.trials.append(dict(round=request.iteration, action=action, cluster=key,
                                    accepted=accept, rejection_reason=reason, deltas=deltas,
                                    witness=top.signature, nets=sorted(nets), score=audit.lexicographic_key()))
            if accept:
                best.working_branch = Solution(plan, routing, audit, best.rigid_edge_unlocks)
                return Trial(action, plan, nets, best.rigid_edge_unlocks)
        # A bounded search supplies no permanent capacity evidence.
        best.local_exact_exhaustions.append(dict(cluster=key, round=request.iteration, status="search_exhausted"))

    def _followups(self, best, request, top, active, key, tabu, stop):
        """Re-diagnose the same hotspot against the private routing and pose state."""
        branch = best.working_branch
        local = replace(best, placement=branch.placement, routing=branch.routing, audit=branch.audit,
                        rigid_edge_unlocks=branch.unlocks)
        request = request.model_copy(update=dict(previous_placement=branch.placement,
                                                 feedback=branch.routing.feedback,
                                                 rigid_edge_unlocks=sorted(branch.unlocks)))
        resources = set(top.object_refs + top.blocking_comp_ids)
        x, y, u, v = top.region_bbox.bounds

        def related(w):
            a, b, c, d = w.region_bbox.bounds
            return (resources.intersection(w.object_refs + w.blocking_comp_ids)
                    and a <= u + 2 and b <= v + 2 and c >= x - 2 and d >= y - 2)

        nearby = [w for w in branch.routing.feedback.witnesses if related(w)]
        focus = self._prioritize([w for w in nearby if w.blocking_comp_ids] or nearby, branch.audit) or top
        actions = self._candidates(local, request, focus, {}, .5, active)
        actions.sort(key=lambda t: (t.action != "micro_perturb_2d", t.action == "reroute_branch"))
        checked = self._checked(local, request, focus, active, key, tabu, PlacementScorer(request),
                                actions, stop, followup=True)
        return focus, checked

    def _checked(self, base, request, witness, active, key, tabu, scorer, actions, cutoff, *, followup=False):
        checked, seen, legal_cache = [], set(), {}
        ink_ok = _silkscreen_guard(request.board, base.placement)
        for trial in actions:
            if monotonic() >= cutoff and (checked or followup):
                break
            if followup and trial.placement.poses == base.best_safe_partial.placement.poses:
                continue
            if not ink_ok(trial.placement):
                continue
            digest_pose = pose_digest(trial.placement.poses)
            legal_key = (digest_pose, tuple(sorted(trial.unlocks)))
            is_legal = legal_cache.get(legal_key)
            if is_legal is None:
                is_legal = bool(
                    trial.placement == base.placement and not request.benders_cuts
                    or scorer.legal(trial.placement, trial.unlocks, source_audit=base.source_audit)
                )
                legal_cache[legal_key] = is_legal
            if not is_legal:
                continue
            subset, window = self._affected(request.board, request.contract, base, trial, active, witness)
            scope_key = (
                (tuple(round(v, 3) for v in window.bounds) if window is not None else None)
                if trial.action == "reroute_branch" else None
            )
            token = (scope_key, digest_pose, tuple(sorted(subset)),
                     trial.action == "reroute_branch", tuple(sorted(trial.unlocks)))
            if not subset or token in seen or token in tabu:
                continue
            seen.add(token)
            coarse = None if followup else scorer.coarse(trial.placement)
            checked.append((coarse, trial, token, subset, window))
            if followup and len(checked) == 2:
                break
        return checked

    def _refine_feasible(self, best, request, active, tabu, deadline, budget_left):
        """Compare two global placements from the same feasible seed with fresh routes."""
        from ..placer.cpsat_placer import NoLegalPlacement

        board, contract = request.board, request.contract
        seed = request.previous_placement
        stages = {stage.comp_id for pair in contract.diff_pairs for stage in pair.stages}
        seed_map = {pose.comp_id: pose for pose in seed.poses}
        scorer = PlacementScorer(request)
        improved = None
        nets = tuple(sorted(active))
        for action, placer, freeze_stages in (
            ("post_feasible_hpwl_refine", HPWLOnlyPlacerV2(), True),
            ("post_feasible_placer_refine", self.placer, False),
        ):
            start = monotonic()
            stop = min(deadline, start + 4.)
            if not budget_left() or stop - start < .01:
                break
            try:
                with measure("placement_ms"):
                    plan = placer.place(request.model_copy(update={"time_budget_s": (stop - start) * .4}))
            except NoLegalPlacement:
                continue
            if freeze_stages and stages:
                plan = plan.model_copy(update={
                    "poses": [seed_map[p.comp_id] if p.comp_id in stages else p for p in plan.poses]
                })
            unlocks = best.rigid_edge_unlocks
            token = (None, pose_digest(plan.poses), nets, False, tuple(sorted(unlocks)))
            if (plan.poses == seed.poses or token in tabu or monotonic() >= stop
                    or not _silkscreen_guard(board, best.placement)(plan)
                    or not scorer.legal(plan, unlocks, source_audit=best.source_audit)):
                continue
            remaining = stop - monotonic()
            if remaining < .002 or not budget_left():
                continue
            tabu.add(token)
            try:
                routing, audit = route_and_audit(
                    self.router, board, contract, plan, request.target_nets, request.target_endpoints,
                    previous=None, window=None, iteration=request.iteration, unlocks=unlocks,
                    time_budget_s=remaining, stop=stop, ablation=self.ablation, pour_realization_mode=self.pour_realization_mode)
            except TimeoutError:
                best.trials.append(dict(round=request.iteration, action=action, accepted=False, nets=list(nets),
                                        score=None, witness=None, deltas={}, rejection_reason="timeout"))
                continue
            accept, reason, deltas = accepts_trial(best.audit, audit, best.source_audit)
            score = audit.lexicographic_key()
            if accept and (score[:2] != (0, 0) or score >= best.audit.lexicographic_key()):
                accept, reason = False, "no_feasible_improvement"
            best.trials.append(dict(round=request.iteration, action=action, accepted=accept, nets=list(nets),
                                    score=score, witness=None, deltas=deltas, rejection_reason=reason))
            if accept:
                best.working_branch = Solution(plan, routing, audit, unlocks)
                best.promote()
                improved = Trial(action, plan, unlocks=unlocks)
        return improved

    def _shortlist(self, best, request, top, counts, active, advisor, tabu, key, cutoff, stop):
        step = .5 ** min(3, request.iteration - 1)
        scorer = PlacementScorer(request)
        if (not request.board.tracks and len(request.board.components) >= 32
                and request.target_nets is None and best.audit.unconnected_endpoints
                and not request.ablation.get("ablate_force_push")
                and not any(item["round"] == request.iteration for item in best.scheduling)):
            # The normal preview can reproduce the initial anchor packing or
            # spend the entire slice solving it. Reserve one slot for a new pose.
            proposals = _spread_trials(best, request, cutoff)
            checked = self._checked(best, request, top, active, key, tabu, scorer, proposals, cutoff)
            if checked:
                return checked[:self.candidate_limit], None, scorer, None
        actions = self._candidates(best, request, top, counts, step, active)
        checked = self._checked(best, request, top, active, key, tabu, scorer, actions, cutoff)
        face_scores = {
            token: (port_face_misalignments(request.board, trial.placement, request.contract)
                    if request.contract.diff_pairs else 0)
            for _, trial, token, _, _ in checked
        }
        # Only defer compound moves when a legal pure turn survives at the same constraint cost.
        pure_costs = {(*cost[:2], face_scores[token]) for cost, trial, token, *_ in checked
                      if trial.action in {"rotate_component", "rotate_rigid_group"}}

        def defer_compound(cost, trial, token):
            return (*cost[:2], face_scores[token]) in pure_costs and trial.action.startswith("translate_and_rotate_")

        checked.sort(key=lambda item: (item[1].action != "joint_window_cpsat", item[0][:2],
                                       face_scores[item[2]], defer_compound(item[0], item[1], item[2]),
                                       item[0][2], item[1].action != "port_channel_preview"))
        checked = checked[:self.candidate_limit]
        routing_fault = top is not None and top.kind in {"unconnected_endpoint", "pad_escape_blocked"}
        # Score either every shortlisted item or none, so a mid-sort clock tick never inverts order.
        score_window = None
        if top:
            x, y, u, v = top.region_bbox.bounds
            score_window = BBox2D.from_bounds((x - 6, y - 6, u + 6, v + 6))
        score_channels = monotonic() < cutoff
        channel_scores = {
            token: (scorer.channel_score(trial.placement, window=score_window) if score_channels else 0.)
            for _, trial, token, _, _ in checked
        }

        def priority(item):
            coarse, trial, token, _, _ = item
            return (trial.action not in {"joint_window_cpsat", "force_push_2d"}, coarse[0],
                    routing_fault and trial.action != "reroute_branch",
                    coarse[1], face_scores[token], defer_compound(coarse, trial, token),
                    coarse[2] + channel_scores[token],
                    trial.action != "port_channel_preview")

        checked.sort(key=priority)
        ranked = None
        if score_channels and advisor and top and advisor.config.max_l1_calls and monotonic() < stop:
            ranked = _rank_trials(advisor, checked, scorer, best, top, counts.get(top.signature, 0),
                                  channel_scores, score_window)
        return checked, ranked, scorer, score_window

    def _harvest_frozen_direct_routes(self, best, board, contract, target_endpoints, deadline, budget_left):
        """Route unrouted nets one-by-one over frozen copper with full-board freedom."""
        cap_deadline = min(deadline, monotonic() + 3.5)
        unrouted = list(dict.fromkeys(best.audit.unrouted_nets))[:6]
        for net in unrouted:
            remaining = cap_deadline - monotonic()
            if remaining < 0.15 or not budget_left():
                break
            entry = dict(round=0, action="harvest_direct_route", accepted=False, nets=[net],
                         score=None, witness=None, deltas={}, rejection_reason="")
            best.trials.append(entry)
            try:
                routing, audit = route_and_audit(
                    self.router, board, contract, best.placement, None, target_endpoints,
                    affected_nets=[net], previous=best.routing.result, window=None, iteration=0,
                    unlocks=best.rigid_edge_unlocks, time_budget_s=min(1.5, remaining),
                    stop=cap_deadline, ablation=self.ablation, pour_realization_mode=self.pour_realization_mode,
                )
            except TimeoutError:
                entry["rejection_reason"] = "timeout"
                continue
            accept, reason, deltas = accepts_trial(best.audit, audit, best.source_audit)
            improved = accept and audit.connected_endpoints > best.audit.connected_endpoints
            entry.update(accepted=improved, score=audit.lexicographic_key(), deltas=deltas,
                         rejection_reason="" if improved else reason or "no_connectivity_gain")
            if improved:
                best.working_branch = Solution(best.placement, routing, audit, best.rigid_edge_unlocks)
                best.promote()

    def _try_waiver(self, best, request, witness, waiver, deadline):
        from ..placer.cpsat_placer import CPSATPlacementEngineV2, NoLegalPlacement

        # Activate only in a private trial. The advisor's proposal and input contract stay untouched.
        active = waiver.model_copy(update={"verified": True})
        contract = request.contract.model_copy(update={
            "equity_waivers": [*request.contract.equity_waivers, active],
        })
        board = request.board
        event = best.advisor_decisions[-1]
        event.applied = True
        action = f"equity:{waiver.waived_rule}"
        entry = dict(round=request.iteration, action=action, accepted=False, nets=request.target_nets,
                     score=None, witness=witness.signature, deltas={}, rejection_reason="")
        best.trials.append(entry)
        if waiver.waived_rule == "allow_power_neck_down":
            plan = best.placement
        else:
            local = request.model_copy(update={
                "contract": contract,
                "local_window": _joint_window(board, contract, best.placement, witness),
                "time_budget_s": max(0.001, min(3, (deadline - monotonic()) / 2)),
            })
            try:
                with measure("placement_ms"):
                    plan = CPSATPlacementEngineV2().place(local)
            except NoLegalPlacement:
                entry["rejection_reason"] = "no_legal_placement"
                return None
            if not _silkscreen_guard(board, best.placement)(plan):
                entry["rejection_reason"] = "new_silkscreen_overlap"
                return None
        remaining = deadline - monotonic()
        if remaining <= 0:
            entry["rejection_reason"] = "timeout"
            return None
        cap = 12. if waiver.waived_rule == "allow_power_neck_down" else repair_cap(board, self.pour_realization_mode)
        route_budget = min(cap, .8 * remaining)
        routing, audit = route_and_audit(
            self.router, board, contract, plan, request.target_nets, request.target_endpoints,
            ablation=self.ablation, pour_realization_mode=self.pour_realization_mode,
            iteration=request.iteration, time_budget_s=route_budget, unlocks=best.rigid_edge_unlocks,
        )
        score = entry["score"] = audit.lexicographic_key()
        accept, reason, entry["deltas"] = accepts_trial(best.audit, audit, best.source_audit)
        if not accept or score[1] >= best.audit.lexicographic_key()[1]:
            entry["rejection_reason"] = reason or "waiver_no_tier1_gain"
            return None
        entry["accepted"] = event.verified_improved = True
        best.contract = contract
        best.equity_waivers.append(active)
        return Trial(action, plan, unlocks=best.rigid_edge_unlocks), routing, audit

    @staticmethod
    def _prioritize(witnesses, audit):
        return min(witnesses, key=lambda w: (witness_priority(w, audit), -w.overflow_mm, w.signature), default=None)

    def _candidates(self, best, request, witness, counts, step, active):
        board, contract, plan = request.board, request.contract, best.placement
        unlocks = best.rigid_edge_unlocks
        candidates = []
        joint = self.placer.describe().supports_local_window
        if (request.iteration == 1 and not best.scheduling and best.working_branch is None
                and not (joint and request.benders_cuts)):
            action = "cpsat_preview" if joint else "port_channel_preview"
            both = bool(joint and best.audit.unconnected_endpoints and request.target_nets)
            preview_req = (request.model_copy(update={"time_budget_s": request.time_budget_s * 0.5})
                           if both and request.time_budget_s else request)
            with measure("placement_ms"):
                try:
                    proposal = self.placer.place(preview_req)
                except ValueError as exc:
                    from ..placer.cpsat_placer import NoLegalPlacement

                    if not isinstance(exc, NoLegalPlacement):
                        raise
                else:
                    candidates.append(Trial(action, proposal, unlocks=unlocks))
                # A global legal placement can still strand a pad when protected
                # layers leave fewer escape directions. Compare a channel-aware seed.
                if both:
                    proposal = PortChannelPlacerV2().place(preview_req)
                    candidates.append(Trial("port_channel_preview", proposal, unlocks=unlocks))
        if witness is None:
            return candidates
        nets = set(witness.object_refs) & active
        for pair in contract.diff_pairs:
            if pair.name in witness.object_refs:
                nets.update({pair.positive_net, pair.negative_net} & active)
        implicated = _witness_components(board, contract, witness)
        if nets:
            candidates.append(Trial("reroute_branch", plan, nets, unlocks))
            close = self._competing_branches(board, contract, nets, active)
            if close:
                candidates.append(Trial("reroute_branch", plan, nets | close, unlocks))
            from ..advisor.engine import blocking_nets_for_witness
            _, bnets = blocking_nets_for_witness(board, best.routing.result, witness)
            dp_nets = {n for pair in contract.diff_pairs for n in (pair.positive_net, pair.negative_net)}
            safe_blockers = [n for n in bnets if n in active and n not in nets and n not in dp_nets][:4]
            if safe_blockers:
                candidates.append(Trial("reroute_branch", plan, nets | set(safe_blockers), unlocks))
        poses = pose_map(board, plan)
        refs = component_refs(board)
        x0, y0, x1, y1 = witness.region_bbox.bounds
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cfg = [(group, members) for group, members in movable_blocks(board, contract)
               if members & implicated or group and group.pack_id in witness.object_refs]
        rounds = counts.get(witness.signature, 0)
        eligible = eligible_edge_passives(board, contract, witness, rounds)
        from ..placer.micro_perturb import diagnose_bottleneck, force_constraints, micro_perturb_trials

        scorer = PlacementScorer(request)
        if best.audit.unconnected_endpoints and not request.ablation.get("ablate_force_push"):
            forces = force_constraints(board, contract, plan, witness, best.routing)
            if forces:
                push = diagnose_bottleneck(board, contract, plan, witness, best.audit,
                                           eligible=eligible | unlocks, forces=forces)
                candidates.extend(micro_perturb_trials(scorer, plan, push, unlocks=unlocks,
                                                       source_audit=best.source_audit))

        diagnosis = diagnose_bottleneck(
            board, contract, plan, witness, best.audit, rounds=rounds,
            benders_cut=any(c.witness.signature == witness.signature for c in request.benders_cuts),
            eligible=eligible | unlocks,
        )
        if diagnosis.level == 2:
            candidates.extend(micro_perturb_trials(scorer, plan, diagnosis, unlocks=unlocks,
                                                   source_audit=best.source_audit))
        from ..placer.cpsat_placer import CPSATPlacementEngineV2, NoLegalPlacement

        if (joint and not isinstance(self.placer, CPSATPlacementEngineV2) and best.working_branch is None
                and (diagnosis.level == 3 or request.benders_cuts)):

            allowed = unlocks | eligible
            local = request.model_copy(update={
                "local_window": _joint_window(board, contract, plan, witness),
                "rigid_edge_unlocks": sorted(allowed),
            })
            try:
                with measure("placement_ms"):
                    proposal = self.placer.place(local)
            except NoLegalPlacement:
                # A hard no-good can exhaust a small window. Other trials still need evaluation.
                proposal = None
            if proposal is not None:
                candidates.append(Trial("joint_window_cpsat", proposal, nets, allowed))
        for ref in sorted(eligible):
            pose = poses[ref]
            dx, dy = pose.x_mm - cx, pose.y_mm - cy
            scale = max(hypot(dx, dy), 0.001)
            shifted = translate(plan, {ref}, step * dx / scale if dx or dy else step, step * dy / scale)
            candidates.append(Trial("unlock_rigid_edge_passive", shifted, nets, unlocks | {ref}))
            break
        quote_by_id = {quote.comp_id: quote for quote in best.routing.feedback.relocation_quotes
                       if quote.witness_signature == witness.signature}
        ink_ok = _silkscreen_guard(board, plan)
        joint_count = probes = 0
        for group, members in cfg:
            ref = refs.get(group.anchor_ref) if group else None
            pose = poses[ref or min(members)]
            quote = quote_by_id.get(pose.comp_id)
            dx, dy = (quote.dx_mm, quote.dy_mm) if quote else (pose.x_mm - cx, pose.y_mm - cy)
            if (group is None or group.allow_rotation) and scorer.rotation_allowed(members):
                if contract.diff_pairs and joint_count < 3 and probes < 12:
                    turns = rank_port_orientations(board, plan, contract, group or min(members), active)
                    turns.sort(key=lambda t: (t[2].polarity_crossings, t[2].inversions,
                                              port_face_misalignments(board, t[1], contract)))
                    rotations = [turn for angle, turn, _ in turns if angle]
                else:
                    rotations = [rotate_rigid_group(board, plan, group, angle) if group else
                                 rotate_component(plan, min(members), angle) for angle in (90, 180, 270)]
                for rotated in rotations:
                    if ink_ok(rotated):
                        candidates.append(Trial("rotate_rigid_group" if group else "rotate_component",
                                                rotated, unlocks=unlocks))
                    if joint_count >= 3 or probes >= 12:
                        continue
                    for sx, sy in _joint_shifts(board, rotated, members, (dx, dy), step):
                        if probes >= 12:
                            break
                        probes += 1
                        candidate = translate(rotated, members, sx, sy)
                        if ink_ok(candidate) and scorer.legal(candidate, unlocks, source_audit=best.source_audit):
                            action = "translate_and_rotate_group" if group else "translate_and_rotate_component"
                            candidates.append(Trial(action, candidate, nets, unlocks))
                            joint_count += 1
                            break
            norm = hypot(dx, dy)
            if norm:
                shifted = translate(plan, members, step * dx / norm, step * dy / norm)
                if ink_ok(shifted):
                    candidates.append(Trial("translate_rigid_group" if group else "relocate_passive",
                                            shifted, nets, unlocks))
        return candidates

    @staticmethod
    def _competing_branches(board, contract, nets, active):
        """Find other signal branches with common endpoint blocks."""
        critical = {pair.power_net for pair in contract.decoupling} | {
            net for pair in contract.diff_pairs for net in (pair.positive_net, pair.negative_net)
        }
        signal_nets = active - critical
        if not nets.intersection(signal_nets):
            return set()
        stops = defaultdict(set)
        for comp in board.components:
            for net in {pad.net for pad in comp.pads} & signal_nets:
                stops[net].add(comp.id)
        affected = set().union(*(stops[net] for net in nets & signal_nets))
        shared = [(len(affected & stops[net]), net) for net in signal_nets - nets if len(stops[net]) > 2]
        return {net for count, net in sorted(shared, key=lambda item: (-item[0], item[1]))[:2] if count > 1}

    @staticmethod
    def _affected(board, contract, best, trial, active, witness=None):
        original = pose_map(board, best.placement)
        new_poses = pose_map(board, trial.placement)
        moved = {p.comp_id for p in trial.placement.poses if p != original[p.comp_id]}
        nets = trial.nets | {p.net for comp in board.components if comp.id in moved for p in comp.pads}
        if moved:
            nets.update(colliding_routing_nets(board, contract, best.routing.result, new_poses, moved, active))
        if moved and contract.mobility_policies:
            policies = resolve_mobility_policies(board, contract)
            for ref in moved & policies.keys():
                nets.update(policies[ref].electrical_dependencies)
        for pair in contract.diff_pairs:
            linked = {pair.positive_net, pair.negative_net}
            if linked & nets:
                nets |= linked
        nets &= active
        if trial.action == "spread_escape" and moved:
            # Preserve distant bus trunks and plane fanout. Include both
            # poses so displaced lands can reconnect at the window boundary.
            bounds = [courtyard_world(c, poses[c.id]).bounds for c in board.components
                      if c.id in moved for poses in (original, new_poses)]
            x, y, u, v = zip(*bounds)
            reach = 5 * (board.default_via_diameter_mm + 2 * board.default_clearance_mm)
            return nets, BBox2D.from_bounds((min(x)-reach, min(y)-reach, max(u)+reach, max(v)+reach))
        if trial.action == "force_push_2d":
            # Redistribute all lanes sharing this throat end to end. Local
            # repair can retain the previous spine at its old centreline.
            return nets, None
        # Distinct hotspots on a global net must not schedule identical
        # board-wide ripups. Keep placement changes and paired chains whole.
        if witness and not moved and trial.action == "reroute_branch":
            fanout = Counter(p.net for c in board.components for p in c.pads if p.net in nets)
            paired = {n for pair in contract.diff_pairs for n in (pair.positive_net, pair.negative_net)}
            if not nets.intersection(paired) and any(count >= 8 for count in fanout.values()):
                x, y, u, v = witness.region_bbox.bounds
                cx, cy = (x + u) / 2, (y + v) / 2
                return nets, BBox2D.from_bounds((cx - 6, cy - 6, cx + 6, cy + 6))
        points = [(pose.x_mm, pose.y_mm) for pose in (*original.values(), *trial.placement.poses)
                  if pose.comp_id in moved]
        points.extend((new_poses[comp.id].x_mm, new_poses[comp.id].y_mm)
                      for comp in board.components if any(p.net in nets for p in comp.pads))
        routing = best.routing.result
        for track in routing.tracks:
            if track.net in nets:
                points.extend(((track.start_x_mm, track.start_y_mm), (track.end_x_mm, track.end_y_mm)))
        points.extend((via.x_mm, via.y_mm) for via in routing.vias if via.net in nets)
        if not points:
            return nets, None
        x, y = zip(*points)
        return nets, BBox2D.from_bounds((min(x) - 3, min(y) - 3, max(x) + 3, max(y) + 3))


def colliding_routing_nets(board, contract, routing, poses, moved, active):
    """Collect unlocked existing routing nets whose tracks or vias collide with moved parts."""
    if not moved or routing is None or (not routing.tracks and not routing.vias):
        return set()
    from shapely.geometry import LineString, Point
    from .._geometry import footprint_to_world
    from ..eval.copper import _track_points, _with_copper_layers
    from ..protocol import resolve_effective_rules

    rules = resolve_effective_rules(board, contract)
    margin = max(
        [
            board.default_clearance_mm,
            *(r.clearance_mm for r in contract.net_classes),
            *(v for v in (rules.hole_to_copper_clearance_mm, rules.diff_net_drill_clearance_mm,
                          rules.same_net_drill_clearance_mm) if v is not None),
            0.25,
        ]
    ) + 0.02
    layer_shapes = defaultdict(list)
    any_holes = []
    for comp in board.components:
        if comp.id not in moved:
            continue
        pose = poses[comp.id]
        for pad in comp.pads:
            layers = _with_copper_layers(pad, comp, pose, board.active_copper_layers)
            copper = footprint_to_world(pad.local_copper(), pose)
            if copper.area > 0 and layers:
                entry = (copper.bounds, copper, pad.net)
                for lid in layers:
                    layer_shapes[lid].append(entry)
            axis, drill_r = pad.local_hole_core()
            if drill_r > 0 or not axis.is_empty:
                hole = footprint_to_world(axis.buffer(drill_r, quad_segs=16) if drill_r else axis, pose)
                if not hole.is_empty:
                    any_holes.append((hole.bounds, hole, pad.net))
    if not layer_shapes and not any_holes:
        return set()

    def _hit(bounds, geom_fn, radius, items, skip_net=None):
        x0, y0, x1, y1 = bounds
        limit = radius + margin
        geom = None
        for (ax0, ay0, ax1, ay1), shape, pnet in items:
            if skip_net is not None and pnet == skip_net:
                continue
            if x1 < ax0 - limit or x0 > ax1 + limit or y1 < ay0 - limit or y0 > ay1 + limit:
                continue
            if geom is None:
                geom = geom_fn()
            if geom.distance(shape) <= limit:
                return True
        return False

    all_copper = [item for items in layer_shapes.values() for item in items]
    all_boxes = [item[0] for item in any_holes] + [item[0] for item in all_copper]
    gx0 = min(b[0] for b in all_boxes) - margin
    gy0 = min(b[1] for b in all_boxes) - margin
    gx1 = max(b[2] for b in all_boxes) + margin
    gy1 = max(b[3] for b in all_boxes) + margin
    colliding = set()
    for track in routing.tracks:
        if track.locked or track.mutation_policy == "preserve" or track.net not in active or track.net in colliding:
            continue
        r = track.width_mm / 2
        if not track.arc_angle_deg:
            sx, sy, ex, ey = track.start_x_mm, track.start_y_mm, track.end_x_mm, track.end_y_mm
            x0, x1 = (sx, ex) if sx <= ex else (ex, sx)
            y0, y1 = (sy, ey) if sy <= ey else (ey, sy)
            if x1 + r < gx0 or x0 - r > gx1 or y1 + r < gy0 or y0 - r > gy1:
                continue
            b = (x0, y0, x1, y1)
            pts = [(sx, sy), (ex, ey)]
        else:
            pts = _track_points(track)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            b = (min(xs), min(ys), max(xs), max(ys))
            if b[2] + r < gx0 or b[0] - r > gx1 or b[3] + r < gy0 or b[1] - r > gy1:
                continue
        geom_fn = lambda p=pts: LineString(p) if len(p) >= 2 and p[0] != p[-1] else Point(p[0])
        if _hit(b, geom_fn, r, any_holes) or _hit(b, geom_fn, r, layer_shapes.get(track.layer_id, ()), skip_net=track.net):
            colliding.add(track.net)
    for via in routing.vias:
        if via.locked or via.mutation_policy == "preserve" or via.net not in active or via.net in colliding:
            continue
        r = max(via.diameter_mm, via.drill_mm) / 2
        vx, vy = via.x_mm, via.y_mm
        if vx + r < gx0 or vx - r > gx1 or vy + r < gy0 or vy - r > gy1:
            continue
        b = (vx, vy, vx, vy)
        geom_fn = lambda x=vx, y=vy: Point(x, y)
        if _hit(b, geom_fn, r, any_holes) or _hit(b, geom_fn, r, all_copper):
            colliding.add(via.net)
    return colliding
