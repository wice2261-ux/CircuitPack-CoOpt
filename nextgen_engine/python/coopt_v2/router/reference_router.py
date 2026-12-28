"""Clearance-checked reference routing for full boards and counterfactual slices."""

import hashlib
from collections import defaultdict
from itertools import pairwise, product
from math import dist, inf
from time import monotonic

from shapely.geometry import Point, box
from shapely.ops import unary_union

from ..protocol.rules import dedicated_plane_layers, dedicated_plane_nets
from ..adapters import resolve_contract_v2
from ..waivers import effective_contract
from ..eval import audit_board_v2
from ..eval.copper import _pad_copper, _track_points
from ..protocol import (
    BBox2D, ComponentPoseV2, ConflictWitness, EngineCapabilities, Feedbackv2,
    RelocationQuote, RoutingEngineV2, RoutingOutputV2, RoutingResultV2, TrackV2, ViaV2,
    assert_capabilities_compatible,
)
from ..protocol.feedback import DecouplingFeedback
from ._clearance import ClearanceIndex, path_shape
from ._pair import PairSearch
from ._search import Path, Search


def _matches(ref, key):
    return (ref.comp_id, ref.pad_number, ref.net) == (key[0], key[1], key[3]) and (
        not ref.pad_id or ref.pad_id == key[2]
    )


def _around(points, extra=0.0):
    x, y = zip(*points)
    return BBox2D.from_bounds((min(x) - extra, min(y) - extra, max(x) + extra, max(y) + extra))


class ReferenceRoutingEngineV2(RoutingEngineV2):
    def __init__(self, *, grid_pitch_mm=0.20, max_passes=2):
        if grid_pitch_mm <= 0 or max_passes < 1:
            raise ValueError("Routing requires a positive grid pitch and at least one pass")
        self.grid_pitch_mm = grid_pitch_mm
        self.max_passes = max_passes

    def describe(self):
        return EngineCapabilities(
            engine_name="reference-v2", engine_version="0.2.0", role="routing",
            semantic_capabilities=["certain_connectivity.v1", "length_metric.trace_2d.v1",
                                   "preserved_features.v1", "writeback_expressibility.v1"],
            supports_polygon_regions=True, supports_typed_endpoints=True,
            supports_coupled_diff_pair=True, supports_4layer_plane_fanout=True, supports_local_window=True,
            supports_witness_levels=["HEURISTIC_CONGESTION", "OBSERVED_GEOM_VIOLATION", "CAPACITY_CUT_PROOF"],
        )

    def route(self, request):
        board = request.board
        assert_capabilities_compatible(self.describe(), board, request.contract)
        if board.authorized_via_spans is not None and board.active_copper_layers not in board.authorized_via_spans:
            raise ValueError("Reference router requires authorized through vias")
        if any(v.span_kind != "known_through" for v in board.vias):
            raise ValueError("Reference router only supports known through vias")
        contract, _ = resolve_contract_v2(board, request.contract)
        contract = effective_contract(board, contract)
        request = request.model_copy(update={"contract": contract})
        started = monotonic()
        deadline = started + request.time_budget_s if request.time_budget_s is not None else inf
        local_retry = (self.max_passes > 1 and request.local_window is not None and
                       request.previous_routing is not None)
        best_session = best_report = None
        priority, reroute, previous = [], None, None
        for attempt in range(self.max_passes):
            session = _RouteSession(request, self.grid_pitch_mm, deadline, priority, reroute, previous)
            branch_nets = session.refinable_nets()
            if local_retry and branch_nets and request.time_budget_s is not None:
                session.search.deadline = started + request.time_budget_s * 0.45
            session.run()
            report = session.audit()
            if best_report is None or report.lexicographic_key() < best_report.lexicographic_key():
                best_session, best_report = session, report
            failed = report.unrouted_nets
            if local_retry:
                if branch_nets.intersection(failed) and monotonic() < deadline and attempt == 0:
                    fine_session = self._refine(session, request, branch_nets, deadline)
                    fine_report = fine_session.audit()
                    if fine_report.lexicographic_key() < best_report.lexicographic_key():
                        best_session, best_report = fine_session, fine_report
                break
            if not failed or session.search.timed_out:
                break
            reroute = session.retry_nets(failed)
            next_priority = sorted(set(failed) & reroute, key=lambda net: (-len(session.groups[net]), net))
            if next_priority == priority:
                break
            priority = next_priority
            previous = RoutingResultV2(tracks=session.tracks, vias=session.vias)
        return best_session.output(best_report)

    def _refine(self, session, request, nets, deadline):
        # The coarse pass follows the planner prices. A denser local retry
        # can use narrow channels that were invisible to the coarser graph.
        fine_request = request.model_copy(update={"channel_prices": {}, "layer_hints": {}})
        previous = RoutingResultV2(tracks=session.tracks, vias=session.vias)
        priority = sorted(nets, key=lambda net: (-session.terminal_span(net), net))
        pitch = round(self.grid_pitch_mm * 0.9, 12)
        refined = _RouteSession(fine_request, pitch, deadline, priority, nets, previous)
        refined.notes.append(f"Retried local signal branches at {pitch:g} mm grid pitch.")
        refined.run()
        return refined


class _RouteSession:
    def __init__(self, request, pitch, deadline, priority, reroute=None, previous=None):
        self.request = request
        self.board, self.contract = request.board, request.contract
        self.poses = {c.id: ComponentPoseV2.from_component(c) for c in self.board.components}
        self.poses.update((pose.comp_id, pose) for pose in request.placement.poses)
        window = box(*request.local_window.bounds) if request.local_window else None
        pads = list(_pad_copper(self.board, self.poses))
        previous = previous or request.previous_routing or RoutingResultV2.from_board(self.board)
        if request.target_nets is not None:
            targets = set(request.target_nets)
        elif window is not None:
            targets = {item.net for item in pads if item.net and window.intersects(item.geometry)}
            targets.update(t.net for t in previous.tracks if window.intersects(path_shape(_track_points(t))))
            targets.update(v.net for v in previous.vias if window.covers(Point(v.x_mm, v.y_mm)))
        else:
            targets = {item.net for item in pads if item.net}
        # A coupled pair is a single routing unit.
        for pair in self.contract.diff_pairs:
            pair_nets = {pair.positive_net, pair.negative_net}
            if targets & pair_nets:
                targets.update(pair_nets)
        self.targets = targets
        self.active_nets = targets if reroute is None else set(reroute) & targets
        for pair in self.contract.diff_pairs:
            pair_nets = {pair.positive_net, pair.negative_net}
            if self.active_nets & pair_nets:
                self.active_nets.update(pair_nets)
        self.priority = priority
        overrides = defaultdict(list)
        for ref in request.target_endpoints:
            overrides[ref.net].append(ref)
        self.endpoint_refs = {}
        self.groups = defaultdict(list)
        for pad in pads:
            key = pad.endpoint
            if pad.net not in self.active_nets or (
                pad.net in overrides and not any(_matches(ref, key) for ref in overrides[pad.net])
            ):
                continue
            if key in self.endpoint_refs or not pad.layers:
                continue
            if window is not None and not window.covers(pad.center):
                continue
            terminal = ((pad.center.x, pad.center.y), pad.layers)
            self.endpoint_refs[key] = terminal
            self.groups[pad.net].append({terminal})
        def fixed(item):
            return (item.locked or item.mutation_policy == "preserve" or
                    self.contract.run_policy.routing_retention == "preserve_existing")

        fixed_tracks = {track.id: track for track in self.board.tracks if fixed(track)}
        fixed_vias = {via.id: via for via in self.board.vias if fixed(via)}
        keep_outside = window is not None
        self.tracks = list(({track.id: track for track in previous.tracks if fixed(track) or track.net not in self.active_nets
                             or keep_outside and not window.covers(path_shape(_track_points(track)))} | fixed_tracks).values())
        self.vias = list(({via.id: via for via in previous.vias if fixed(via) or via.net not in self.active_nets
                           or keep_outside and not window.covers(Point(via.x_mm, via.y_mm))} | fixed_vias).values())
        if window is not None:
            for track in self.tracks:
                if track.net not in self.active_nets:
                    continue
                interior = window.buffer(-track.width_mm / 2 - 0.002)
                overlap = interior.intersection(path_shape(_track_points(track)))
                if overlap.is_empty:
                    continue
                node = overlap.representative_point()
                terminal = ((node.x, node.y), (track.layer_id,))
                if not any(terminal in group for group in self.groups[track.net]):
                    self.groups[track.net].append({terminal})
        self.ids = {item.id for item in (*self.tracks, *self.vias)}
        self.index = ClearanceIndex(request.routing_geometry(), self.contract, self.poses, self.tracks, self.vias,
                                    request.local_window)
        self.search = Search(self.index, self.board, request, pitch, deadline)
        self.failures = []
        self.pair_nets = {}
        self.notes = []

    def refinable_nets(self):
        pair_nets = {net for pair in self.contract.diff_pairs for net in (pair.positive_net, pair.negative_net)}
        power = {pair.power_net for pair in self.contract.decoupling}
        planes = dedicated_plane_nets(self.board, self.contract)
        return {net for net in self.active_nets - pair_nets - power - planes
                if sum(key[-1] == net for key in self.endpoint_refs) >= 2}

    def terminal_span(self, net):
        points = [point for key, (point, _) in self.endpoint_refs.items() if key[-1] == net]
        if not points:
            return 0
        bounds = _around(points).bounds
        return bounds[2] - bounds[0] + bounds[3] - bounds[1]

    def _resolve(self, ref):
        if ref is None:
            return None
        return next((pad for key, pad in self.endpoint_refs.items() if _matches(ref, key)), None)

    def _merge(self, net, a, b, vertices=()):
        groups = self.groups[net]
        left = next((group for group in groups if a in group), None)
        right = next((group for group in groups if b in group), None)
        if left is None:
            left = {a}
            groups.append(left)
        left.update(vertices)
        if right is not None and right is not left:
            left.update(right)
            groups.remove(right)
        left.add(b)

    def _id(self, kind, net, geometry):
        base = hashlib.blake2s(repr((kind, net, geometry)).encode("utf-8"), digest_size=8).hexdigest()
        result = base
        next_id = 0
        while result in self.ids:
            next_id += 1
            result = hashlib.blake2s(f"{base}:{next_id}".encode(), digest_size=8).hexdigest()
        self.ids.add(result)
        return result

    def _emit(self, net, path, width=None):
        default, _, drill, diameter = self.index.rule(net)
        width = default if width is None else width
        tracks = []
        for layer, points in path.spans:
            for a, b in pairwise(points):
                if dist(a, b) < 1e-8:
                    continue
                tracks.append(TrackV2(ownership='router_generated', id=self._id("line", net, (layer, a, b)), net=net, layer_id=layer,
                                      start_x_mm=a[0], start_y_mm=a[1], end_x_mm=b[0], end_y_mm=b[1],
                                      width_mm=width))
        vias = [ViaV2(ownership='router_generated', id=self._id("via", net, point), net=net, x_mm=point[0], y_mm=point[1],
                      diameter_mm=diameter, drill_mm=drill) for point in path.vias]
        self.tracks.extend(tracks)
        self.vias.extend(vias)
        self.index.add(tracks, vias)

    def _wire(self, net, a, b, *, width=None, max_vias=3, direct_only=False):
        path = self.search.wire(net, a, b, width=width, max_vias=max_vias, direct_only=direct_only)
        if path is None:
            return False
        self._emit(net, path, width)
        self._merge(net, a, b, path.vertices(self.index.active))
        return True

    def run(self):
        # Establish the critical short traces before allocating general channels.
        for pair in self.contract.decoupling:
            if self.search.timed_out:
                break
            if pair.power_net not in self.active_nets:
                continue
            a, b = self._resolve(pair.cap_endpoint), self._resolve(pair.target_endpoint)
            if a and b and not self._wire(pair.power_net, a, b, max_vias=1):
                self.failures.append(("decoupling_detour", [pair.power_net, pair.cap_endpoint.comp_id,
                                                            pair.target_endpoint.comp_id], [a[0], b[0]],
                                      ["relocate_passive", "reroute_branch"]))
        for pair in self.contract.diff_pairs:
            if self.search.timed_out:
                break
            if {pair.positive_net, pair.negative_net} <= self.active_nets:
                self._diff_pair(pair)
        for net in sorted(self.active_nets, key=self._net_order):
            if self.search.timed_out:
                break
            if net in self.pair_nets:
                continue
            if net in dedicated_plane_nets(self.board, self.contract):
                self._fanout(net)
            self._branch(net)

    def _net_order(self, net):
        return (net not in self.priority, self.priority.index(net) if net in self.priority else 0,
                -len(self.groups[net]), self.terminal_span(net), net)

    def _diff_pair(self, pair):
        nets = pair.positive_net, pair.negative_net
        for net in nets:
            self.pair_nets[net] = pair
        stages = []
        for stage in pair.stages:
            ports = {ref.role: self._resolve(ref) for ref in stage.endpoint_refs}
            stages.append((stage.comp_id, ports))
        if not stages and not pair.flow_chain:
            groups = [[min(group) for group in self.groups[net]] for net in nets]
            if all(len(group) == 2 for group in groups):
                a, b = groups
                if dist(a[0][0], b[0][0]) + dist(a[1][0], b[1][0]) > (
                    dist(a[0][0], b[1][0]) + dist(a[1][0], b[0][0])
                ):
                    b.reverse()
                stages = [("", {"diff_pos_out": a[0], "diff_neg_out": b[0]}),
                          ("", {"diff_pos_in": a[1], "diff_neg_in": b[1]})]
        if len(stages) < 2:
            return

        def paired_link(a, b, stage, refs):
            if not all((*a, *b)):
                return False
            available = min(pair.max_vias - sum(via.net == net for via in self.vias) for net in nets)
            paths = PairSearch(self.search, pair, max(0, available)).find(a, b, stage)
            if paths is None:
                coords = [terminal[0] for terminal in (*a, *b)]
                self.failures.append(("diff_pair_sweep_blocked", [pair.name, *nets, *filter(None, refs)], coords,
                                      ["rotate_rigid_group", "translate_rigid_group", "reroute_branch"]))
                return False
            for net, start, end, path in zip(nets, a, b, paths):
                self._emit(net, path, pair.width_mm)
                self._merge(net, start, end, path.vertices(self.index.active))
            return True

        for i, ((left_id, left), (right_id, right)) in enumerate(pairwise(stages)):
            outgoing = tuple(left.get(f"diff_{polarity}_out") for polarity in ("pos", "neg"))
            incoming = tuple(right.get(f"diff_{polarity}_in") for polarity in ("pos", "neg"))
            paired_link(outgoing, incoming, 2 * i, (left_id, right_id))
            if i + 2 < len(stages):
                next_out = tuple(right.get(f"diff_{polarity}_out") for polarity in ("pos", "neg"))
                if incoming != next_out:
                    paired_link(incoming, next_out, 2 * i + 1, (right_id,))
        self._pair_auxiliary_pads(pair, stages)

    def _pair_auxiliary_pads(self, pair, stages):
        # Extra equivalent connector pads attach only to their own stage. A
        # failed core lane sweep can never be approximated by two independent wires.
        for polarity, net in (("pos", pair.positive_net), ("neg", pair.negative_net)):
            stage_pads = defaultdict(set)
            for comp_id, ports in stages:
                stage_pads[comp_id].update(ports[role] for role in (f"diff_{polarity}_in", f"diff_{polarity}_out")
                                           if ports.get(role) is not None)
            core = set().union(*stage_pads.values())
            for key, terminal in self.endpoint_refs.items():
                if key[3] != net or terminal in core or self.search.timed_out:
                    continue
                preferred = stage_pads.get(key[0], core)
                if not preferred:
                    continue
                nearest = min(preferred, key=lambda pad: (dist(pad[0], terminal[0]), pad))
                anchor = next(group for group in self.groups[net] if nearest in group)
                if terminal in anchor:
                    continue
                candidates = sorted(anchor, key=lambda pad: (dist(pad[0], terminal[0]), pad))
                budget = max(0, pair.max_vias - sum(via.net == net for via in self.vias))
                if not any(self._wire(net, terminal, pad, width=pair.width_mm, max_vias=budget)
                           for pad in candidates[:5]):
                    self.failures.append(("pad_escape_blocked", [net, key[0]], [terminal[0], nearest[0]],
                                          ["reroute_branch"]))

    def _fanout(self, net):
        plane_layers = [layer for layer, value in dedicated_plane_layers(self.board, self.contract).items()
                        if net in value]
        plane_parts = []
        for layer in plane_layers:
            plane = unary_union([item.geometry for item in self.index.items[layer]
                                if item.kind == "COPPER" and item.net == net])
            parts = plane.geoms if hasattr(plane, "geoms") else (plane,)
            plane_parts.extend((layer, part) for part in parts if not part.is_empty)
        if not plane_parts:
            return
        width, _, _, diameter = self.index.rule(net)
        anchors = {}
        endpoints = [min(group) for group in self.groups[net] if len(group) == 1]
        for terminal in endpoints:
            point, layers = terminal
            for i, (plane_layer, shape) in enumerate(plane_parts):
                if plane_layer in layers and shape.distance(Point(point)) <= diameter / 2:
                    self._merge(net, terminal, anchors.setdefault(i, terminal))
                    break
                grid = self.search.grid((point,), 1.6)
                candidates = [point, *(grid.point(*node) for node in grid.nearby(point, 6))]
                via = next((p for p in candidates if shape.distance(Point(p)) < diameter / 2 - 0.001
                            and self.search.via_ok(net, p, diameter)
                            and any(self.search.track_ok(net, (point, p), layer, width) for layer in layers)),
                           None)
                if via is not None:
                    layer = next(layer for layer in layers if self.search.track_ok(net, (point, via), layer, width))
                    self._emit(net, Path([(layer, (point, via))], [via]))
                    self._merge(net, terminal, anchors.setdefault(i, terminal), [(via, self.index.active)])
                    break

    def _branch(self, net):
        """Connect nearest components of the evolving tree and reuse existing branches."""
        groups = self.groups[net]
        failed = set()
        attempts = 0
        while len(groups) > 1 and not self.search.timed_out:
            options = []
            for i, left in enumerate(groups):
                for right in groups[i + 1:]:
                    candidates = [(dist(a[0], b[0]) + (0 if set(a[1]) & set(b[1]) else 2), a, b)
                                  for a, b in product(left, right) if (a, b) not in failed and (b, a) not in failed]
                    options.extend(sorted(candidates)[:3])
            options = sorted(options)[:7]
            for _, a, b in options:
                attempts += 1
                if self._wire(net, a, b):
                    break
                failed.add((a, b))
                if self.search.timed_out or attempts >= 15:
                    self.failures.append(("pad_escape_blocked", [net], [a[0], b[0]],
                                          ["relocate_passive", "reroute_branch"]))
                    return
            else:
                if options:
                    _, a, b = options[0]
                    self.failures.append(("pad_escape_blocked", [net], [a[0], b[0]],
                                          ["relocate_passive", "reroute_branch"]))
                return

    def retry_nets(self, failures):
        """Rip up failed branches and nearby mutable competitors, keeping other copper intact."""
        forced = set(failures) - self.pair_nets.keys()
        for _, _, points, _ in self.failures:
            region = box(*_around(points, 0.7).bounds)
            forced.update(track.net for track in self.tracks
                          if not track.locked and track.mutation_policy != 'preserve' and track.net in self.active_nets and track.net not in self.pair_nets
                          and region.intersects(path_shape(_track_points(track))))
        for load in self.request.channel_loads:
            if load.overflow_mm > 0:
                forced.update(net for net in load.net_refs if net in self.active_nets and net not in self.pair_nets)
        return forced

    def audit(self):
        result = RoutingResultV2(engine_name="reference-v2", tracks=self.tracks, vias=self.vias)
        return audit_board_v2(self.board, self.request.placement, result, self.contract,
                              target_nets=self.targets, target_endpoints=self.request.target_endpoints)

    def _witness(self, number, kind, refs, points, actions):
        span = _around(points, 0.3)
        shapes = box(*span.bounds)
        blockers = sorted(comp_id for comp_id, pose in self.poses.items() if shapes.covers(Point(pose.x_mm, pose.y_mm)))
        relevant = set(blockers) | set(refs)
        pose_values = sorted((pose.comp_id, pose.x_mm, pose.y_mm, pose.angle_deg, pose.layer)
                             for pose in self.poses.values() if pose.comp_id in relevant)
        return ConflictWitness(
            witness_id=f"route-{self.request.iteration}-{number}", kind=kind, evidence_level="HEURISTIC_CONGESTION",
            object_refs=sorted(set(refs)), region_bbox=span, layer_ids=list(self.index.active),
            blocking_comp_ids=blockers,
            pose_digest=hashlib.sha256(repr(pose_values).encode()).hexdigest(), suggested_actions=actions,
        )

    def _quotes(self, witnesses):
        fixed = {lock.comp_ref for lock in self.contract.spatial_locks if lock.lock_type in ("fixed", "board_edge")}
        passives = [comp for comp in self.board.components if not comp.locked and len(comp.pads) == 2
                    and comp.id not in fixed and comp.designator not in fixed]
        quotes = []
        for witness in witnesses:
            x0, y0, x1, y1 = witness.region_bbox.bounds
            center = (x0 + x1) / 2, (y0 + y1) / 2
            candidates = []
            for comp in passives:
                pose = self.poses[comp.id]
                separation = dist((pose.x_mm, pose.y_mm), center)
                if (x0 - 0.8 <= pose.x_mm <= x1 + 0.8 and y0 - 0.8 <= pose.y_mm <= y1 + 0.8
                        and separation < 4.0):
                    candidates.append((separation, comp.id, pose))
            for separation, comp_id, pose in sorted(candidates)[:3]:
                dx, dy = pose.x_mm - center[0], pose.y_mm - center[1]
                step = 0.6
                saved_detour = max(0.0, 2.0 + witness.overflow_mm - 0.3 * separation)
                if saved_detour > step:
                    scale = step / separation if separation > 1e-9 else 0
                    quotes.append(RelocationQuote(comp_id=comp_id, dx_mm=dx * scale or (step if not dy else 0),
                                                  dy_mm=dy * scale, cost=step - saved_detour,
                                                  witness_signature=witness.signature))
        return sorted(quotes, key=lambda quote: (quote.cost, quote.comp_id))

    def output(self, report):
        failures = list(self.failures)
        if self.search.timed_out:
            failures.append(("solver_timeout", list(self.targets), [self.search.bounds[:2], self.search.bounds[2:]],
                             ["reroute_branch"]))
        witnesses = [self._witness(i, *failure) for i, failure in enumerate(failures)]
        labels = set(report.unconnected_endpoints)
        disconnected = defaultdict(list)
        seen = set()
        for item in _pad_copper(self.board, self.poses):
            if item.ref in labels and item.net in self.targets and item.endpoint not in seen:
                disconnected[item.net].append(item)
                seen.add(item.endpoint)
        for net, items in sorted(disconnected.items()):
            refs = [net, *(item.endpoint[0] for item in items)]
            centers = [(item.center.x, item.center.y) for item in items]
            witness = self._witness(len(witnesses), "unconnected_endpoint", refs, centers, ["reroute_branch"])
            witnesses.append(witness.model_copy(update={"evidence_level": "OBSERVED_GEOM_VIOLATION"}))
        for pair in report.diff_pair_reports:
            for a, b in pair.polarity_crossings:
                poses = [self.poses[comp.id] for comp in self.board.components if comp.designator in (a, b)]
                if poses:
                    witness = self._witness(len(witnesses), "diff_pair_polarity_cross",
                                            [pair.pair_name, *(p.comp_id for p in poses)],
                                            [(p.x_mm, p.y_mm) for p in poses], ["rotate_rigid_group"])
                    witnesses.append(witness.model_copy(update={"evidence_level": "OBSERVED_GEOM_VIOLATION"}))
        for load in self.request.channel_loads:
            if load.overflow_mm <= 0 or load.edge_id not in self.request.channel_regions:
                continue
            bounds = self.request.channel_regions[load.edge_id].bounds
            witness = self._witness(len(witnesses), "channel_overflow", load.net_refs,
                                    [bounds[:2], bounds[2:]], ["translate_rigid_group", "reroute_branch"])
            witnesses.append(witness.model_copy(update={"layer_ids": load.layer_ids, "signature": ""}))
            witnesses[-1] = ConflictWitness.model_validate({
                **witnesses[-1].model_dump(), "demand_mm": load.demand_mm, "capacity_mm": load.capacity_mm,
                "overflow_mm": load.overflow_mm,
            })
        converged = report.lexicographic_key()[:2] == (0, 0)
        feedback = Feedbackv2(
            solve_status=("unverified" if converged else "budget_exhausted"
                          if monotonic() >= self.search.deadline else "search_exhausted"),
            iteration=self.request.iteration, converged=converged,
            routed_ratio=report.net_routed_ratio, unrouted_nets=report.unrouted_nets, witnesses=witnesses,
            channel_loads=self.request.channel_loads, relocation_quotes=self._quotes(witnesses),
            connected_endpoints=report.connected_endpoints, total_endpoints=report.total_endpoints,
            unconnected_endpoints=report.unconnected_endpoints,
            decoupling_stats=[DecouplingFeedback(
                cap_ref=item.cap_ref, target=f"{item.target_ic}.{item.target_pin}",
                geom_dist_mm=item.pad_geom_dist_mm, routed_len_mm=item.routed_path_len_mm,
            ) for item in report.decoupling_reports],
            notes=self.notes,
        )
        return RoutingOutputV2(result=RoutingResultV2(engine_name="reference-v2", tracks=self.tracks,
                                                     vias=self.vias), feedback=feedback)
