"""Deterministic orthogonal routing on a coarse congestion grid."""

from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from math import floor, hypot

from cpco.ir import BBox2D, BoardIR, DiffPairConstraint, TrackSegment, ViaInstance
from cpco.pack.clustering import is_ground_net, is_power_net
from cpco.spi import (
    ComponentPose, CongestionHotspot, DecouplingDetour, DiffPairViolation, RoutingEngine,
    RoutingFeedback, RoutingOutput, RoutingRequest, RoutingResult,
)

from .geometry import decoupling_distance_mm, pad_world_xy, segment_intersects_bbox, track_keepouts

XY = tuple[float, float]
Cell = tuple[int, int, int]  # Layer, grid x, grid y; cells are 1 mm square.
Segment = tuple[int, XY, XY]
_CAPACITY = 3


@dataclass(frozen=True)
class _Terminal:
    ref: str
    pin: str
    point: XY
    layers: tuple[int, ...]


@dataclass(frozen=True)
class _Candidate:
    segments: tuple[Segment, ...]
    vias: tuple[XY, ...] = ()


def _distance(a: XY, b: XY) -> float:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _cell(layer: int, point: XY) -> Cell:
    return layer, floor(point[0]), floor(point[1])


def _cells(layer: int, start: XY, end: XY) -> Iterator[Cell]:
    _, x1, y1 = _cell(layer, start)
    _, x2, y2 = _cell(layer, end)
    if x1 == x2 or y1 == y2:
        for x in range(min(x1, x2), max(x1, x2) + 1):
            for y in range(min(y1, y2), max(y1, y2) + 1):
                yield layer, x, y
    else:
        # Existing locked tracks can be diagonal.
        steps = 2 * max(abs(x2 - x1), abs(y2 - y1))
        for i in range(steps + 1):
            ratio = i / steps
            point = tuple(a + ratio * (b - a) for a, b in zip(start, end))
            yield _cell(layer, point)


def _within(point: XY, bounds: BBox2D, margin: float = 0) -> bool:
    x, y = point
    return (bounds.min_x_mm - margin <= x <= bounds.max_x_mm + margin
            and bounds.min_y_mm - margin <= y <= bounds.max_y_mm + margin)


class _Grid:
    def __init__(self, board: BoardIR, layers: tuple[int, ...]):
        from coopt_v2.eval.copper import _track_points

        self.bounds = board.board_outline_bbox
        self.layers = layers
        self.track_zones = {layer: track_keepouts(board.keepouts, layer) for layer in layers}
        self.via_zones = [
            (zone.layer_id, zone.bbox) for zone in board.keepouts
            if zone.bbox is not None and (zone.layer_id == 12 or zone.layer_id in layers)
            and (not zone.prohibit_types or "VIA" in {kind.upper() for kind in zone.prohibit_types})
        ]
        self.occupied: Counter[Cell] = Counter()
        self.failures: Counter[Cell] = Counter()
        for track in board.tracks:
            if track.locked:
                self.occupied.update({cell for a, b in pairwise(_track_points(track))
                                      for cell in _cells(track.layer_id, a, b)})

    def via_blocks(self, point: XY, radius: float) -> set[Cell]:
        failures = {
            _cell(layer if layer != 12 else self.layers[0], point)
            for layer, bounds in self.via_zones if _within(point, bounds, radius)
        }
        if self.bounds is not None and not _within(point, self.bounds, -radius):
            failures.add(_cell(self.layers[0], point))
        return failures

    def blocked_segment(self, segment: Segment, width: float) -> set[Cell]:
        layer, start, end = segment
        blocked = set()
        if self.bounds is not None:
            blocked.update(_cell(layer, point) for point in (start, end) if not _within(point, self.bounds))
        for zone in self.track_zones[layer]:
            if not segment_intersects_bbox(start, end, zone, width / 2):
                continue
            blocked.update(
                cell for cell in _cells(layer, start, end)
                if _within((cell[1] + 0.5, cell[2] + 0.5), zone, width / 2 + 0.5)
            )
        return blocked

    def evaluate(self, candidate: _Candidate, width: float, diameter: float):
        blocked = set()
        occupied = set()
        length = 0.0
        for segment in candidate.segments:
            length += _distance(*segment[1:])
            occupied.update(_cells(*segment))
            blocked.update(self.blocked_segment(segment, width))
        for point in candidate.vias:
            occupied.update(_cell(layer, point) for layer in self.layers)
            blocked.update(self.via_blocks(point, diameter / 2))
        overflow = {cell for cell in occupied if self.occupied[cell] >= _CAPACITY}
        return (len(blocked), len(overflow), len(candidate.vias), length), occupied, blocked | overflow


def _path(layer: int, *points: XY) -> tuple[Segment, ...]:
    return tuple((layer, a, b) for a, b in pairwise(points) if _distance(a, b) > 1e-9)


def _orthogonal(layer: int, start: XY, end: XY, detours: bool):
    x, y = start
    u, v = end
    yield _path(layer, start, (u, y), end)
    yield _path(layer, start, (x, v), end)
    if detours:
        for offset in (-2.0, 2.0):
            middle_y = (y + v) / 2 + offset
            middle_x = (x + u) / 2 + offset
            yield _path(layer, start, (x, middle_y), (u, middle_y), end)
            yield _path(layer, start, (middle_x, y), (middle_x, v), end)


def _fanout(pad: _Terminal, inner: int, grid: _Grid, width: float, diameter: float):
    if inner in pad.layers:
        return pad.point, (), ()
    x, y = pad.point
    for dx, dy in ((0.6, 0), (0, 0.6), (-0.6, 0), (0, -0.6)):
        end = (x + dx, y + dy)
        stub = (pad.layers[0], pad.point, end)
        if not grid.blocked_segment(stub, width) and not grid.via_blocks(end, diameter / 2):
            return end, (stub,), (end,)
    return pad.point, (), (pad.point,)


def _candidates(a: _Terminal, b: _Terminal, outer: tuple[int, ...], inner: int | None,
                grid: _Grid, width: float, diameter: float):
    if inner is not None:
        start, start_stub, start_via = _fanout(a, inner, grid, width, diameter)
        end, end_stub, end_via = _fanout(b, inner, grid, width, diameter)
        for path in _orthogonal(inner, start, end, True):
            yield _Candidate(start_stub + path + end_stub, start_via + end_via)
    else:
        for i, layer in enumerate(outer):
            vias = tuple(pad.point for pad in (a, b) if layer not in pad.layers)
            for path in _orthogonal(layer, a.point, b.point, i == 0 or not vias):
                yield _Candidate(path, vias)


def _mst(pads: list[_Terminal]):
    remaining = set(range(1, len(pads)))
    closest = {j: (_distance(pads[0].point, pads[j].point), 0) for j in remaining}
    while remaining:
        j = min(remaining, key=lambda index: (*closest[index], index))
        yield closest[j][1], j
        remaining.remove(j)
        for k in remaining:
            candidate = (_distance(pads[j].point, pads[k].point), j)
            if candidate < closest[k]:
                closest[k] = candidate


def _routing_edges(pads: list[_Terminal], decoupling):
    # Install the selected decoupling links before completing the tree with MST edges.
    roots = list(range(len(pads)))

    def root(index):
        while roots[index] != index:
            index = roots[index]
        return index

    preferred = []
    for rule in decoupling:
        choices = (
            (_distance(pad.point, target.point), i, j) for i, pad in enumerate(pads)
            if pad.ref == rule.cap_ref for j, target in enumerate(pads)
            if target.ref == rule.target_ic and (not rule.target_pin or rule.target_pin == target.pin)
        )
        closest = min(choices, default=None)
        if closest is not None:
            preferred.append(closest[1:])
    preferred_links = set(preferred)
    for a, b in (*preferred, *_mst(pads)):
        start, end = root(a), root(b)
        if start != end:
            roots[start] = end
            yield pads[a], pads[b], (a, b) in preferred_links


def _copper_layers(board: BoardIR) -> tuple[int, ...]:
    # The reader lists inactive inner layers too. The layer count limits their use.
    copper = {layer.layer_id for layer in board.layers if layer.is_copper}
    if not board.layers:
        copper = {1, 2, *range(15, 15 + max(0, board.copper_layer_count - 2))}
    defined = {layer.layer_id for layer in board.layers}
    copper.update({1, 2} - defined)
    return tuple(sorted(copper)[:max(1, board.copper_layer_count)])


def _terminals(request: RoutingRequest, layers: tuple[int, ...]):
    supplied = {pose.comp_id: pose for pose in request.placement.poses}
    poses = {}
    pads = defaultdict(list)
    for part in request.board.components:
        pose = supplied.get(part.id)
        if pose is None:
            pose = ComponentPose(
                comp_id=part.id, designator=part.designator, x_mm=part.x_mm, y_mm=part.y_mm,
                angle_deg=part.angle_deg, layer=part.layer,
            )
        elif pose.designator != part.designator:
            pose = pose.model_copy(update={"designator": part.designator})
        poses[part.id] = pose
        for pad in part.pads:
            if not pad.net:
                continue
            layer = pad.layer_id
            if layer in (1, 2) and pose.layer != part.layer:
                layer = 3 - layer
            reachable = layers if layer == 12 else (layer,)
            pads[pad.net].append(_Terminal(part.designator, pad.pad_number, pad_world_xy(pad, pose), reachable))
    return poses, pads


def _proper_cross(a: XY, b: XY, c: XY, d: XY) -> bool:
    def orientation(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return orientation(a, b, c) * orientation(a, b, d) < 0 and orientation(c, d, a) * orientation(c, d, b) < 0


def _pair_feedback(pairs, pads, via_counts):
    violations = []
    for pair in pairs:
        positive = pads.get(pair.positive_net, [])
        negative = pads.get(pair.negative_net, [])
        excess = [net for net in (pair.positive_net, pair.negative_net) if via_counts[net] > pair.max_vias]
        if excess:
            violations.append(DiffPairViolation(
                pair_name=pair.name, issue="via_limit_exceeded",
                components=pair.flow_chain or sorted({pad.ref for pad in positive + negative}),
                suggested_action="reduce_vias",
            ))
        p_points = {pad.ref: pad.point for pad in positive}
        n_points = {pad.ref: pad.point for pad in negative}
        for a, b in pairwise(pair.flow_chain):
            if ({a, b} <= p_points.keys() and {a, b} <= n_points.keys()
                    and _proper_cross(p_points[a], p_points[b], n_points[a], n_points[b])):
                violations.append(DiffPairViolation(
                    pair_name=pair.name, issue="polarity_crossed_near_pads", components=[a, b],
                    suggested_action="rotate_180",
                ))
    return violations


def _hotspots(failures: Counter[Cell], poses, locked):
    remaining = set(failures)
    clusters = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        pending = deque([seed])
        cluster = [seed]
        while pending:
            layer, x, y = pending.popleft()
            for cell in ((layer, x - 1, y), (layer, x + 1, y), (layer, x, y - 1), (layer, x, y + 1)):
                if cell in remaining:
                    remaining.remove(cell)
                    pending.append(cell)
                    cluster.append(cell)
        clusters.append((sum(failures[cell] for cell in cluster), seed, cluster))

    hotspots = []
    for overflow, (layer, _, _), cluster in sorted(clusters, key=lambda item: (-item[0], item[1]))[:5]:
        xs, ys = [cell[1] for cell in cluster], [cell[2] for cell in cluster]
        bbox = BBox2D(min_x_mm=min(xs), min_y_mm=min(ys), max_x_mm=max(xs) + 1, max_y_mm=max(ys) + 1)
        center_x, center_y = (bbox.min_x_mm + bbox.max_x_mm) / 2, (bbox.min_y_mm + bbox.max_y_mm) / 2
        push = {}
        for pose in poses.values():
            point = (pose.x_mm, pose.y_mm)
            if pose.comp_id not in locked and _within(point, bbox, 2.0):
                dx, dy = point[0] - center_x, point[1] - center_y
                distance = hypot(dx, dy)
                push[pose.designator] = (1.5 * dx / distance, 1.5 * dy / distance) if distance else (1.5, 0.0)
        hotspots.append(CongestionHotspot(
            bbox=bbox, layer={1: "TOP", 2: "BOTTOM"}.get(layer, f"INNER_{layer}"), overflow=overflow,
            blocking_components=list(push), push_vectors_mm=push,
        ))
    return hotspots


class MinimalRoutingEngine(RoutingEngine):
    name = "minimal-router"

    def route(self, request: RoutingRequest) -> RoutingOutput:
        board, contract = request.board, request.contract
        layers = _copper_layers(board)
        outer = tuple(layer for layer in layers if layer in {1, 2}) or layers[:1]
        inner = tuple(layer for layer in layers if layer not in outer) if board.copper_layer_count >= 4 else ()
        grid = _Grid(board, layers)
        poses, pads = _terminals(request, layers)
        nets = {net: terminals for net, terminals in pads.items() if len(terminals) >= 2}

        pairs = {pair.name: DiffPairConstraint(
            name=pair.name, positive_net=pair.positive_net, negative_net=pair.negative_net,
        ) for pair in board.diff_pairs}
        pairs.update((pair.name, pair) for pair in contract.diff_pairs)
        diff_widths = {net: pair.width_mm for pair in pairs.values()
                       for net in (pair.positive_net, pair.negative_net)}
        net_classes = {net: rule for rule in contract.net_classes for net in rule.nets}
        decoupling = defaultdict(list)
        for rule in contract.decoupling:
            if rule.power_net:
                decoupling[rule.power_net].append(rule)

        tracks = [track for track in board.tracks if track.locked]
        vias = [via for via in board.vias if via.locked]
        reserved = {primitive.id for primitive in (*board.tracks, *board.vias)}
        serials = Counter()

        def next_id(kind):
            while True:
                ref = f"cpco_{kind}_{request.iteration}_{serials[kind]}"
                serials[kind] += 1
                if ref not in reserved:
                    return ref

        power_nets = {net for net in nets if is_ground_net(net) or is_power_net(net)}
        edges = []
        for net, terminals in sorted(nets.items()):
            stage = 1 if net in diff_widths else 2 if net in power_nets else 3
            edges.extend(
                (0 if short_link else stage, net, a, b)
                for a, b, short_link in _routing_edges(terminals, decoupling[net])
            )
        routed_segments: dict[str, set[Segment]] = defaultdict(set)
        routed_vias: dict[str, set[XY]] = defaultdict(set)
        for via in vias:
            routed_vias[via.net].add((via.x_mm, via.y_mm))
        unrouted = set()
        for stage, net, a, b in sorted(edges, key=lambda edge: edge[:2]):
            rules = net_classes.get(net)
            width = diff_widths.get(net, rules.width_mm if rules else (0.4 if net in power_nets else 0.2))
            diameter = rules.via_diameter_mm if rules else 0.6
            drill = rules.via_drill_mm if rules else 0.3
            plane = (inner[0] if is_ground_net(net) else inner[-1]) if stage and net in power_nets and inner else None
            choices = []
            for candidate in _candidates(a, b, outer, plane, grid, width, diameter):
                segments = tuple(dict.fromkeys(
                    segment for segment in candidate.segments if segment not in routed_segments[net]
                ))
                points = tuple(dict.fromkeys(point for point in candidate.vias if point not in routed_vias[net]))
                choice = _Candidate(segments, points)
                choices.append((grid.evaluate(choice, width, diameter), choice))
            (_, cells, errors), choice = min(choices, key=lambda option: option[0][0])
            if errors:
                unrouted.add(net)
                grid.failures.update(errors)
                continue
            grid.occupied.update(cells)
            for layer, start, end in choice.segments:
                routed_segments[net].update(((layer, start, end), (layer, end, start)))
                tracks.append(TrackSegment(
                    id=next_id("t"), net=net, layer_id=layer, width_mm=width,
                    start_x_mm=start[0], start_y_mm=start[1], end_x_mm=end[0], end_y_mm=end[1],
                ))
            for x, y in choice.vias:
                routed_vias[net].add((x, y))
                vias.append(ViaInstance(
                    id=next_id("v"), net=net, x_mm=x, y_mm=y, drill_mm=drill, diameter_mm=diameter,
                ))

        ratio = 1 - len(unrouted) / len(nets) if nets else 1.0
        fixed = {rule.comp_ref for rule in contract.spatial_locks if rule.lock_type == "fixed"}
        locked = {part.id for part in board.components if part.locked or part.designator in fixed or part.id in fixed}
        hotspots = _hotspots(grid.failures, poses, locked)
        violations = _pair_feedback(pairs.values(), pads, Counter(via.net for via in vias))
        detours = []
        for rule in contract.decoupling:
            distance = decoupling_distance_mm(rule, board.components, poses)
            if distance is not None and distance > rule.max_dist_mm:
                detours.append(DecouplingDetour(
                    cap_ref=rule.cap_ref, target=rule.target_ic, routed_len_mm=distance, limit_mm=rule.max_dist_mm,
                ))

        from coopt_v2.eval.copper import track_length_mm

        return RoutingOutput(
            result=RoutingResult(
                engine_name=self.name, tracks=tracks, vias=vias,
                metrics={
                    "routed_ratio": ratio, "unrouted_net_count": len(unrouted), "via_count": len(vias),
                    "total_track_length_mm": sum(track_length_mm(track) for track in tracks),
                },
            ),
            feedback=RoutingFeedback(
                iteration=request.iteration, routed_ratio=ratio, unrouted_nets=sorted(unrouted),
                congestion_hotspots=hotspots, diff_pair_violations=violations, decoupling_detours=detours,
                converged=ratio >= 0.99 and not (hotspots or violations or detours),
            ),
        )
