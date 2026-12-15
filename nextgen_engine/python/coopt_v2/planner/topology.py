"""Port projection, rigid rotations, and copper-layer interference coloring."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import groupby, pairwise
from math import cos, dist, radians, sin

from shapely import STRtree
from shapely.geometry import LineString

from ..protocol.rules import layer_allows_tracks, layer_cost_multiplier, preferred_nets
from ..eval.copper import _with_copper_layers
from ..protocol import BoardIRv2, ComponentPoseV2, Contractv2, ModuleGroupV2, PadV2, PlacementPlanV2
from ..protocol.board import XY


@dataclass(frozen=True)
class Port:
    comp_id: str
    pad: PadV2
    xy: XY
    layers: tuple[int, ...]

    @property
    def key(self):
        return self.comp_id, self.pad.pad_number, self.pad.pad_id, self.pad.net


@dataclass(frozen=True)
class PortInversions:
    inversions: int
    polarity_crossings: int
    by_connection: dict[tuple[str, str], int]
    crossing_pairs: tuple[tuple[str, str, str], ...]


def count_inversions(projections) -> int:
    """Count strict inverted orders in O(p log p), with tied projections unordered."""
    ordered = sorted(projections)
    ranks = sorted({target for _, target in ordered})
    tree = [0] * (len(ranks) + 1)
    total, inversions = 0, 0
    for _, group in groupby(ordered, key=lambda item: item[0]):
        batch = [bisect_left(ranks, target) + 1 for _, target in group]
        for rank in batch:
            at_or_below = 0
            while rank:
                at_or_below += tree[rank]
                rank -= rank & -rank
            inversions += total - at_or_below
        for rank in batch:
            while rank < len(tree):
                tree[rank] += 1
                rank += rank & -rank
        total += len(batch)
    return inversions


def _pose_map(board, placement):
    poses = {c.id: ComponentPoseV2.from_component(c) for c in board.components}
    if placement is not None:
        poses.update((p.comp_id, p) for p in placement.poses)
    return poses


def _port_map(board, poses, target_nets, target_endpoints):
    selected = None if target_nets is None else set(target_nets)
    overrides = defaultdict(set)
    if isinstance(target_endpoints, Mapping):
        sources = target_endpoints.items()
    else:
        sources = ((ref.net, [ref]) for ref in target_endpoints or ())
    for net, refs in sources:
        overrides[net].update((ref.comp_id, ref.pad_number, ref.pad_id) for ref in refs)
    by_net = defaultdict(list)
    for comp in board.components:
        pose = poses[comp.id]
        theta = radians(pose.angle_deg)
        cos_theta, sin_theta = cos(theta), sin(theta)
        for pad in comp.pads:
            if not pad.net or (selected is not None and pad.net not in selected):
                continue
            if pad.net in overrides and (comp.id, pad.pad_number, pad.pad_id) not in overrides[pad.net] and (
                comp.id, pad.pad_number, ""
            ) not in overrides[pad.net]:
                continue
            if not (pad.width_mm and pad.height_mm or pad.custom_outline_mm):
                continue
            layers = _with_copper_layers(pad, comp, pose, board.active_copper_layers)
            if not layers:
                continue
            x = pad.rel_x_mm + pad.copper_offset_x_mm
            y = pad.rel_y_mm + pad.copper_offset_y_mm
            if pose.layer == "BOTTOM":
                x = -x
            xy = pose.x_mm + x * cos_theta - y * sin_theta, pose.y_mm + x * sin_theta + y * cos_theta
            by_net[pad.net].append(Port(comp.id, pad, xy, layers))
    return by_net


def _stage_chords(contract, ports):
    by_key = {port.key: port for group in ports.values() for port in group}

    def resolve(ref):
        if ref.pad_id:
            return by_key.get((ref.comp_id, ref.pad_number, ref.pad_id, ref.net))
        matches = [port for port in ports.get(ref.net, ())
                   if port.comp_id == ref.comp_id and port.pad.pad_number == ref.pad_number]
        return matches[0] if len(matches) == 1 else None

    for pair in contract.diff_pairs:
        for source, target in pairwise(pair.stages):
            chords = []
            for polarity, net in (("pos", pair.positive_net), ("neg", pair.negative_net)):
                starts = [resolve(ref) for ref in source.endpoint_refs
                          if ref.role == f"diff_{polarity}_out" and ref.net == net]
                ends = [resolve(ref) for ref in target.endpoint_refs
                        if ref.role == f"diff_{polarity}_in" and ref.net == net]
                if len(starts) == len(ends) == 1 and starts[0] is not None and ends[0] is not None:
                    chords.append((net, starts[0], ends[0]))
            if chords:
                yield pair, source, target, chords


def port_face_misalignments(board, placement, contract) -> int:
    """Count typed pair midpoints facing away from the opposite stage."""
    poses = _pose_map(board, placement)
    nets = {n for pair in contract.diff_pairs for n in (pair.positive_net, pair.negative_net)}
    ports = _port_map(board, poses, nets, None)
    count = 0
    for _, source, target, chords in _stage_chords(contract, ports):
        if len(chords) != 2:
            continue
        a, b = poses[source.comp_id], poses[target.comp_id]
        for index, start, end in ((1, a, b), (2, b, a)):
            mx = sum(chord[index].xy[0] - start.x_mm for chord in chords)
            my = sum(chord[index].xy[1] - start.y_mm for chord in chords)
            count += (end.x_mm - start.x_mm) * mx + (end.y_mm - start.y_mm) * my < -1e-10
    return count


def _tree_chords(ports):
    """Euclidean Prim tree used only to estimate which terminal chords interact."""
    if len(ports) < 2:
        return
    remaining = {i: (dist(ports[0].xy, port.xy), 0) for i, port in enumerate(ports) if i}
    while remaining:
        index = min(remaining, key=lambda i: (remaining[i], i))
        _, other = remaining.pop(index)
        yield ports[other], ports[index]
        for i, (old, _) in remaining.items():
            length = dist(ports[index].xy, ports[i].xy)
            if length < old:
                remaining[i] = length, index


def _project(chords, source, target):
    dx, dy = target.x_mm - source.x_mm, target.y_mm - source.y_mm
    length = (dx * dx + dy * dy) ** .5
    if not length:
        return []

    def projection(port):
        # Treat round-off from rotations as equality, independent of absolute PCB origin.
        return round((dx * (port.xy[1] - source.y_mm) - dy * (port.xy[0] - source.x_mm)) / length, 10)

    return [(projection(a), projection(b)) for a, b in chords]


def evaluate_port_inversions(board: BoardIRv2, placement: PlacementPlanV2, contract: Contractv2,
                             target_nets=None, *, target_endpoints=None) -> PortInversions:
    """Measure braid crossings between component faces, including typed pair polarity."""
    poses = _pose_map(board, placement)
    ports = _port_map(board, poses, target_nets, target_endpoints)
    candidates = defaultdict(dict)
    explicit_nets = set()
    crossing_pairs = []
    refs = {c.designator: c.id for c in board.components} | {c.id: c.id for c in board.components}
    anchors = {}
    for group in contract.module_groups:
        anchor = refs.get(_group_anchor(group))
        if group.mode == "rigid" and anchor is not None:
            anchors.update((refs[ref], anchor) for ref in group.members if ref in refs)
    for pair, source, target, chords in _stage_chords(contract, ports):
        projections = _project([(a, b) for _, a, b in chords], poses[source.comp_id], poses[target.comp_id])
        if count_inversions(projections):
            crossing_pairs.append((pair.name, source.comp_id, target.comp_id))
        for net, a, b in chords:
            explicit_nets.add(net)
            if a.comp_id > b.comp_id:
                a, b = b, a
            candidates[a.comp_id, b.comp_id][net] = a, b
    for net, endpoints in ports.items():
        if net in explicit_nets:
            continue
        for a, b in _tree_chords(endpoints):
            if a.comp_id == b.comp_id:
                continue
            left, right = anchors.get(a.comp_id, a.comp_id), anchors.get(b.comp_id, b.comp_id)
            if left == right:
                left, right = a.comp_id, b.comp_id
            if left > right:
                a, b = b, a
                left, right = right, left
            candidates[left, right].setdefault(net, (a, b))
    count_by_connection = {(a, b): count_inversions(_project(chords.values(), poses[a], poses[b]))
                           for (a, b), chords in candidates.items() if len(chords) > 1}
    return PortInversions(sum(count_by_connection.values()), len(crossing_pairs), count_by_connection,
                          tuple(crossing_pairs))


def _group_anchor(group):
    return group.anchor_ref or next((ref for ref, (x, y, angle) in sorted(group.template_offsets_mm.items())
                                     if x == y == 0 and angle % 360 == 0), group.members[0] if group.members else "")


def rotate_rigid_group(board: BoardIRv2, placement: PlacementPlanV2, group: ModuleGroupV2,
                       angle_deg: float) -> PlacementPlanV2:
    """Apply a world-space rotation about the group anchor, retaining every relative pose."""
    if group.mode != "rigid" or not group.allow_rotation:
        raise ValueError(f"Group {group.pack_id!r} is not rigid and rotatable")
    poses = _pose_map(board, placement)
    refs = {c.designator: c.id for c in board.components} | {c.id: c.id for c in board.components}
    anchor = poses[refs[_group_anchor(group)]]
    members = {refs[ref] for ref in group.members} | {anchor.comp_id}
    theta = radians(angle_deg)
    c, s = cos(theta), sin(theta)
    for comp_id in members:
        pose = poses[comp_id]
        dx, dy = pose.x_mm - anchor.x_mm, pose.y_mm - anchor.y_mm
        poses[comp_id] = pose.model_copy(update={
            "x_mm": anchor.x_mm + c * dx - s * dy,
            "y_mm": anchor.y_mm + s * dx + c * dy,
            "angle_deg": (pose.angle_deg + angle_deg) % 360,
        })
    return placement.model_copy(update={"poses": list(poses.values())})


def rank_port_orientations(board, placement, contract, component_or_group, target_nets=None, *, target_endpoints=None):
    """Return cardinal trials sorted by pair polarity, total inversions, then rotation."""
    candidates = []
    for angle in (0, 90, 180, 270):
        if isinstance(component_or_group, ModuleGroupV2):
            candidate = rotate_rigid_group(board, placement, component_or_group, angle)
        else:
            poses = _pose_map(board, placement)
            pose = poses[component_or_group]
            poses[pose.comp_id] = pose.model_copy(update={"angle_deg": (pose.angle_deg + angle) % 360})
            candidate = placement.model_copy(update={"poses": list(poses.values())})
        score = evaluate_port_inversions(board, candidate, contract, target_nets, target_endpoints=target_endpoints)
        candidates.append((angle, candidate, score))
    return sorted(candidates, key=lambda item: (item[2].polarity_crossings, item[2].inversions, item[0]))


def assign_layer_hints(board: BoardIRv2, placement: PlacementPlanV2, contract: Contractv2,
                       target_nets=None, *, target_endpoints=None) -> dict[str, int]:
    """Color chord interference with Welsh–Powell ordering and physical copper layers."""
    ports = _port_map(board, _pose_map(board, placement), target_nets, target_endpoints)
    bundles = {net: (net,) for net in ports}
    for pair in contract.diff_pairs:
        nets = tuple(sorted((pair.positive_net, pair.negative_net)))
        if all(net in ports for net in nets):
            bundles.update(dict.fromkeys(nets, nets))
    chords = [chord for _, _, _, batch in _stage_chords(contract, ports) for chord in batch]
    chords.extend((net, a, b) for net, endpoints in ports.items() for a, b in _tree_chords(endpoints))
    segment_refs = [(bundles[net], LineString([a.xy, b.xy])) for net, a, b in chords if a.xy != b.xy]
    neighbors = {bundle: set() for bundle in bundles.values()}
    if segment_refs:
        lines = [line for _, line in segment_refs]
        left, right = STRtree(lines).query(lines, predicate="crosses")
        for i, j in zip(left, right):
            a, b = segment_refs[i][0], segment_refs[j][0]
            if i < j and a != b:
                neighbors[a].add(b)
                neighbors[b].add(a)
    colors = {}
    for bundle in sorted(neighbors, key=lambda value: (-len(neighbors[value]), value)):
        choices = [layer for layer in board.active_copper_layers
                   if all(layer_allows_tracks(board, contract, layer, net) for net in bundle)]
        if not choices:
            continue
        colors[bundle] = min(choices, key=lambda layer: (
            sum(colors.get(neighbor) == layer for neighbor in neighbors[bundle]),
            sum(layer_cost_multiplier(board, contract, layer, net) for net in bundle),
            -sum(net in preferred_nets(board, contract, layer, net) for net in bundle),
            -sum(layer in port.layers for net in bundle for port in ports[net]),
            board.active_copper_layers.index(layer),
        ))
    return {net: colors[bundle] for net, bundle in bundles.items() if bundle in colors}
