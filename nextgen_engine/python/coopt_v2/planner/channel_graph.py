"""Layered corridors, exact pad access, and capacity-priced routing estimates."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from heapq import heappop, heappush
from hashlib import sha256
from itertools import combinations
from math import ceil, dist, floor, hypot, sqrt

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from ..protocol.rules import layer_allows_tracks, layer_cost_multiplier, resolve_effective_rules
from .._geometry import courtyard_world, footprint_to_world, pose_digest
from ..eval.auditor import _outline
from ..eval.copper import _track_points, copper_primitives
from ..protocol import (
    BBox2D, BoardIRv2, ChannelEdgeLoad, ConflictWitness, Contractv2, PlacementPlanV2, RoutingResultV2,
    TypedEndpointRef,
)
from .topology import _port_map, _pose_map, assign_layer_hints, evaluate_port_inversions

LayerNode = tuple[float, float, int]
_EPS = 1e-7
_DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


@dataclass(frozen=True)
class ChannelEdge:
    edge_id: str
    a: LayerNode
    b: LayerNode
    capacity_mm: float
    portal_net: str = ""
    access_width_mm: float = 0.0
    path: tuple[tuple[float, float], ...] = ()
    pad_transfer: bool = False
    length_mm: float = field(init=False)

    def __post_init__(self):
        path = self.path or (self.a[:2], self.b[:2])
        object.__setattr__(self, "length_mm", sum(dist(a, b) for a, b in zip(path, path[1:])))

    @property
    def layer_ids(self):
        return tuple(dict.fromkeys((self.a[2], self.b[2])))

    @property
    def layer_id(self) -> int | None:
        """A transition occupies a via resource, not one planar track layer."""
        return self.a[2] if self.a[2] == self.b[2] else None

    @property
    def geometry(self):
        path = self.path or (self.a[:2], self.b[:2])
        return LineString(path) if self.length_mm else Point(self.a[:2])


@dataclass(frozen=True)
class ChannelDemand:
    nets: tuple[str, ...]
    width_mm: float
    clearance_mm: float
    demand_mm: float
    terminals: tuple[LayerNode, ...]
    allowed_layers: tuple[int, ...]
    preferred_layer: int | None = None
    max_vias: int | None = None
    object_refs: tuple[str, ...] = ()
    layer_costs: Mapping[int, float] = field(default_factory=dict, hash=False)


@dataclass(frozen=True)
class PadPortal:
    block_id: str
    comp_id: str
    pad_id: str
    pad_number: str
    net: str
    terminal: LayerNode
    escape_xy_mm: tuple[float, float]
    corridor_node: LayerNode


@dataclass
class ChannelGraph:
    edges: dict[str, ChannelEdge] = field(default_factory=dict)
    demands: list[ChannelDemand] = field(default_factory=list)
    portals: list[PadPortal] = field(default_factory=list)
    blocks: dict[str, tuple[str, ...]] = field(default_factory=dict)
    proofs: list[ConflictWitness] = field(default_factory=list)
    polarity_crossings: tuple[tuple[str, str, str], ...] = ()
    inversions: int = 0
    poses: dict = field(default_factory=dict)
    courtyards: dict = field(default_factory=dict)
    unavailable_ports: list[tuple[str, str, LayerNode]] = field(default_factory=list)


@dataclass
class CongestionPricing:
    loads: list[ChannelEdgeLoad]
    witnesses: list[ConflictWitness]
    prices: dict[str, float]
    trees: dict[tuple[str, ...], set[str]]
    diagnostic: str
    priced_regions: dict[int, list[tuple[BBox2D, float]]]
    recommended_actions: tuple[str, ...] = ()


def _blocks_routing(region, *kinds):
    return region.kind == "keepout" and (
        not region.prohibit_types or any(flag.upper() in kinds for flag in region.prohibit_types)
    )


def _restrictions(board, outline, cutouts, kind, *, windowed=False):
    allowed = {}
    for layer in board.active_copper_layers:
        keepouts = [r.polygon for r in board.geometry_regions if _blocks_routing(r, kind) and r.applies_to([layer])]
        keepins = [r.polygon for r in board.geometry_regions if r.kind == "route_keepin" and r.applies_to([layer])]
        if windowed:
            keepouts = [p for p in keepouts if outline.intersects(p)]
        surface = outline.intersection(unary_union(keepins)) if keepins else outline
        allowed[layer] = surface.difference(unary_union([cutouts, *keepouts]))
    return allowed


def _reference_corridor_multiplier(board, contract, layer: int, net: str) -> float:
    mult = layer_cost_multiplier(board, contract, layer, net)
    for policy in (*board.layer_operation_policies, *contract.layer_policies):
        if policy.layer_id != layer or policy.region_bbox is not None:
            continue
        if policy.reserve_reference_corridor == "allow":
            continue
        if policy.net_filter and net not in policy.net_filter:
            penalty = 4.0 if policy.reserve_reference_corridor == "forbid" else 2.0
            mult = max(mult, penalty, policy.overflow_cost_multiplier)
    return mult


def _rules(board, contract, net):
    rules = [rule for rule in contract.net_classes if net in rule.nets]
    pair = next((p for p in contract.diff_pairs if net in (p.positive_net, p.negative_net)), None)
    width = board.default_track_width_mm
    if rules:
        profile = rules[-1].width_profile
        width = profile.nominal_width_mm if profile else rules[-1].width_mm
    if pair is not None:
        width = pair.width_mm
    clearance = max((rule.clearance_mm for rule in rules), default=board.default_clearance_mm)
    return width, clearance


def _edge_id(a, b):
    a, b = sorted((a, b))
    return ":".join(f"{x:.9f},{y:.9f},L{layer}" for x, y, layer in (a, b))


def _physical_corridors(graph, board, outline, track_allowed, via_allowed, obstacles, copper, pitch,
                        *, lattice_bounds=None):
    # Preserve the full-board sampling origin, pitch and edge IDs for local price reuse.
    x0, y0, x1, y1 = lattice_bounds or outline.bounds
    nx, ny = max(1, ceil((x1 - x0) / pitch)), max(1, ceil((y1 - y0) / pitch))
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    xs, ys = range(nx), range(ny)
    if lattice_bounds is not None:
        left, bottom, right, top = outline.bounds
        xs = range(max(0, floor((left - x0) / dx)), min(nx, ceil((right - x0) / dx)))
        ys = range(max(0, floor((bottom - y0) / dy)), min(ny, ceil((top - y0) / dy)))
    lattice = {(i, j): (round(x0 + (i + .5) * dx, 9), round(y0 + (j + .5) * dy, 9))
               for i in xs for j in ys}
    neighbors = [(a, (a[0] + di, a[1] + dj), di, dj) for a in lattice for di, dj in ((1, 0), (0, 1))
                 if (a[0] + di, a[1] + dj) in lattice]
    segments = shapely.linestrings([[lattice[a], lattice[b]] for a, b, _, _ in neighbors]) if neighbors else []
    cross_sections = []
    for a, b, di, dj in neighbors:
        p, q = lattice[a], lattice[b]
        for fraction in (.25, .5, .75):
            x, y = ((1 - fraction) * p[0] + fraction * q[0], (1 - fraction) * p[1] + fraction * q[1])
            cross_sections.append(((x - dj * dx / 2, y - di * dy / 2), (x + dj * dx / 2, y + di * dy / 2)))
    sections = shapely.linestrings(cross_sections) if cross_sections else []
    center_points = shapely.line_interpolate_point(sections, .5, normalized=True) if len(sections) else []
    nodes = {}
    for layer in board.active_copper_layers:
        free = track_allowed[layer].difference(obstacles.get(layer, Polygon()))
        shapely.prepare(free)
        visible = np.flatnonzero(shapely.covers(free, segments)) if len(segments) else []
        nodes[layer] = {}
        if len(visible):
            indices = (3 * visible[:, None] + np.arange(3)).ravel()
            parts = shapely.intersection(free, sections[indices])
            lengths = shapely.length(parts)
            # Separated slots do not support one contiguous band through this centerline.
            for i, part in enumerate(parts):
                if part.geom_type == "MultiLineString" or part.geom_type == "GeometryCollection":
                    lengths[i] = max((p.length for p in part.geoms if p.distance(center_points[indices[i]]) < _EPS),
                                     default=0)
            for index, capacity in zip(visible, lengths.reshape((-1, 3)).min(axis=1)):
                if capacity < _EPS:
                    continue
                a, b, _, _ = neighbors[index]
                na = (*lattice[a], layer)
                nb = (*lattice[b], layer)
                edge_id = _edge_id(na, nb)
                graph.edges[edge_id] = ChannelEdge(edge_id, na, nb, float(capacity))
                nodes[layer][a], nodes[layer][b] = na, nb
        if len(lattice) == 1:
            cell, xy = next(iter(lattice.items()))
            if free.covers(Point(xy)):
                nodes[layer][cell] = (*xy, layer)

    if len(board.active_copper_layers) > 1:
        points = shapely.points(list(lattice.values()))
        # A modeled exit is a through-via, so every copper layer must permit its barrel.
        all_via_space = shapely.intersection_all(list(via_allowed.values()))
        via_clearance = shapely.distance(points, all_via_space.boundary)
        via_ok = shapely.covers(all_via_space, points)
        conductive_obstacles = STRtree([item.geometry for item in copper if item.kind != "COPPER"])
        if len(conductive_obstacles):
            (source, _), distances = conductive_obstacles.query_nearest(points, return_distance=True, all_matches=False)
            via_clearance[source] = np.minimum(via_clearance[source], distances)
        for cell, clearance, allowed in zip(lattice, via_clearance, via_ok):
            aperture = min(pitch, 2 * float(clearance))
            if not allowed or not np.isfinite(aperture) or aperture < board.default_via_diameter_mm:
                continue
            for a, b in combinations((nodes[layer][cell] for layer in nodes if cell in nodes[layer]), 2):
                edge_id = _edge_id(a, b)
                graph.edges[edge_id] = ChannelEdge(edge_id, a, b, aperture)
    return nodes, (x0, y0, dx, dy)


def _pad_access(board, poses, track_allowed, graph, copper):
    components = {c.id: c for c in board.components}
    layer_courtyards = {}
    for layer in board.active_copper_layers:
        side = {1: "TOP", 2: "BOTTOM"}.get(layer)
        ids = [ref for ref in graph.courtyards if poses[ref].layer == side]
        layer_courtyards[layer] = ids, STRtree([graph.courtyards[ref] for ref in ids])
    layer_copper = {}
    for layer in board.active_copper_layers:
        items = [item for item in copper if layer in item.layers]
        layer_copper[layer] = items, STRtree([item.geometry for item in items])
        shapely.prepare(track_allowed[layer])
    return components, layer_courtyards, layer_copper


def _escape_leads(port, courtyard, pose, width):
    x, y = port.xy
    x0, y0, x1, y1 = courtyard.bounds
    pad_vector = x - pose.x_mm, y - pose.y_mm
    length = hypot(max(abs(x - x0), abs(x - x1)), max(abs(y - y0), abs(y - y1))) + width + .4
    directions = sorted(_DIRECTIONS, key=lambda d: (-(d[0] * pad_vector[0] + d[1] * pad_vector[1]) / hypot(*d), d))
    for dx, dy in directions:
        scale = length / hypot(dx, dy)
        ray = LineString([port.xy, (x + scale * dx, y + scale * dy)])
        own = ray.intersection(courtyard)
        if own.is_empty:
            yield port.xy
            return
        distances = [ray.project(Point(coord)) for coord in shapely.get_coordinates(own)]
        if distances:
            exit_point = ray.interpolate(max(distances) + width / 2 + .02)
            yield exit_point.x, exit_point.y


def _portal_edges(graph, board, contract, poses, ports, nodes, lattice, track_allowed, blocks, widths, clearances, copper):
    components, neighbors, copper_index = _pad_access(board, poses, track_allowed, graph, copper)
    x0, y0, dx, dy = lattice
    radius = max(board.default_clearance_mm, *clearances.values()) if clearances else board.default_clearance_mm
    component_blocks = {ref: pack_id for pack_id, refs in blocks.items() for ref in refs}
    terminals = {}
    for net, endpoints in sorted(ports.items()):
        for port in endpoints:
            comp = components[port.comp_id]
            width, clearance = widths[net], clearances[net]
            through = port.pad.plated and len(port.layers) > 1
            connected = []
            leads = list(_escape_leads(port, graph.courtyards[port.comp_id], poses[port.comp_id], width))
            for layer in port.layers:
                if not layer_allows_tracks(board, contract, layer, net):
                    continue
                a = (*port.xy, layer)
                comp_ids, courtyard_tree = neighbors[layer]
                items, copper_tree = copper_index[layer]
                choices = []
                for escape in leads:
                    p = round((escape[0] - x0) / dx - .5)
                    q = round((escape[1] - y0) / dy - .5)
                    for i in range(p - 1, p + 2):
                        for j in range(q - 1, q + 2):
                            b = nodes[layer].get((i, j))
                            if b is not None and a != b:
                                choices.append((dist(port.xy, escape) + dist(escape, b[:2]), b, escape))
                used = set()
                for _, b, escape in sorted(choices):
                    if b in used:
                        continue
                    path = (port.xy, escape, b[:2])
                    if escape != port.xy and escape != b[:2]:
                        sx, sy = escape[0] - port.xy[0], escape[1] - port.xy[1]
                        if sx * (b[0] - escape[0]) + sy * (b[1] - escape[1]) < -_EPS:
                            continue
                    line = LineString(path)
                    swept = line.buffer(width / 2, quad_segs=32)
                    if not track_allowed[layer].covers(swept) or any(
                        comp_ids[i] != port.comp_id for i in courtyard_tree.query(swept, predicate="intersects")
                    ):
                        continue
                    if any(items[i].net != net and (
                        swept.intersects(items[i].geometry) or swept.distance(items[i].geometry) + _EPS < max(
                            clearance, clearances.get(items[i].net, board.default_clearance_mm)
                        )
                    ) for i in copper_tree.query(swept, predicate="dwithin", distance=radius)):
                        continue
                    edge_id = f"pad:{port.comp_id}:{port.pad.pad_number}:{port.pad.pad_id}:{net}:{_edge_id(a, b)}"
                    band = width + clearance
                    # The checked escape carries one conductor. Coupled width applies in the shared corridor.
                    graph.edges[edge_id] = ChannelEdge(edge_id, a, b, band, net, band, path)
                    graph.portals.append(PadPortal(component_blocks[comp.id], comp.id, port.pad.pad_id,
                                                   port.pad.pad_number, net, a, escape, b))
                    used.add(b)
                    if len(used) == 2:
                        break
                if used or a in nodes[layer].values():
                    connected.append(a)
            if through:
                for a, b in combinations(connected, 2):
                    edge_id = f"plated:{port.comp_id}:{port.pad.pad_number}:{port.pad.pad_id}:{_edge_id(a, b)}"
                    band = width + clearance
                    graph.edges[edge_id] = ChannelEdge(edge_id, a, b, band, net, band, pad_transfer=True)
            if not connected:
                connected = [(*port.xy, port.layers[0])]
                graph.unavailable_ports.append((port.comp_id, net, connected[0]))
            terminals[port.key] = connected[0]
    return terminals


def _proof_fixed(board, poses, contract):
    fixed = {c.id for c in board.components if c.locked}
    refs = {c.designator: c.id for c in board.components} | {c.id: c.id for c in board.components}
    fixed.update(refs.get(lock.comp_ref, lock.comp_ref) for lock in contract.spatial_locks if lock.lock_type == "fixed")
    originals = _pose_map(board, None)
    return {ref for ref in fixed if ref in originals and pose_digest([poses[ref]]) == pose_digest([originals[ref]])}


def _proof_regions(board, fixed):
    return [
        r for r in board.geometry_regions
        if r.kind in {"board_outline", "cutout", "route_keepin"}
        or (_blocks_routing(r, "TRACK", "VIA") and (
            r.bound_comp_id in fixed or (not r.bound_comp_id and r.mutation_policy != "component_bound")))
    ]


def _region_digest(regions):
    return sha256("\n".join(sorted(r.model_dump_json() for r in regions)).encode()).hexdigest()


def current_cuts(board, contract, placement, cuts):
    """Validate proof premises before either scoring or excluding placements."""
    if not cuts:
        return []
    poses = _pose_map(board, placement)
    fixed = _proof_fixed(board, poses, contract)
    digest = resolve_effective_rules(board, contract).effective_rule_digest
    regions = None
    valid = []
    for cut in cuts:
        proof = cut.witness
        if any(d and d != digest for d in (cut.rule_digest, proof.rule_digest)):
            continue
        if any(i not in fixed or (poses[i].x_mm, poses[i].y_mm, poses[i].angle_deg) != expected
               for deps in (cut.dependent_comp_poses, proof.dependent_comp_poses)
               for i, expected in deps.items()):
            continue
        if proof.region_digest:
            if regions is None:
                projected = board.with_placed_regions(placement or PlacementPlanV2.from_board(board), contract)
                regions = _region_digest(_proof_regions(projected, fixed))
            if regions != proof.region_digest or pose_digest(poses, proof.dependent_comp_poses) != proof.pose_digest:
                continue
        valid.append(cut)
    return valid


def _proofs(board, poses, contract, ports, widths, outline, cutouts):
    """Certify immutable geometric separators using trace-width lower bounds."""
    fixed = _proof_fixed(board, poses, contract)
    if len(fixed) < 2:
        return []
    relevant = _proof_regions(board, fixed)
    # The graph can use approximations, but a permanent cut must use exact boundaries.
    if any(not region.exact for region in relevant):
        return []
    all_ports = _port_map(board, poses, ports.keys(), None)
    keepouts = [r for r in relevant if r.kind in {"keepout", "cutout"}]
    if not keepouts:
        return []
    # Use the same immutable subset for both station selection and cross-sections.
    barriers = board.model_copy(update={"geometry_regions": relevant})
    track_space = _restrictions(barriers, outline, cutouts, "TRACK")
    via_space = _restrictions(barriers, outline, cutouts, "VIA")
    owners = {r.bound_comp_id for r in keepouts if r.bound_comp_id in fixed}
    rule_digest = resolve_effective_rules(board, contract).effective_rule_digest
    region_digest = _region_digest(relevant)
    comps = {c.id: c for c in board.components}
    all_traces = defaultdict(list)
    for item in board.tracks:
        all_traces[item.net].append(LineString(_track_points(item)).buffer(item.width_mm / 2, quad_segs=32))
    pair_by_net = {net: pair for pair in contract.diff_pairs for net in (pair.positive_net, pair.negative_net)}
    stable = {}
    for net, candidates in all_ports.items():
        if not all(p.comp_id in fixed for p in candidates) or len({p.comp_id for p in candidates}) < 2:
            continue
        # Unknown pad geometry can bridge a cut in a future footprint resolution.
        if sum(p.net == net for c in comps.values() for p in c.pads) != len(candidates):
            continue
        shapes = [footprint_to_world(p.pad.local_copper(), poses[p.comp_id]) for p in candidates]
        shapes += [Point(v.x_mm, v.y_mm).buffer(v.diameter_mm / 2) for v in board.vias if v.net == net]
        shapes += [r.polygon for r in board.geometry_regions if r.kind == "copper_zone" and r.net == net and r.is_filled]
        shapes += all_traces[net]
        stable[net] = candidates, shapes
    result = []
    bounds = outline.bounds
    for axis in (0, 1):
        stations = sorted({(r.bbox.bounds[axis] + r.bbox.bounds[axis + 2]) / 2 for r in keepouts})
        other = 1 - axis
        for at in stations:
            if not bounds[axis] < at < bounds[axis + 2]:
                continue
            points = [(at, v) if axis == 0 else (v, at) for v in (bounds[other], bounds[other + 2])]
            cut = LineString(points)
            vias_forbidden = all(via_space[layer].intersection(cut).is_empty for layer in board.active_copper_layers)
            charged = []
            for net, (terminals, shapes) in stable.items():
                pair = pair_by_net.get(net)
                if not vias_forbidden and (pair is None or pair.max_vias):
                    continue
                locations = [p.xy[axis] for p in terminals]
                if min(locations) < at < max(locations) and all(not shape.intersects(cut) for shape in shapes):
                    charged.append(net)
            capacity = sum(space.intersection(cut).length for space in track_space.values())
            demand = sum(widths[net] for net in charged)
            if demand <= capacity + _EPS:
                continue
            ids = sorted({p.comp_id for net in charged for p in stable[net][0]})
            dependencies = sorted(owners.union(ids))
            bbox = BBox2D.from_bounds(cut.bounds)
            result.append(ConflictWitness(
                witness_id=f"capacity-cut:{axis}:{at:g}", kind="channel_overflow", evidence_level="CAPACITY_CUT_PROOF",
                object_refs=sorted(set(ids + charged)), layer_ids=board.active_copper_layers, region_bbox=bbox,
                demand_mm=demand, capacity_mm=capacity, overflow_mm=demand - capacity,
                rule_digest=rule_digest, region_digest=region_digest,
                dependent_comp_poses={i: (poses[i].x_mm, poses[i].y_mm, poses[i].angle_deg) for i in dependencies},
                pose_digest=pose_digest(poses, dependencies), blocking_comp_ids=ids, assumptions=[
                    f"Fixed endpoint pads of {', '.join(sorted(charged))} lie on opposite sides of the full separator.",
                    "The exact outline, cutouts and copper restrictions persist across placement trials.",
                    "The sum of open cross-sections on every active copper layer is an upper bound on track capacity.",
                    ("Copper restrictions close every via exit at the separator." if vias_forbidden else
                     "Every charged net has max_vias=0 under its differential-pair rule."),
                    "No pre-existing same-net pad, track, via or filled copper bridges the separator.",
                    "New traces form continuous centerlines between existing copper islands and use their net-rule widths.",
                    "Demand counts required trace widths only, independent of spacing and crossing angle.",
                ], suggested_actions=["reroute_branch"],
            ))
    return result


def build_channel_graph(board: BoardIRv2, placement: PlacementPlanV2, contract: Contractv2,
                        target_nets=None, layer_hints=None, *, target_endpoints=(), window: BBox2D | None = None,
                        pitch_mm=2.0) -> ChannelGraph:
    """Measure layered corridor apertures and attach only clearance-checked pad portals."""
    board = board.with_placed_regions(placement, contract)
    if pitch_mm <= 0:
        raise ValueError("Channel pitch must be positive")
    target = None if target_nets is None else frozenset(target_nets)
    if isinstance(target_endpoints, Mapping):
        target_endpoints = {net: tuple(endpoints) for net, endpoints in target_endpoints.items()}
    elif target_endpoints is not None:
        target_endpoints = tuple(target_endpoints)
    poses = _pose_map(board, placement)
    courtyards = {c.id: courtyard_world(c, poses[c.id]) for c in board.components}
    refs = {c.designator: c.id for c in board.components} | {c.id: c.id for c in board.components}
    blocks = {group.pack_id: tuple(refs[ref] for ref in group.members if ref in refs)
              for group in contract.module_groups if group.mode == "rigid"}
    grouped = {ref for members in blocks.values() for ref in members}
    blocks.update({comp.id: (comp.id,) for comp in board.components if comp.id not in grouped})
    graph = ChannelGraph(blocks=blocks, poses=poses, courtyards=courtyards)
    ports = _port_map(board, poses, target, target_endpoints)
    if not ports and window is None:
        return graph
    outline, cutouts = _outline(board)
    has_outline = outline is not None
    if outline is None:
        outline = unary_union(list(courtyards.values())).envelope.buffer(pitch_mm)
    lattice_bounds = None
    if window is not None:
        x0, y0, x1, y1 = window.bounds
        pad = max(2., pitch_mm)
        lattice_bounds = outline.bounds
        outline = outline.intersection(box(x0 - pad, y0 - pad, x1 + pad, y1 + pad))
        cutouts = cutouts.intersection(outline)
        shapely.prepare(outline)
        courtyards = {ref: poly for ref, poly in courtyards.items() if outline.intersects(poly)}
        graph.courtyards = courtyards
        ports = {net: [p for p in group if p.comp_id in courtyards and outline.covers(Point(p.xy))]
                 for net, group in ports.items()}
        ports = {net: group for net, group in ports.items() if group}
        if not ports or outline.area <= 0:
            return graph
        # Restrict topology scoring as well, including remote pads on a shared net.
        target = set(ports)
        designators = {c.id: c.designator for c in board.components}
        target_endpoints = [TypedEndpointRef(comp_id=p.comp_id, designator=designators[p.comp_id], net=net,
                                             pad_number=p.pad.pad_number, pad_id=p.pad.pad_id)
                            for net, group in ports.items() for p in group]
    inversion = evaluate_port_inversions(board, placement, contract, target, target_endpoints=target_endpoints)
    graph.inversions, graph.polarity_crossings = inversion.inversions, inversion.crossing_pairs
    if layer_hints is None:
        layer_hints = assign_layer_hints(board, placement, contract, target, target_endpoints=target_endpoints)
    if outline.is_empty or outline.area <= 0:
        return graph
    track_allowed = _restrictions(board, outline, cutouts, "TRACK", windowed=window is not None)
    via_allowed = _restrictions(board, outline, cutouts, "VIA", windowed=window is not None)
    obstacles = {layer: unary_union([poly for ref, poly in courtyards.items() if poses[ref].layer == side])
                 for layer, side in ((1, "TOP"), (2, "BOTTOM"))}
    locked = RoutingResultV2(tracks=[t for t in board.tracks if t.locked], vias=[v for v in board.vias if v.locked])
    copper = [item for item in copper_primitives(board, poses, locked)
              if window is None or outline.intersects(item.geometry)]
    nodes, lattice = _physical_corridors(graph, board, outline, track_allowed, via_allowed, obstacles, copper, pitch_mm,
                                         lattice_bounds=lattice_bounds)
    rule_nets = set(ports) | {pad.net for c in board.components for pad in c.pads if pad.net}
    widths, clearances = {}, {}
    for net in rule_nets:
        widths[net], clearances[net] = _rules(board, contract, net)
    terminals = _portal_edges(graph, board, contract, poses, ports, nodes, lattice, track_allowed, blocks, widths, clearances,
                              copper)
    pair_by_net = {net: pair for pair in contract.diff_pairs for net in (pair.positive_net, pair.negative_net)
                   if pair.positive_net in ports and pair.negative_net in ports}
    seen = set()
    for net in sorted(ports):
        if net in seen:
            continue
        pair = pair_by_net.get(net)
        nets = tuple(sorted((pair.positive_net, pair.negative_net))) if pair else (net,)
        seen.update(nets)
        members = [port for member in nets for port in ports[member]]
        if len(members) < 2:
            continue
        allowed = tuple(layer for layer in board.active_copper_layers
                        if all(layer_allows_tracks(board, contract, layer, n) for n in nets))
        clearance = max(clearances[member] for member in nets)
        band = (2 * pair.width_mm + pair.gap_mm + 2 * clearance) if pair else widths[net] + clearance
        graph.demands.append(ChannelDemand(
            nets=nets, width_mm=widths[net], clearance_mm=clearance, demand_mm=band,
            terminals=tuple(dict.fromkeys(terminals[port.key] for port in members)), allowed_layers=allowed,
            layer_costs={l: max(_reference_corridor_multiplier(board, contract, l, n) for n in nets) for l in allowed},
            preferred_layer=layer_hints.get(net), max_vias=pair.max_vias if pair else None,
            object_refs=tuple(sorted({port.comp_id for port in members})),
        ))
    # A local window edge cannot prove a board-wide separator.
    if has_outline and window is None:
        # A cut may cross an authorized pad entry. Nominal demand remains
        # useful for pricing but cannot prove that the separator is too narrow.
        minima = widths.copy()
        for rule in contract.net_classes:
            if rule.width_profile and rule.width_profile.neck_down:
                for net in minima.keys() & set(rule.nets):
                    minima[net] = min(minima[net], rule.width_profile.neck_down.min_width_mm)
        graph.proofs = _proofs(board, poses, contract, ports, minima, outline, cutouts)
    return graph


def _tree(demand, adjacency, prices, via_penalty):
    """Grow a shortest-path Steiner approximation, with each installed edge owned once."""
    root = next((terminal for terminal in demand.terminals if adjacency.get(terminal)), demand.terminals[0])
    nodes = {root}
    pending = set(demand.terminals) - nodes
    edges = set()
    while pending:
        best = {(node, 0): 0.0 for node in nodes}
        queue = [(0.0, node, 0) for node in sorted(nodes)]
        parents = {}
        end = None
        while queue:
            cost, node, vias = heappop(queue)
            state = node, vias
            if cost > best[state] + _EPS:
                continue
            if node in pending:
                end = state
                break
            for neighbor, edge in adjacency.get(node, ()):
                if neighbor[2] not in demand.allowed_layers or edge.portal_net and edge.portal_net not in demand.nets:
                    continue
                is_via = node[2] != neighbor[2] and not edge.pad_transfer
                next_vias = vias + is_via if demand.max_vias is not None else 0
                if demand.max_vias is not None and next_vias > demand.max_vias:
                    continue
                access_demand = edge.access_width_mm or demand.demand_mm
                weight = edge.length_mm * demand.layer_costs.get(neighbor[2], 1)
                weight += via_penalty * is_via + prices.get(edge.edge_id, 0) * access_demand
                if demand.preferred_layer is not None and neighbor[2] != demand.preferred_layer:
                    weight += .15 * edge.length_mm
                new = neighbor, next_vias
                if cost + weight < best.get(new, float("inf")) - _EPS:
                    best[new] = cost + weight
                    parents[new] = state, edge.edge_id
                    heappush(queue, (cost + weight, neighbor, next_vias))
        if end is None:
            break
        cursor = end
        while cursor in parents:
            nodes.add(cursor[0])
            cursor, edge_id = parents[cursor]
            edges.add(edge_id)
        pending.difference_update(nodes)
    return edges, pending


def _nearby_blockers(graph, geometry):
    return sorted(ref for ref, shape in graph.courtyards.items() if shape.distance(geometry) < .5)


def price_channel_congestion(graph: ChannelGraph, *, iterations=5, eta=1.0, via_penalty=2.0,
                             initial_prices=None) -> CongestionPricing:
    """Reroute shared trees under projected dual prices and return the best observed flows."""
    if iterations < 1 or eta <= 0 or via_penalty < 0:
        raise ValueError("Pricing requires positive iterations and step size, and a nonnegative via penalty")
    adjacency = defaultdict(list)
    for edge in graph.edges.values():
        adjacency[edge.a].append((edge.b, edge))
        adjacency[edge.b].append((edge.a, edge))
    prices = {ref: max(0, value) for ref, value in (initial_prices or {}).items() if ref in graph.edges and value > 0}
    best = None
    demand_map = {d.nets: d for d in graph.demands}
    for index in range(iterations):
        loads = defaultdict(lambda: [0.0, set()])
        trees, failures = {}, []
        for demand in graph.demands:
            edges, pending = _tree(demand, adjacency, prices, via_penalty)
            trees[demand.nets] = edges
            if pending:
                failures.append((demand, pending))
            for edge_id in edges:
                edge = graph.edges[edge_id]
                loads[edge_id][0] += edge.access_width_mm or demand.demand_mm
                loads[edge_id][1].update(demand.nets)
        overflow = {edge_id: load[0] - graph.edges[edge_id].capacity_mm for edge_id, load in loads.items()
                    if load[0] > graph.edges[edge_id].capacity_mm + _EPS}
        key = (sum(len(pending) for _, pending in failures), sum(overflow.values()),
               sum(graph.edges[edge_id].length_mm for edges in trees.values() for edge_id in edges))
        if best is None or key < best[0]:
            best = key, loads, trees, failures, overflow, prices.copy()
        if not overflow:
            break
        # Include formerly congested corridors to let their prices decay as demand moves away.
        step = eta / sqrt(index + 1)
        for edge_id in prices.keys() | overflow.keys():
            prices[edge_id] = max(0, prices.get(edge_id, 0) + step * (
                loads.get(edge_id, (0, ()))[0] - graph.edges[edge_id].capacity_mm
            ))
    _, loads, trees, failures, overflow, best_prices = best
    for edge_id in set(prices) | best_prices.keys():
        prices[edge_id] = max(prices.get(edge_id, 0), best_prices.get(edge_id, 0))
    report_edges = loads.keys() | {edge_id for edge_id, price in prices.items() if price > 0}
    reports = []
    for ref in sorted(report_edges):
        used, nets = loads.get(ref, (0, ()))
        reports.append(ChannelEdgeLoad(edge_id=ref, layer_ids=graph.edges[ref].layer_ids, demand_mm=used,
                                       capacity_mm=graph.edges[ref].capacity_mm, overflow_mm=overflow.get(ref, 0),
                                       net_refs=sorted(nets), price=prices.get(ref, 0)))
    witnesses = list(graph.proofs)
    for edge_id, excess in sorted(overflow.items(), key=lambda item: (-item[1], item[0])):
        edge = graph.edges[edge_id]
        net_refs = loads[edge_id][1]
        blockers = _nearby_blockers(graph, edge.geometry)
        involved = sorted({ref for nets, used in trees.items() if edge_id in used for ref in demand_map[nets].object_refs})
        witnesses.append(ConflictWitness(
            witness_id=f"overflow:{edge_id}", kind="channel_overflow", evidence_level="HEURISTIC_CONGESTION",
            object_refs=sorted(net_refs | set(involved)), layer_ids=edge.layer_ids,
            region_bbox=BBox2D.from_bounds(edge.geometry.bounds), demand_mm=loads[edge_id][0],
            capacity_mm=edge.capacity_mm, overflow_mm=excess, pose_digest=pose_digest(graph.poses, involved),
            blocking_comp_ids=blockers, suggested_actions=["translate_rigid_group", "reroute_branch", "relocate_passive"],
        ))
    for demand, pending in failures:
        points = [node[:2] for node in demand.terminals]
        shape = LineString(points) if len(set(points)) > 1 else Point(points[0])
        witnesses.append(ConflictWitness(
            witness_id=f"corridor:{'/'.join(demand.nets)}", kind="channel_overflow", evidence_level="HEURISTIC_CONGESTION",
            object_refs=[*demand.nets, *demand.object_refs], layer_ids=sorted({node[2] for node in pending}),
            region_bbox=BBox2D.from_bounds(shape.bounds), demand_mm=demand.demand_mm, overflow_mm=demand.demand_mm,
            pose_digest=pose_digest(graph.poses, demand.object_refs), blocking_comp_ids=_nearby_blockers(graph, shape),
            suggested_actions=["translate_rigid_group", "reroute_branch", "relocate_passive"],
        ))
    for comp_id, net, (x, y, layer) in graph.unavailable_ports:
        point = Point(x, y)
        witnesses.append(ConflictWitness(
            witness_id=f"portal:{comp_id}:{net}:{x:g}:{y:g}", kind="pad_escape_blocked", evidence_level="HEURISTIC_CONGESTION",
            object_refs=[comp_id, net], layer_ids=[layer], region_bbox=BBox2D.from_bounds(point.bounds),
            pose_digest=pose_digest(graph.poses, [comp_id]), blocking_comp_ids=_nearby_blockers(graph, point),
            suggested_actions=["rotate_rigid_group", "relocate_passive"],
        ))
    for pair, source, target in graph.polarity_crossings:
        positions = [(graph.poses[ref].x_mm, graph.poses[ref].y_mm) for ref in (source, target)]
        witnesses.append(ConflictWitness(
            witness_id=f"polarity:{pair}:{source}:{target}", kind="diff_pair_polarity_cross",
            evidence_level="HEURISTIC_CONGESTION", object_refs=[pair, source, target],
            region_bbox=BBox2D.from_bounds(LineString(positions).bounds),
            pose_digest=pose_digest(graph.poses, [source, target]), suggested_actions=["rotate_rigid_group"],
        ))
    diagnostic = ("channel_overflow" if overflow or failures or graph.proofs or graph.unavailable_ports
                  else "channel_ok_high_inversions" if graph.inversions else "channel_ok")
    priced_regions = defaultdict(list)
    for edge_id, price in sorted(prices.items()):
        if price > 0:
            edge = graph.edges[edge_id]
            region = BBox2D.from_bounds(edge.geometry.buffer(.25).bounds)
            for layer in edge.layer_ids:
                priced_regions[layer].append((region, price))
    if diagnostic == "channel_overflow":
        actions = ("translate_rigid_group", "reroute_branch", "relocate_passive")
    elif diagnostic == "channel_ok_high_inversions":
        actions = ("rotate_rigid_group",)
    else:
        actions = ()
    return CongestionPricing(reports, witnesses, prices, trees, diagnostic, dict(priced_regions), actions)
