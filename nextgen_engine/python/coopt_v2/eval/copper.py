"""Copper geometry, spatial contacts, and trace-length measurement."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from math import dist, radians, sin

from shapely import STRtree
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from .._geometry import arc_points, footprint_to_world, pad_center_world

CONTACT_TOL_MM = 0.002
GEOMETRY_EPS_MM = 1e-7
EndpointKey = tuple[str, str, str, str]


@dataclass(frozen=True)
class Copper:
    ref: str
    kind: str
    net: str
    layers: tuple[int, ...]
    geometry: BaseGeometry
    center: Point | None = None
    centerline: LineString | None = None
    endpoint: EndpointKey | None = None


def _with_copper_layers(pad, comp, pose, active):
    if pad.layer_ids:
        layers = pad.layer_ids
    elif pad.is_through_hole or pad.layer_id in (0, 12) or pad.hole_mm > 0:
        layers = active
    else:
        layers = [pad.layer_id]
    if pose.layer != comp.layer:
        layers = [3 - layer if layer in (1, 2) else layer for layer in layers]
    return tuple(layer for layer in active if layer in layers and layer not in pad.unused_inner_layers)


def _pad_copper(board, poses):
    for comp in board.components:
        pose = poses[comp.id]
        numbers = Counter(p.pad_number for p in comp.pads)
        for pad in comp.pads:
            label = f"{comp.designator}.{pad.pad_number}"
            if numbers[pad.pad_number] > 1:
                label += f"/{pad.pad_id}"
            layers = _with_copper_layers(pad, comp, pose, board.active_copper_layers)
            endpoint = (comp.id, pad.pad_number, pad.pad_id, pad.net)
            center = pad_center_world(pad, pose)
            geometry = footprint_to_world(pad.local_copper(), pose)
            if geometry.area <= 0:
                # An unresolved footprint pin is an endpoint with unknown copper geometry.
                layers = ()
            if pad.plated or len(layers) <= 1:
                yield Copper(label, "PAD", pad.net, layers, geometry, center=center, endpoint=endpoint)
            else:
                for layer in layers:
                    yield Copper(label, "PAD", pad.net, (layer,), geometry, center=center, endpoint=endpoint)


def _track_points(track):
    a, b = (track.start_x_mm, track.start_y_mm), (track.end_x_mm, track.end_y_mm)
    return arc_points(a, b, track.arc_angle_deg, 0.0005) if track.arc_angle_deg else [a, b]


def track_length_mm(track):
    chord = dist((track.start_x_mm, track.start_y_mm), (track.end_x_mm, track.end_y_mm))
    if not track.arc_angle_deg:
        return chord
    sweep = radians(abs(track.arc_angle_deg))
    return chord * sweep / (2 * sin(sweep / 2))


def copper_primitives(board, poses, routing):
    active = board.active_copper_layers
    yield from _pad_copper(board, poses)
    for track in routing.tracks:
        points = _track_points(track)
        line = LineString(points)
        core = line if line.length else Point(points[0])
        yield Copper(track.id, "TRACK", track.net, (track.layer_id,),
                     core.buffer(track.width_mm / 2, quad_segs=32),
                     center=None if line.length else core, centerline=line if line.length else None)
    for via in routing.vias:
        center = Point(via.x_mm, via.y_mm)
        layers = tuple(layer for layer in (via.layer_ids or active) if layer not in via.unused_inner_layers)
        yield Copper(via.id, "VIA", via.net, layers, center.buffer(via.diameter_mm / 2, quad_segs=32), center=center)
    for region in board.geometry_regions:
        if region.kind == "copper_zone" and region.is_filled:
            for layer in active:
                if region.applies_to([layer]):
                    yield Copper(region.region_id, "COPPER", region.net, (layer,), region.polygon)


def nearby_copper(copper, radius):
    """Yield unique primitive pairs on each shared layer using spatial indexes."""
    by_layer = defaultdict(list)
    for index, item in enumerate(copper):
        for layer in item.layers:
            by_layer[layer].append(index)
    for layer, indices in by_layer.items():
        geometries = [copper[index].geometry for index in indices]
        source, target = STRtree(geometries).query(geometries, predicate="dwithin", distance=radius)
        for i, j in zip(source, target):
            if i < j:
                yield indices[i], indices[j], layer


class CopperGraph:
    """Connected copper islands and independent trace-only shortest paths."""

    def __init__(self, copper, contacts):
        self.copper = copper
        self.contacts = contacts
        self.parents = list(range(len(copper)))
        self.trace_graphs = {}
        for left, right in contacts:
            a, b = self.root(left), self.root(right)
            if a != b:
                self.parents[b] = a
        self.endpoints = defaultdict(list)
        for index, item in enumerate(copper):
            if item.endpoint and item.net:
                self.endpoints[item.endpoint].append(index)

    def root(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def endpoint_indices(self, endpoint):
        exact = (endpoint.comp_id, endpoint.pad_number, endpoint.pad_id, endpoint.net)
        if endpoint.pad_id:
            return self.endpoints.get(exact, [])
        matches = [indices for key, indices in self.endpoints.items() if key[:2] == exact[:2] and key[3] == exact[3]]
        return matches[0] if len(matches) == 1 else []

    def connectivity(self, target_nets=None, target_endpoints=()):
        """Score the largest copper island of each net with at least two endpoints."""
        by_net = defaultdict(list)
        for endpoint in self.selected_endpoints(target_nets, target_endpoints):
            by_net[endpoint[-1]].append(endpoint)
        connected, unrouted_nets = set(), []
        multi_endpoint_nets = 0
        for net, endpoints in sorted(by_net.items()):
            if len(endpoints) == 1:
                connected.add(endpoints[0])
                continue
            multi_endpoint_nets += 1
            islands = defaultdict(set)
            for endpoint in endpoints:
                for index in self.endpoints[endpoint]:
                    islands[self.root(index)].add(endpoint)
            best = min(islands.values(), key=lambda keys: (-len(keys), sorted(keys)))
            if len(best) >= 2:
                connected.update(best)
            if len(best) < len(endpoints):
                unrouted_nets.append(net)
        return connected, unrouted_nets, multi_endpoint_nets

    def selected_endpoints(self, target_nets=None, target_endpoints=()):
        nets = None if target_nets is None else set(target_nets)
        narrowed, exact = set(), set()
        for ref in target_endpoints:
            if nets is not None and ref.net not in nets:
                continue
            indices = self.endpoint_indices(ref)
            if not indices:
                raise ValueError(f"Unknown or ambiguous target pad {ref.designator}.{ref.pad_number} on {ref.net!r}")
            narrowed.add(ref.net)
            exact.update(self.copper[index].endpoint for index in indices)
        return [key for key in self.endpoints if (nets is None or key[-1] in nets)
                and (key[-1] not in narrowed or key in exact)]

    def routed_distance(self, source, dest, *, avoid=()):
        start = self.endpoint_indices(source)
        ends = self.endpoint_indices(dest)
        if not start or not ends or source.net != dest.net:
            return None
        if not {self.root(i) for i in start}.intersection(self.root(i) for i in ends):
            return None
        if source.net not in self.trace_graphs:
            self.trace_graphs[source.net] = self._trace_graph(source.net)
        graph = self.trace_graphs[source.net]
        avoid_pads = {(i, 0.0) for endpoint in avoid if endpoint.net == source.net
                      for i in self.endpoint_indices(endpoint)}
        # A continuous trace may pass across a pad without traversing its pad node.
        blocked = avoid_pads | {other for pad in avoid_pads for other, _ in graph.get(pad, [])
                                if self.copper[other[0]].kind == "TRACK"}
        queue = [(0.0, (i, 0.0)) for i in start]
        distances = {node: 0.0 for _, node in queue}
        goals = {(i, 0.0) for i in ends}
        while queue:
            distance, node = heappop(queue)
            if node in goals:
                return distance
            if distance > distances[node]:
                continue
            for other, length in graph[node]:
                if other in blocked:
                    continue
                candidate = distance + length
                if candidate < distances.get(other, float("inf")):
                    distances[other] = candidate
                    heappush(queue, (candidate, other))
        return None

    def _trace_graph(self, net):
        adjacency = defaultdict(list)
        offsets = defaultdict(set)

        def link(a, b, cost):
            adjacency[a].append((b, cost))
            adjacency[b].append((a, cost))

        for i, j in self.contacts:
            a, b = self.copper[i], self.copper[j]
            if a.net != net or "COPPER" in (a.kind, b.kind):
                continue
            u, v = _contact_offsets(a, b)
            if a.centerline is not None:
                offsets[i].add(u)
            if b.centerline is not None:
                offsets[j].add(v)
            link((i, u), (j, v), 0.0)
        for i, locations in offsets.items():
            ordered = sorted(locations)
            for a, b in zip(ordered, ordered[1:]):
                link((i, a), (i, b), b - a)
        return adjacency


def _contact_offsets(a, b):
    if a.centerline is not None and b.centerline is not None:
        x, y = nearest_points(a.centerline, b.centerline)
        return a.centerline.project(x), b.centerline.project(y)
    if a.centerline is not None:
        return a.centerline.project(b.center), 0.0
    if b.centerline is not None:
        return 0.0, b.centerline.project(a.center)
    return 0.0, 0.0
