"""Copper geometry, spatial contacts, and trace-length measurement."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256
from heapq import heappop, heappush
from math import cos, dist, pi, radians, sin

from shapely import STRtree, bounds, box, get_coordinates, get_parts, get_rings, prepare
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, substring, unary_union

from .._geometry import arc_points, footprint_to_world, pad_center_world
from ..protocol import ContactEvidence

CONTACT_TOL_MM = 0.002
GEOMETRY_EPS_MM = 1e-7
WRITEBACK_ERROR_MM = 0.0005
ARC_ERROR_MM = 0.0005
TICKS_PER_MM = 1_000_000_000
EndpointKey = tuple[str, str, str, str]


def sagitta_mm(radius, quad_segs=32):
    return radius * (1 - cos(pi / (4 * quad_segs)))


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
    pad_index: int | None = None
    uncertainty_mm: float = WRITEBACK_ERROR_MM
    pose_key: tuple = ()
    cavity: BaseGeometry | None = None
    nonplated: bool = False
    length_scale: float = 1.0
    feature_role: str = ""

    @cached_property
    def interior(self):
        core = self.geometry.buffer(-self.uncertainty_mm - 1e-12)
        prepare(core)
        return core

    @cached_property
    def shape_interior(self):
        error = self.uncertainty_mm - WRITEBACK_ERROR_MM
        return self.geometry.buffer(-error) if error > 0 else self.geometry

    @cached_property
    def boundary_index(self):
        # Index short, contiguous chains once per pour. Include void boundaries.
        chains = []
        for ring in get_rings(get_parts(self.geometry)):
            coords = get_coordinates(ring)
            chains.extend(LineString(coords[i:i + 17]) for i in range(0, len(coords) - 1, 16))
        return STRtree(chains)

    @cached_property
    def fingerprint(self):
        # Include pose even for rotationally symmetric pads. The geometry alone
        # cannot demonstrate that the original contact was left untouched.
        identity = (self.kind, self.ref, self.net, self.layers, self.endpoint,
                    self.pose_key, self.uncertainty_mm)
        return sha256(repr(identity).encode() + self.geometry.wkb).hexdigest()


def copper_gap(a, b):
    if b.kind == "COPPER":
        a, b = b, a
    if a.kind != "COPPER" or a.geometry.geom_type not in ("Polygon", "MultiPolygon"):
        return a.geometry.distance(b.geometry)
    prepare(a.geometry)
    if a.geometry.intersects(b.geometry):
        return 0.0
    # For disjoint objects the closest point on a filled zone is on its boundary.
    _, distances = a.boundary_index.query_nearest(b.geometry, return_distance=True, all_matches=False)
    return distances[0] if len(distances) else a.geometry.distance(b.geometry)


def contact_evidence(a, b, layer, baseline_contact_id=None, *, measure_width=True, max_gap=None):
    """An eroded interior intersection witnesses contact despite both error budgets."""
    gap = copper_gap(a, b)
    if max_gap is not None and gap > max_gap:
        return None
    rigid = (a.kind == b.kind == "PAD" and a.endpoint is not None and b.endpoint is not None
             and a.endpoint[0] == b.endpoint[0])
    bound = a.uncertainty_mm + b.uncertainty_mm
    if rigid:
        bound = max(0., a.uncertainty_mm - WRITEBACK_ERROR_MM) + max(0., b.uncertainty_mm - WRITEBACK_ERROR_MM)
    width = 0.0
    state = "numerically_ambiguous"
    if gap > max(CONTACT_TOL_MM, bound) + 1e-12:
        state = "certain_separation"
    elif gap == 0:
        if rigid:
            contact = a.shape_interior.intersection(b.shape_interior).area > 0
        else:
            x, y = (b, a) if b.kind == "COPPER" else (a, b)
            contact = x.interior.intersects(y.interior)
        if contact:
            state = "certain_contact"
    if gap == 0 and measure_width:
        # Report a witnessed width, not the error budget. A representative
        # point and its nearest boundary define an inscribed disk in the patch.
        patch = a.geometry.intersection(b.geometry)
        if patch.area:
            patch = max(getattr(patch, "geoms", [patch]), key=lambda part: part.area)
            width = 2 * patch.representative_point().distance(patch.boundary)
    return ContactEvidence(a_id=a.ref, b_id=b.ref, layer_id=layer, physical_state=state,
                           distance_mm=gap, uncertainty_bound_mm=bound, overlap_width_mm=width,
                           baseline_contact_id=baseline_contact_id)


def _with_copper_layers(pad, comp, pose, active):
    if pad.layer_ids:
        layers = pad.layer_ids
    elif pad.is_through_hole or pad.layer_id in (0, 12) or pad.hole_mm > 0 or pad.hole_shape != "NONE":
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
        for index, pad in enumerate(comp.pads):
            label = f"{comp.designator}.{pad.pad_number}"
            if numbers[pad.pad_number] > 1:
                label += f"/{pad.pad_id or index}"
            layers = _with_copper_layers(pad, comp, pose, board.active_copper_layers)
            endpoint = (comp.id, pad.pad_number, pad.pad_id, pad.net)
            center = pad_center_world(pad, pose)
            geometry = footprint_to_world(pad.local_copper(), pose)
            if geometry.area <= 0:
                # An unresolved footprint pin is an endpoint with unknown copper geometry.
                layers = ()
            axis, drill_radius = pad.local_hole_core()
            hole = axis.buffer(drill_radius, quad_segs=128) if drill_radius else axis
            cavity = None if hole.is_empty else footprint_to_world(hole, pose)
            radius = pad.corner_radius_mm
            if pad.shape.upper() in {"CIRCLE", "ELLIPSE", "OVAL", "ROUND", "CAPSULE", "OBLONG"}:
                radius = max(pad.width_mm, pad.height_mm) / 2
            error = max(sagitta_mm(radius), sagitta_mm(drill_radius, 128))
            groups = [layers] if pad.plated or len(layers) <= 1 else [(layer,) for layer in layers]
            for group in groups:
                yield Copper(label, "PAD", pad.net, group, geometry, center=center, endpoint=endpoint,
                             pad_index=index, cavity=cavity, nonplated=not pad.plated,
                             uncertainty_mm=WRITEBACK_ERROR_MM + error,
                             pose_key=(pose.x_mm, pose.y_mm, pose.layer, pose.angle_deg, pad.angle_deg))


def _track_points(track):
    a, b = (track.start_x_mm, track.start_y_mm), (track.end_x_mm, track.end_y_mm)
    return arc_points(a, b, track.arc_angle_deg, ARC_ERROR_MM) if track.arc_angle_deg else [a, b]


def track_length_mm(track):
    chord = dist((track.start_x_mm, track.start_y_mm), (track.end_x_mm, track.end_y_mm))
    if not track.arc_angle_deg:
        return chord
    sweep = radians(abs(track.arc_angle_deg))
    return chord * sweep / (2 * sin(sweep / 2))


def copper_primitives(board, poses, routing, *, preview_fills=None, native_verified=False):
    active = board.active_copper_layers
    yield from _pad_copper(board, poses)
    for track in routing.tracks:
        points = _track_points(track)
        line = LineString(points)
        core = line if line.length else Point(points[0])
        yield Copper(track.id, "TRACK", track.net, (track.layer_id,),
                     core.buffer(track.width_mm / 2, quad_segs=32),
                     center=None if line.length else core, centerline=line if line.length else None,
                     pose_key=(track.ownership, track.arc_angle_deg, points[0], points[-1]),
                     length_scale=track_length_mm(track) / line.length if line.length else 1.0,
                     uncertainty_mm=WRITEBACK_ERROR_MM + sagitta_mm(track.width_mm / 2)
                     + (ARC_ERROR_MM if track.arc_angle_deg else 0))
    for via in routing.vias:
        center = Point(via.x_mm, via.y_mm)
        lands = via.layer_ids if via.layer_ids and 12 not in via.layer_ids else active
        layers = tuple(layer for layer in lands if layer not in via.unused_inner_layers and (
            not via.conductive_span or 12 in via.conductive_span or layer in via.conductive_span
        ))
        # A conservative drill obstacle is not proof of electrical continuity.
        split = via.span_kind == "unknown_span" or via.feature_role == "mounting_hole"
        groups = [(layer,) for layer in layers] if split and layers else [layers]
        annulus = center.buffer(via.diameter_mm / 2, quad_segs=32)
        cavity = center.buffer(via.drill_mm / 2, quad_segs=32)
        if via.drill_mm:
            annulus = annulus.difference(cavity)
        for group in groups:
            yield Copper(via.id, "VIA", via.net, group, annulus, center=center,
                         cavity=cavity, nonplated=via.feature_role == "mounting_hole",
                         pose_key=(via.ownership, via.span_kind, via.drill_mm),
                         uncertainty_mm=WRITEBACK_ERROR_MM + sagitta_mm(via.diameter_mm / 2))
    def unchanged_pose(comp):
        pose = poses[comp.id]
        return (comp.x_mm, comp.y_mm, comp.angle_deg, comp.layer) == (
            pose.x_mm, pose.y_mm, pose.angle_deg, pose.layer
        )

    def same_inventory(items, baseline):
        return (items == baseline or len(items) == len(baseline)
                and sorted(items, key=lambda item: item.id) == sorted(baseline, key=lambda item: item.id))

    unchanged = (same_inventory(routing.tracks, board.tracks) and same_inventory(routing.vias, board.vias)
                 and all(unchanged_pose(comp) for comp in board.components))
    for region in board.geometry_regions:
        if region.feature_role == "derived_fill" and (
            preview_fills is not None or region.ownership == "conservative_preview"
            or native_verified and (region.fill_validity != "valid" or region.ownership != "imported")
        ):
            continue
        if region.feature_role == "pour_intent" or region.fill_validity in ("stale", "missing"):
            continue
        if region.feature_role in ("derived_fill", "derived_teardrop") and (
            not unchanged or region.feature_role == "derived_fill" and region.fill_validity not in ("valid", "rebuilt")
        ):
            continue
        yield from _region_copper(region, active)
    # These are computed against the proposed pose and routing, even when
    # the source board's derived geometry was invalidated by edits.
    for region in preview_fills or ():
        yield from _region_copper(region, active)


def _region_copper(region, active):
    if region.kind == "copper_zone" and region.is_filled:
        for layer in active:
            if region.applies_to([layer]):
                yield Copper(region.region_id, "COPPER", region.net, (layer,), region.polygon,
                             pose_key=(region.ownership,), feature_role=region.feature_role,
                             uncertainty_mm=WRITEBACK_ERROR_MM + (0 if region.exact else region.approximation_tol_mm))


def conductive_parts(copper):
    """Subtract holes only for electrical reasoning. DFM needs the pre-drill pad envelope."""
    cuts = [p.cavity for p in copper if p.nonplated and p.cavity is not None and not p.cavity.is_empty]
    tree = STRtree(cuts) if cuts else None
    for obj in copper:
        holes = [cuts[i] for i in tree.query(obj.geometry, predicate="intersects")] if tree else []
        if obj.kind == "PAD" and obj.cavity is not None and not obj.nonplated:
            holes.append(obj.cavity)
        if not holes:
            yield obj
            continue
        remaining = obj.geometry.difference(unary_union(holes))
        if remaining.is_empty:
            if obj.endpoint:
                yield replace(obj, geometry=remaining, layers=())
            continue
        for part in getattr(remaining, "geoms", [remaining]):
            if not part.area:
                continue
            line = obj.centerline
            if line is not None and remaining.geom_type == "MultiPolygon":
                # Keep projection events on their own side of an NPTH
                # cut. The remnants must not share the original whole axis.
                section = line.intersection(part)
                offsets = [line.project(Point(xy)) for segment in getattr(section, "geoms", [section])
                           for xy in segment.coords]
                if offsets and max(offsets) > min(offsets):
                    line = substring(line, min(offsets), max(offsets))
            yield replace(obj, geometry=part, centerline=line)


def nearby_copper(copper, radius, *, same_net_only=False):
    """Broad phase only. Callers check exact gaps after cheap net filters."""
    by_layer = defaultdict(list)
    for index, item in enumerate(copper):
        if same_net_only and not item.net:
            continue
        for layer in item.layers:
            by_layer[layer, item.net if same_net_only else None].append(index)
    for (layer, _), indices in by_layer.items():
        if len(indices) < 2:
            continue
        geometries = [copper[index].geometry for index in indices]
        tree = STRtree(geometries)
        queries = tree.geometries
        if radius:
            left, bottom, right, top = bounds(queries).T
            queries = box(left - radius, bottom - radius, right + radius, top + radius)
        source, target = tree.query(queries)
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

    def electrical_partition(self):
        """Canonical pin islands, independent of primitive order and union-find root IDs."""
        islands = defaultdict(set)
        for endpoint, indices in self.endpoints.items():
            for i in indices:
                islands[self.root(i)].add(endpoint)
        return sorted(sorted(group) for group in islands.values())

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
        avoid_pads = {(i, 0) for endpoint in avoid if endpoint.net == source.net
                      for i in self.endpoint_indices(endpoint)}
        # A continuous trace may pass across a pad without traversing its pad node.
        blocked = avoid_pads | {other for pad in avoid_pads for other, _ in graph.get(pad, [])
                                if self.copper[other[0]].kind == "TRACK"}
        queue = [(0, (i, 0)) for i in start]
        distances = {node: 0 for _, node in queue}
        goals = {(i, 0) for i in ends}
        while queue:
            distance, node = heappop(queue)
            if node in goals:
                return distance / TICKS_PER_MM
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
        intervals = defaultdict(list)

        def ticks(i, position):
            # Same non-negative, round-half-up tick convention as Rust.
            return int(position * self.copper[i].length_scale * TICKS_PER_MM + 0.5)

        def link(a, b, cost):
            adjacency[a].append((b, cost))
            adjacency[b].append((a, cost))
            offsets[a[0]].add(a[1])
            offsets[b[0]].add(b[1])

        for i, j in self.contacts:
            a, b = self.copper[i], self.copper[j]
            if a.net != net or "COPPER" in (a.kind, b.kind):
                continue
            if a.centerline is not None and b.centerline is not None:
                interval = _parallel_overlap(a.centerline, b.centerline)
                if interval:
                    u, v, x, y = interval
                    sign = 1 if x < y else -1
                    lo, hi, start = ticks(i, u), ticks(i, v), ticks(j, x)
                    end = start + sign * (hi - lo)
                    intervals[i].append((j, lo, hi, start, sign))
                    intervals[j].append((i, min(start, end), max(start, end), lo if sign > 0 else hi, sign))
                    link((i, lo), (j, start), 0)
                    link((i, hi), (j, end), 0)
                    continue
            for u, v in _contact_offsets(a, b):
                link((i, ticks(i, u)), (j, ticks(j, v)), 0)

        # A branch, via or target in the middle of an overlap must be
        # accessible from both conductors, including stacked overlaps.
        for seed in sorted(adjacency):
            pending = [seed]
            seen = {seed[0]}
            while pending:
                i, u = pending.pop()
                for j, lo, hi, start, sign in intervals.get(i, ()):
                    if j not in seen and lo <= u <= hi:
                        seen.add(j)
                        v = start + sign * (u - lo)
                        pending.append((j, v))
                        link((i, u), (j, v), 0)
        for i, locations in offsets.items():
            ordered = sorted(locations)
            for a, b in zip(ordered, ordered[1:]):
                link((i, a), (i, b), b - a)
        return adjacency


def _contact_offsets(a, b):
    if a.centerline is not None and b.centerline is not None:
        hits = a.centerline.intersection(b.centerline)
        if hits.is_empty:
            x, y = nearest_points(a.centerline, b.centerline)
            yield a.centerline.project(x), b.centerline.project(y)
        else:
            for hit in getattr(hits, "geoms", [hits]):
                for xy in hit.coords:
                    point = Point(xy)
                    yield a.centerline.project(point), b.centerline.project(point)
    elif a.centerline is not None:
        yield a.centerline.project(b.center), 0.0
    elif b.centerline is not None:
        yield 0.0, b.centerline.project(a.center)
    else:
        yield 0.0, 0.0


def _parallel_overlap(a, b):
    """Signed correspondence of the two projected centreline intervals."""
    if len(a.coords) != 2 or len(b.coords) != 2:
        return None
    (x0, y0), (x1, y1) = a.coords
    (x2, y2), (x3, y3) = b.coords
    cross = (x1 - x0) * (y3 - y2) - (y1 - y0) * (x3 - x2)
    if abs(cross) > 1e-12 * a.length * b.length:
        return None
    lo, hi = sorted(a.project(Point(xy)) for xy in b.coords)
    if hi - lo > 1e-9:
        return lo, hi, b.project(a.interpolate(lo)), b.project(a.interpolate(hi))
