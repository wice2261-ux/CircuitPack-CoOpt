"""Conservative ground stitching and crystal shielding for native PCB writeback."""

import re
from collections import defaultdict
from math import ceil, dist, floor, inf

from shapely import LineString, Point, Polygon, box, prepare
from shapely.ops import polylabel, unary_union

from cpco.eprj3.stream import RecordStream
from cpco.eprj3.writer import apply_routing_to_epcb2
from cpco.pack.clustering import _needs_clock_keepout, classify_component, is_ground_net
from cpco.spi import RoutingResult

from ..eval.copper import copper_primitives
from ..protocol import ComponentPoseV2, Contractv2, TrackV2, ViaV2
from ..protocol.rules import resolve_effective_rules
from .paths import polygon_parts

_MAX_STITCHES = 36
# The generic clock detector accepts a frequency alone (also common on RF parts).
_NON_CLOCK = re.compile(
    r"ANTENNA|\bANT(?![A-Z])|MAGNETOMETER|CREEPAGE|HIGH[ _-]?VOLTAGE|ANALOG|天线|磁力计|爬电|高压|模拟", re.I,
)


def _ground(board, guard_layers=()):
    layers = defaultdict(set)
    for spec in board.layer_stack:
        for net in spec.pour_nets:
            layers[net].add(spec.layer_id)
    for layer, net in board.plane_layer_nets.items():
        layers[net].add(layer)
    for region in board.geometry_regions:
        if region.feature_role == "pour_intent":
            layers[region.net].update(region.layer_ids)
    active = set(board.active_copper_layers)
    choices = []
    for net, ids in layers.items():
        ids &= active
        if is_ground_net(net) and (len(ids) >= 2 or ids.intersection(guard_layers)):
            choices.append(net)
    if not choices:
        return None, set()
    net = min(choices, key=lambda n: (-len(layers[n]), n))
    return net, layers[net]


def _via_size(board, rules):
    if rules.rule_conflicts or (rules.authorized_via_spans is not None
                                and board.active_copper_layers not in rules.authorized_via_spans):
        return None
    ring = max(0.001, rules.min_annular_ring_mm or 0)
    max_dia = rules.via_max_diameter_mm if rules.via_max_diameter_mm is not None else inf
    max_drill = rules.via_max_drill_mm if rules.via_max_drill_mm is not None else inf
    drill = min(max(board.default_via_drill_mm, rules.via_min_drill_mm or 0), max_drill, max_dia - 2 * ring)
    dia = min(max(board.default_via_diameter_mm, rules.via_min_diameter_mm or 0, drill + 2 * ring), max_dia)
    if drill <= 0 or drill < (rules.via_min_drill_mm or 0) or dia < (rules.via_min_diameter_mm or 0):
        return None
    return dia, drill


class _Layout:
    """Geometry shared by through drills, single-layer traces and estimated pour islands."""

    def __init__(self, board, poses, routing, contract, net, rules, size):
        self.board, self.net = board, net
        self.rules = rules
        self.dia, self.drill = size
        self.gap = max(board.default_clearance_mm, rules.native_contact_mm, rules.native_track_mm,
                       rules.hole_to_copper_clearance_mm or 0, *(c.clearance_mm for c in contract.net_classes)) + .03
        self.drill_gap = max(self.gap, rules.hole_to_hole_plated_mm or 0,
                             rules.same_net_drill_clearance_mm or 0, rules.diff_net_drill_clearance_mm or 0)
        self.edge = max(rules.native_edge_mm, rules.copper_to_edge_mm)
        self.mask = (max(0, rules.top_solder_expansion_mm or 0, rules.bottom_solder_expansion_mm or 0)
                     + (rules.min_solder_mask_bridge_mm or 0) + .03)
        self.components = {c.id: c for c in board.components}
        self.policies = [p for p in (*board.layer_operation_policies, *contract.layer_policies)
                         if not p.net_filter or net in p.net_filter]
        self.copper = list(copper_primitives(board, poses, routing, preview_fills=[]))
        regions = board.geometry_regions
        outlines = [r.polygon for r in regions if r.kind == "board_outline"]
        if not outlines and board.board_outline_bbox:
            outlines.append(box(*board.board_outline_bbox.bounds))
        self.outline = unary_union(outlines).difference(unary_union([r.polygon for r in regions if r.kind == "cutout"]))
        self.keepouts = [r for r in regions if r.kind == "keepout"]
        self.via_zone = self.safe_zone(self.dia / 2)
        prepare(self.via_zone)

    def safe_zone(self, radius, layer=None):
        via = layer is None
        layers = self.board.active_copper_layers if via else [layer]
        inset = self.edge + radius + .03
        if via:
            inset = max(inset + .02, self.rules.drill_to_edge_mm + self.drill / 2 + .05)
        zone = self.outline.buffer(-inset)
        for n in layers:
            keepins = [r.polygon for r in self.board.geometry_regions
                       if r.kind == "route_keepin" and r.applies_to([n])]
            if keepins:
                zone = zone.intersection(unary_union(keepins).buffer(-radius - .01))
        blocked = []
        for policy in self.policies:
            permissions = (policy.place_via_land, policy.drill_through) if via else (policy.route_track,)
            if policy.layer_id in layers and set(permissions) & {"forbid", "requires_validation"}:
                if policy.region_bbox is None:
                    return Polygon()
                blocked.append(box(*policy.region_bbox.bounds).buffer(radius + .01))
        operation = "VIA" if via else "TRACK"
        for r in self.keepouts:
            if r.applies_to(layers) and (not r.prohibit_types or operation in map(str.upper, r.prohibit_types)):
                blocked.append(r.polygon.buffer(radius + self.gap))
        for c in self.copper:
            if c.cavity is not None:
                clearance = self.drill_gap if via else self.gap
                blocked.append(c.cavity.buffer(radius + clearance + .05))
            if not via and layer not in c.layers:
                continue
            if via and c.kind == "VIA":
                # Account for large existing lands as well as drill-to-drill spacing.
                blocked.append(c.center.buffer(max(self.dia, radius + c.geometry.bounds[2] - c.center.x)
                                               + self.drill_gap + .10, quad_segs=32))
            elif via and c.kind == "PAD":
                pad = self.components[c.endpoint[0]].pads[c.pad_index]
                mask = self.mask + max(0, pad.solder_mask_expansion_mm or 0)
                blocked.append(c.geometry.buffer(radius + max(self.gap + .08, mask)))
            elif c.net != self.net or c.nonplated:
                blocked.append(c.geometry.buffer(radius + self.gap + c.uncertainty_mm))
        return zone.difference(unary_union(blocked))

    def islands(self, layer):
        pour = self.outline.buffer(-self.edge)
        boundaries = [r.polygon for r in self.board.geometry_regions if r.feature_role == "pour_intent"
                      and r.net == self.net and r.applies_to([layer])]
        if boundaries:
            pour = pour.intersection(unary_union(boundaries))
        # A stitching land needs room inside its pour, even where drilling is legal.
        blocked = [r.polygon.buffer(self.gap + self.dia / 2) for r in self.keepouts if r.applies_to([layer])
                   and (not r.prohibit_types or {"POUR", "COPPER"}.intersection(map(str.upper, r.prohibit_types)))]
        anchors = []
        for c in self.copper:
            if layer not in c.layers:
                continue
            if c.net != self.net or c.nonplated:
                blocked.append(c.geometry.buffer(self.gap + .12))
                if c.cavity is not None:
                    blocked.append(c.cavity.buffer(self.gap + .12))
            elif c.kind in ("PAD", "VIA"):
                if c.cavity is not None:
                    anchors.append(c.geometry)
                if c.kind == "PAD":
                    blocked.append(c.geometry.buffer(.05))
        for island in polygon_parts(pour.difference(unary_union(blocked))):
            if island.area < 1.8 or not self.via_zone.intersects(island):
                continue
            zone = island.intersection(self.via_zone)
            if zone.area >= .8:
                yield zone, any(island.distance(a) <= .3 for a in anchors)


def _layout(board, poses, routing, contract, net):
    if not net or not (routing.tracks or routing.vias) or len(board.active_copper_layers) < 2:
        return None
    contract = contract or Contractv2()
    rules = resolve_effective_rules(board, contract)
    size = _via_size(board, rules)
    return _Layout(board, poses, routing, contract, net, rules, size) if size else None


def _emit(stream, index, routing, layout, points, *, prefix, segments=()):
    """Use the native writer for all mil conversions and record defaults."""
    if not points:
        return 0
    # Pending taper regeneration must not advance the fence's tickets on replay.
    records = [r for r in stream.section_records(index) if not (
        r.kind == "TEARDROP" and r.id.startswith("cpco_td_") and not r.payload.get("locked"))]
    native = RecordStream(records)
    used = {r.id for r in records}
    ticket = max((r.header.get("ticket", 0) for r in records), default=0)

    def uid(prefix):
        nonlocal ticket
        ticket += 1
        while f"{prefix}{ticket}" in used:
            ticket += 1
        return f"{prefix}{ticket}"

    tracks = [TrackV2(id=uid("cpco_cg_t_"), net=layout.net, layer_id=layer, width_mm=width,
                      start_x_mm=a[0], start_y_mm=a[1], end_x_mm=b[0], end_y_mm=b[1])
              for layer, width, a, b in segments]
    vias = [ViaV2(id=uid(prefix), net=layout.net, x_mm=x, y_mm=y, diameter_mm=layout.dia, drill_mm=layout.drill)
            for x, y in points]
    apply_routing_to_epcb2(native, RoutingResult(engine_name="shielding", tracks=[t.model_dump() for t in tracks],
                                                vias=[v.model_dump() for v in vias]))
    stream.insert_records(index, [(r.header, r.payload) for r in native.records if r.id not in used])
    routing.tracks.extend(tracks)
    routing.vias.extend(vias)
    return len(tracks) + len(vias)


def _poses(board, placement):
    poses = {c.id: ComponentPoseV2.from_component(c) for c in board.components}
    poses.update((p.comp_id, p) for p in placement.poses)
    return poses


def insert_stitching_vias(stream, index, board, placement, routing, contract=None):
    board = board.with_placed_regions(placement, contract)
    net, layers = _ground(board)
    outer = sorted({1, 2} & layers)
    if not outer:
        return 0
    layout = _layout(board, _poses(board, placement), routing, contract, net)
    if not layout or layout.via_zone.is_empty:
        return 0
    points = []
    anchors = [(c.center.x, c.center.y) for c in layout.copper
               if c.net == net and c.cavity is not None and c.center is not None and not c.nonplated]
    spacing = max(2., layout.dia + layout.drill_gap + .10)

    def accept(point, minimum):
        xy = (point.x, point.y)
        if layout.via_zone.covers(point) and all(dist(xy, p) >= minimum for p in points):
            points.append(xy)

    # Reserve the budget for unanchored islands on BOTH faces before gridding.
    patches = []
    for layer in outer:
        for zone, anchored in layout.islands(layer):
            if len(points) >= _MAX_STITCHES:
                break
            if not anchored and not any(zone.covers(Point(p)) for p in points):
                part = max(polygon_parts(zone), key=lambda p: p.area)
                point = polylabel(part, tolerance=.05)
                accept(point if part.covers(point) else part.representative_point(), spacing)
            if zone.area >= 3:
                patches.append(zone)
    pitch = 2.8
    for zone in patches:
        if len(points) >= _MAX_STITCHES:
            break
        prepare(zone)
        x0, y0, x1, y1 = zone.bounds
        for i in range(ceil(x0 / pitch), floor(x1 / pitch) + 1):
            if len(points) >= _MAX_STITCHES:
                break
            for j in range(ceil(y0 / pitch), floor(y1 / pitch) + 1):
                xy = i * pitch, j * pitch
                point = Point(xy)
                if zone.contains(point) and all(dist(xy, a) >= 2.6 for a in anchors):
                    accept(point, max(spacing, 2.6))
                if len(points) >= _MAX_STITCHES:
                    break
    return _emit(stream, index, routing, layout, points, prefix="cpco_sv_")


def _perimeter(bounds, offset, pitch):
    x, y, u, v = bounds
    corners = [(x-offset, y-offset), (x-offset, v+offset), (u+offset, v+offset), (u+offset, y-offset)]
    for side, a in enumerate(corners):
        b = corners[(side + 1) % 4]
        length = dist(a, b)
        dx, dy = (b[0]-a[0])/length, (b[1]-a[1])/length
        steps = max(1, round(length / pitch))
        for i in range(steps):
            s = i * length / steps
            yield side, [(a[0] + dx*(s+t) - dy*n, a[1] + dy*(s+t) + dx*n)
                         for n, t in ((0, 0), (.15, 0), (.30, 0), (0, .2), (0, -.2))]


def _join(a, b, side, zone):
    dx, dy = abs(a[0]-b[0]), abs(a[1]-b[1])
    if min(dx, dy) < 1e-8 or abs(dx-dy) < 1e-8:
        paths = [[a, b]]
    else:
        # Follow the departing side to the outer corner first.
        corners = [(a[0], b[1]), (b[0], a[1])]
        paths = [[a, c, b] for c in (corners if side % 2 == 0 else reversed(corners))]
    for path in paths:
        if zone.covers(LineString(path)):
            return list(zip(path, path[1:]))
    return []


def insert_crystal_guards(stream, index, board, placement, routing, contract=None):
    board = board.with_placed_regions(placement, contract)
    poses = _poses(board, placement)
    reasons = defaultdict(set)
    for spec in getattr(contract, "component_keepouts", ()):
        reasons[spec.comp_ref].add(spec.reason)
    components = {c.id: c for c in board.components}
    targets = defaultdict(list)
    for region in board.geometry_regions:
        pose = poses.get(region.bound_comp_id)
        if region.kind != "keepout" or not pose:
            continue
        comp = components[pose.comp_id]
        labels = reasons[comp.id] | reasons[comp.designator]
        if "crystal_copper_keepout" in labels or (
            "COPPER" in map(str.upper, region.prohibit_types)
            and not _NON_CLOCK.search(" ".join((comp.device_title, comp.package, comp.value, *labels)))
            and _needs_clock_keepout(comp, classify_component(comp))
        ):
            layer = 1 if pose.layer == "TOP" else 2
            targets[pose.comp_id, layer].append(region.polygon)
    if not targets:
        return 0
    net, layers = _ground(board, {layer for _, layer in targets})
    layout = _layout(board, poses, routing, contract, net)
    if not layout or layout.via_zone.is_empty:
        return 0
    width = min(.254, board.default_track_width_mm)
    for cls in getattr(contract, "net_classes", ()):
        if net in cls.nets:
            profile = cls.width_profile
            if not profile or profile.enforcement == "strict":
                width = max(width, profile.nominal_width_mm if profile else cls.width_mm)
    offset = layout.dia/2 + layout.gap + .08
    spacing = max(1.05, layout.dia + layout.drill_gap + .25)
    pitch = max(1.25, layout.dia + layout.gap + .45, spacing)
    points, segments, zones = [], [], {}
    for (_, layer), polygons in targets.items():
        if layer not in board.active_copper_layers or (len(layers) < 2 and layer not in layers):
            continue
        if layer not in zones:
            zones[layer] = layout.safe_zone(width/2, layer)
        keepout = unary_union(polygons)
        zone = zones[layer].difference(keepout.buffer(width/2 + layout.gap))
        prepare(zone)
        ring = []
        for side, candidates in _perimeter(keepout.bounds, offset, pitch):
            for xy in candidates:
                if layout.via_zone.covers(Point(xy)) and all(dist(xy, p) >= spacing for p in points):
                    ring.append((side, xy))
                    points.append(xy)
                    break
        for i, (side, a) in enumerate(ring):
            other, b = ring[(i+1) % len(ring)]
            if len(ring) == 1 or (len(ring) == 2 and i) or (other-side) % 4 == 2 or dist(a, b) > 2.6:
                continue
            segments.extend((layer, width, p, q) for p, q in _join(a, b, side, zone))
    return _emit(stream, index, routing, layout, points, prefix="cpco_cg_v_", segments=segments)
