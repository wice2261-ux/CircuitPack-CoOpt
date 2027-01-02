"""Conservative ground stitching and crystal shielding for native PCB writeback."""

import re
from collections import defaultdict
from math import ceil, cos, dist, floor, inf, radians, sin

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


def _has_p1_via_intents(contract) -> bool:
    if contract is None or not getattr(contract, "intents", None):
        return False
    return bool(
        contract.return_references
        or contract.via_patterns
        or contract.shield_boundaries
        or any(tr.min_thermal_vias for tr in contract.thermal_relations)
    )


def _p1_via_spacing(layout) -> float:
    return max(0.5, layout.dia + layout.drill_gap + 0.05)


def _find_nearby_via(layout, cx, cy, max_dist, existing, min_spacing):
    """Find the closest legal via center within max_dist of (cx, cy)."""
    base_r = max(min_spacing, layout.dia + layout.drill_gap + 0.02)
    radii = []
    r = base_r
    while r <= max_dist + 1e-6:
        radii.append(min(r, max_dist))
        r += max(0.25, (max_dist - base_r) / 6.0) if max_dist > base_r else 1.0
    if not radii:
        radii = [max_dist]
    for radius in radii:
        steps = max(8, ceil(2 * 3.14159 * radius / max(0.4, min_spacing * 0.5)))
        steps = min(steps, 36)
        for k in range(steps):
            ang = 2 * 3.141592653589793 * k / steps
            xy = (cx + radius * cos(ang), cy + radius * sin(ang))
            pt = Point(xy)
            if layout.via_zone.covers(pt) and all(dist(xy, p) >= min_spacing for p in existing):
                return xy
    return None


def _region_polygon_for_refs(board, poses, refs_map, target_refs, bbox, polygon_mm, *, pad_mm=0.0):
    from .._geometry import courtyard_world
    if polygon_mm and len(polygon_mm) >= 3:
        shape = Polygon(polygon_mm)
    elif bbox is not None:
        shape = box(*bbox.bounds)
    elif target_refs:
        polys = []
        comp_map = {c.id: c for c in board.components}
        for ref in target_refs:
            cid = refs_map.get(ref, ref)
            if cid in comp_map and cid in poses:
                polys.append(courtyard_world(comp_map[cid], poses[cid]))
        shape = unary_union(polys) if polys else Polygon()
    else:
        shape = Polygon()
    if pad_mm > 0 and not shape.is_empty:
        shape = shape.buffer(pad_mm)
    return shape


def generate_p1_vias(board, placement, routing, contract=None):
    """Pure-routing generator for P1 return vias, via patterns, shield fences, and thermal vias.

    Returns (new_vias, new_tracks) without requiring an .epcb2 RecordStream.
    """
    if not _has_p1_via_intents(contract):
        return [], []
    board = board.with_placed_regions(placement, contract)
    poses = _poses(board, placement)
    refs_map = {c.designator: c.id for c in board.components} | {c.id: c.id for c in board.components}
    all_vias = list(routing.vias)
    all_tracks = list(routing.tracks)
    new_vias: list[ViaV2] = []
    new_tracks: list[TrackV2] = []
    existing_ids = {v.id for v in all_vias} | {t.id for t in all_tracks}
    seq = 0

    def next_id(prefix: str) -> str:
        nonlocal seq
        seq += 1
        while f"{prefix}{seq}" in existing_ids:
            seq += 1
        vid = f"{prefix}{seq}"
        existing_ids.add(vid)
        return vid

    def get_layout(net: str):
        working = routing.model_copy(update={"vias": all_vias, "tracks": all_tracks})
        return _layout(board, poses, working, contract, net)

    # 1. ReturnReference companion ground vias for layer-transition signal vias
    for rr in contract.return_references:
        if not rr.require_return_via:
            continue
        layout = get_layout(rr.reference_net)
        if not layout or layout.via_zone.is_empty:
            continue
        min_spacing = _p1_via_spacing(layout)
        ref_pts = [(v.x_mm, v.y_mm) for v in all_vias if v.net == rr.reference_net]
        sig_vias = [v for v in all_vias if v.net in rr.signal_nets]
        for sv in sig_vias:
            if any(dist((sv.x_mm, sv.y_mm), rp) <= rr.max_return_via_dist_mm + 1e-9 for rp in ref_pts):
                continue
            xy = _find_nearby_via(layout, sv.x_mm, sv.y_mm, rr.max_return_via_dist_mm, ref_pts, min_spacing)
            if xy is None:
                continue
            via = ViaV2(id=next_id("cpco_rv_"), net=rr.reference_net, x_mm=xy[0], y_mm=xy[1],
                        diameter_mm=layout.dia, drill_mm=layout.drill)
            all_vias.append(via)
            new_vias.append(via)
            ref_pts.append(xy)

    # 2. ViaPattern arrays
    for vp in contract.via_patterns:
        layout = get_layout(vp.net)
        if not layout or layout.via_zone.is_empty:
            continue
        target = _region_polygon_for_refs(board, poses, refs_map, vp.target_refs, vp.bbox, vp.polygon_mm, pad_mm=0.6)
        zone = target.intersection(layout.via_zone) if not target.is_empty else layout.via_zone
        if zone.is_empty:
            continue
        prepare(zone)
        min_spacing = max(_p1_via_spacing(layout), min(vp.pitch_mm, _p1_via_spacing(layout)))
        pitch = max(vp.pitch_mm, _p1_via_spacing(layout))
        placed = [(v.x_mm, v.y_mm) for v in all_vias if v.net == vp.net]
        added_here = 0
        x0, y0, x1, y1 = zone.bounds
        nx = max(1, floor((x1 - x0) / pitch) + 1)
        ny = max(1, floor((y1 - y0) / pitch) + 1)
        xs = [x0 + i * pitch for i in range(nx)] if nx > 1 else [(x0 + x1) / 2]
        ys = [y0 + j * pitch for j in range(ny)] if ny > 1 else [(y0 + y1) / 2]
        for x in xs:
            for y in ys:
                if added_here >= _MAX_STITCHES:
                    break
                pt = Point(x, y)
                if zone.covers(pt) and all(dist((x, y), p) >= min_spacing for p in placed):
                    via = ViaV2(id=next_id("cpco_vp_"), net=vp.net, x_mm=x, y_mm=y,
                                diameter_mm=layout.dia, drill_mm=layout.drill)
                    all_vias.append(via)
                    new_vias.append(via)
                    placed.append((x, y))
                    added_here += 1
        if added_here < vp.min_vias:
            for part in sorted(polygon_parts(zone), key=lambda p: -p.area):
                if added_here >= vp.min_vias:
                    break
                cx, cy = part.representative_point().coords[0]
                for _ in range(vp.min_vias - added_here):
                    xy = _find_nearby_via(layout, cx, cy, max(vp.max_dist_mm, pitch * 2), placed, _p1_via_spacing(layout))
                    if xy is None:
                        break
                    if not target.is_empty and not target.buffer(0.5).covers(Point(xy)):
                        continue
                    via = ViaV2(id=next_id("cpco_vp_"), net=vp.net, x_mm=xy[0], y_mm=xy[1],
                                diameter_mm=layout.dia, drill_mm=layout.drill)
                    all_vias.append(via)
                    new_vias.append(via)
                    placed.append(xy)
                    added_here += 1

    # 3. ShieldBoundary fence vias + optional guard trace
    for sb in contract.shield_boundaries:
        layout = get_layout(sb.ground_net)
        if not layout or layout.via_zone.is_empty:
            continue
        target = _region_polygon_for_refs(board, poses, refs_map, sb.owner_refs, sb.bbox, sb.polygon_mm)
        if target.is_empty:
            continue
        offset = max(sb.margin_mm, layout.dia / 2 + layout.gap + 0.08)
        spacing = max(layout.dia + layout.drill_gap + 0.15, min(sb.via_pitch_mm, layout.dia + layout.drill_gap + 0.15))
        pitch = max(sb.via_pitch_mm, spacing)
        existing_pts = [(v.x_mm, v.y_mm) for v in all_vias if v.net == sb.ground_net]
        ring = []
        for side, candidates in _perimeter(target.bounds, offset, pitch):
            for xy in candidates:
                if layout.via_zone.covers(Point(xy)) and all(dist(xy, p) >= spacing for p in existing_pts):
                    via = ViaV2(id=next_id("cpco_sb_v_"), net=sb.ground_net, x_mm=xy[0], y_mm=xy[1],
                                diameter_mm=layout.dia, drill_mm=layout.drill)
                    all_vias.append(via)
                    new_vias.append(via)
                    existing_pts.append(xy)
                    ring.append((side, xy))
                    break
        if sb.guard_trace and len(ring) >= 2:
            width = min(0.254, board.default_track_width_mm)
            guard_layers = [l for l in (sb.layer_ids or [1]) if l in board.active_copper_layers and l != 12]
            if not guard_layers:
                guard_layers = [board.active_copper_layers[0]]
            for layer in guard_layers[:1]:
                gz = layout.safe_zone(width / 2, layer).difference(target.buffer(width / 2 + layout.gap))
                prepare(gz)
                for i, (side, a) in enumerate(ring):
                    other, b = ring[(i + 1) % len(ring)]
                    if len(ring) == 2 and i:
                        continue
                    if (other - side) % 4 == 2 or dist(a, b) > max(2.6, pitch * 1.8):
                        continue
                    for p, q in _join(a, b, side, gz):
                        trk = TrackV2(id=next_id("cpco_sb_t_"), net=sb.ground_net, layer_id=layer, width_mm=width,
                                      start_x_mm=p[0], start_y_mm=p[1], end_x_mm=q[0], end_y_mm=q[1])
                        all_tracks.append(trk)
                        new_tracks.append(trk)

    # 4. ThermalRelation thermal vias
    for tr in contract.thermal_relations:
        if not tr.min_thermal_vias:
            continue
        t_net = tr.thermal_net or _ground(board)[0]
        if not t_net:
            continue
        layout = get_layout(t_net)
        if not layout or layout.via_zone.is_empty:
            continue
        min_spacing = _p1_via_spacing(layout)
        placed = [(v.x_mm, v.y_mm) for v in all_vias if v.net == t_net]
        for ref in tr.heat_source_refs:
            target = _region_polygon_for_refs(board, poses, refs_map, [ref], tr.thermal_zone_bbox, [], pad_mm=0.8)
            zone = target.intersection(layout.via_zone) if not target.is_empty else layout.via_zone
            if zone.is_empty:
                continue
            cx, cy = zone.representative_point().coords[0]
            count = sum(1 for p in placed if zone.buffer(0.2).covers(Point(p)))
            for _ in range(max(0, tr.min_thermal_vias - count)):
                xy = _find_nearby_via(layout, cx, cy, max(3.0, min_spacing * tr.min_thermal_vias), placed, min_spacing)
                if xy is None:
                    break
                via = ViaV2(id=next_id("cpco_th_"), net=t_net, x_mm=xy[0], y_mm=xy[1],
                            diameter_mm=layout.dia, drill_mm=layout.drill)
                all_vias.append(via)
                new_vias.append(via)
                placed.append(xy)

    return new_vias, new_tracks


def insert_p1_via_patterns(stream, index, board, placement, routing, contract=None):
    """Materialize P1 return vias, via patterns, shield fences, and thermal vias into .epcb2."""
    new_vias, new_tracks = generate_p1_vias(board, placement, routing, contract)
    if not new_vias and not new_tracks:
        return 0
    records = [r for r in stream.section_records(index) if not (
        r.kind == "TEARDROP" and r.id.startswith("cpco_td_") and not r.payload.get("locked"))]
    native = RecordStream(records)
    used = {r.id for r in records}
    apply_routing_to_epcb2(
        native,
        RoutingResult(engine_name="p1_via_patterns",
                      tracks=[t.model_dump() for t in new_tracks],
                      vias=[v.model_dump() for v in new_vias]),
    )
    stream.insert_records(index, [(r.header, r.payload) for r in native.records if r.id not in used])
    routing.tracks.extend(new_tracks)
    routing.vias.extend(new_vias)
    return len(new_tracks) + len(new_vias)
