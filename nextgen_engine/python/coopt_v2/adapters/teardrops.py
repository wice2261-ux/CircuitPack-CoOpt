"""Native, reference-linked copper tapers for newly routed straight exits."""

from math import hypot

from shapely import STRtree, LineString, Point, Polygon, box
from shapely.ops import unary_union

from cpco.ir import mm_to_mil
from ..eval.copper import copper_primitives
from ..protocol import ComponentPoseV2, Contractv2
from ..protocol.rules import resolve_effective_rules


def _taper(start, end, land, width):
    """Use the actual exit along the ray, including oblique rectangular lands."""
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    length = hypot(dx, dy)
    if length <= width or land.center.distance(Point(start)) > 0.002:
        return None
    solid = Polygon(land.geometry.exterior) if land.kind == "VIA" else land.geometry
    ray = LineString([start, end])
    contact = solid.intersection(ray)
    if contact.geom_type != "LineString" or contact.is_empty or not solid.covers(Point(start)):
        return None
    reach = contact.length
    half = width / 2
    radius = solid.boundary.distance(land.center)
    if radius <= half * 1.2 or length - reach < half:
        return None
    dx, dy = dx / length, dy / length

    def point(u, v):
        return x + u * dx - v * dy, y + u * dy + v * dx

    nose = min(length, reach + width * 1.5)
    shoulder = min(radius * 0.8, half * 2)
    base = min(reach * 0.7, radius * 0.5)
    shape = Polygon([point(base, shoulder), point(nose, half),
                     point(nose, -half), point(base, -shoulder)])
    return shape if shape.difference(solid.union(ray.buffer(half))).area > 1e-5 else None


def insert_teardrops(stream, index, board, placement, routing, contract=None):
    contract = contract or Contractv2()
    rules = resolve_effective_rules(board, contract)
    # Use the larger native contact/line floor, even for necked-down segments.
    gap = max(board.default_clearance_mm, rules.native_contact_mm, rules.native_track_mm,
              rules.hole_to_copper_clearance_mm or 0, *(n.clearance_mm for n in contract.net_classes)) + 0.005
    edge = max(rules.native_edge_mm, rules.copper_to_edge_mm) + 0.005
    board = board.with_placed_regions(placement)
    regions = board.geometry_regions
    outlines = [r.polygon for r in regions if r.kind == "board_outline"]
    if not outlines and board.board_outline_bbox:
        outlines.append(box(*board.board_outline_bbox.bounds))
    allowed = unary_union(outlines).difference(unary_union(
        [r.polygon for r in regions if r.kind == "cutout"])).buffer(-edge)
    if allowed.is_empty:
        return
    poses = {c.id: ComponentPoseV2.from_component(c) for c in board.components}
    poses.update((p.comp_id, p) for p in placement.poses)
    copper = list(copper_primitives(board, poses, routing, preview_fills=[]))
    lands = [c for c in copper if c.kind in ("PAD", "VIA") and c.net and not c.nonplated]
    centers = STRtree([c.center for c in lands])
    obstacles = [(c.net, c.layers, c.geometry) for c in copper]
    obstacles.extend((c.net if not c.nonplated else "", board.active_copper_layers, c.cavity)
                     for c in copper if c.cavity is not None)
    obstacles.extend(("", board.active_copper_layers, r.polygon) for r in regions if r.kind == "keepout")
    records = list(stream.active_records(index))
    used = {r.id for r in records}
    # The audit inventory invalidates derived copper when poses change.
    # Unrelated source teardrops retained in the stream still block a taper.
    obstacles.extend((r.net, r.layer_ids, r.polygon) for r in regions
                     if r.feature_role == "derived_teardrop" and r.region_id in used)
    tree = STRtree([g for _, _, g in obstacles])
    keepins = {}
    for layer in board.active_copper_layers:
        shapes = [r.polygon for r in regions if r.kind == "route_keepin" and r.applies_to([layer])]
        if shapes:
            keepins[layer] = unary_union(shapes)
    linked = {frozenset(r.payload.get("refs") or []) for r in records if r.kind == "TEARDROP"}
    ticket = max((r.header.get("ticket", 0) for r in stream.records if r.doc_index == index), default=0)
    new, accepted = [], []
    for track in routing.tracks:
        if (track.ownership != "router_generated" or track.locked or track.arc_angle_deg
                or track.mutation_policy == "preserve" or not track.net):
            continue
        a = (track.start_x_mm, track.start_y_mm)
        b = (track.end_x_mm, track.end_y_mm)
        layer, net = track.layer_id, track.net
        for start, end in ((a, b), (b, a)):
            for i in sorted(centers.query(Point(start), predicate="dwithin", distance=0.002)):
                land = lands[i]
                if land.net != net or layer not in land.layers:
                    continue
                ref = land.ref
                if land.endpoint:
                    if not land.endpoint[2]:
                        continue
                    ref = land.endpoint[0] + land.endpoint[2]
                refs = [track.id, ref]
                if frozenset(refs) in linked:
                    continue
                shape = _taper(start, end, land, track.width_mm)
                if shape is None or not allowed.covers(shape):
                    continue
                if layer in keepins and not keepins[layer].covers(shape):
                    continue
                near = tree.query(shape, predicate="dwithin", distance=gap)
                if any(obstacles[j][0] != net and layer in obstacles[j][1] for j in near):
                    continue
                if any(n != net and l == layer and shape.distance(g) <= gap for n, l, g in accepted):
                    continue
                path = [round(mm_to_mil(v), 5) for xy in shape.exterior.coords for v in xy]
                path.insert(2, "L")
                ticket += 1
                uid = f"cpco_td_{ticket}"
                while uid in used:
                    uid += "_"
                used.add(uid)
                new.append((dict(type="TEARDROP", ticket=ticket, id=uid),
                            dict(partitionId="", groupId=0, netName=net, layerId=layer,
                                 locked=False, refs=refs, path=path)))
                accepted.append((net, layer, shape))
                break
    if new:
        stream.insert_records(index, new)
