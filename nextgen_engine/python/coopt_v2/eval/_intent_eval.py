"""Post-placement intent evidence, computed from world geometry, without solver variables."""

from collections import Counter
from itertools import combinations, pairwise, product
from math import hypot, isfinite, sqrt
from types import SimpleNamespace

from shapely import get_parts, get_rings
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from .._geometry import pad_center_world
from ..intent_geometry import direction, facing_vector, pitch_bounds, reflected, sensitive_offset, slots
from ..protocol import (
    Assembly3DCheck, CopperPourIntent, CurrentLoop, DecouplingV2Constraint, DiffPairV2Constraint,
    ElectricalPath, GroundDomain, HeightRegion, ImpedanceTarget, IntentEvaluation, PowerBranch,
    RegionConstraint, ReturnReference, ShieldBoundary, SidePolicy, SpatialRelation,
    SymmetryArray, TestAccess, ThermalRelation, ViaPattern, ZoneHint,
)

_EPS = 1e-8


def evaluation_id(item, index):
    if item.intent_id:
        return item.intent_id
    if isinstance(item, ZoneHint):
        return item.hint_id
    if isinstance(item, DecouplingV2Constraint):
        return f"decoupling:{item.cap_ref}:{item.target_ic}:{item.target_pin}:{item.power_net}"
    if isinstance(item, DiffPairV2Constraint):
        return f"diff_pair:{item.name}"
    return f"{item.kind}:{index}"


def _refs(board):
    return {c.designator: c.id for c in board.components} | {c.id: c.id for c in board.components}


def _result(item, errors, measured, *, kind=None, status=None, reasons=()):
    bad = sorted(ref for ref, error in errors.items() if error > _EPS)
    return IntentEvaluation(
        intent_id=item.intent_id, strength=item.strength, kind=kind or item.kind,
        status=status or ("VIOLATED" if bad else "SATISFIED"),
        target=item.model_dump(mode="json", exclude_none=True), measured=measured,
        residual_mm=max(errors.values(), default=0.) if bad else 0.,
        violated_refs=bad, blocking_reasons=list(reasons),
    )


def _fit_axis(values, coeffs, lo, hi):
    """Minimize maximum absolute residual under pitch bounds.

    For any pitch the midrange is the optimal intercept. The remaining
    peak-to-peak spread is convex, including for partial or irregular grids.
    """
    if not any(coeffs):
        return (min(values)+max(values))/2, 0.

    def span(pitch):
        offsets = [x - a*pitch for x, a in zip(values, coeffs)]
        return min(offsets), max(offsets)

    if not isfinite(hi):
        step = min(b-a for a, b in pairwise(sorted(set(coeffs))))
        hi = max(lo, (max(values)-min(values))/step)
    while hi-lo > 1e-10:
        left, right = lo+(hi-lo)/3, hi-(hi-lo)/3
        if left <= lo or right >= hi:
            break
        a, b = span(left)
        c, d = span(right)
        if b-a <= d-c:
            hi = right
        else:
            lo = left
    pitch = (lo+hi)/2
    return sum(span(pitch))/2, pitch


def _array(item, board, poses, refs):
    if item.pattern == "common_centroid" and item.group_assignments:
        points = {}
        angles = {}
        groups: dict[str, list[tuple[str, float]]] = {}
        for name in item.members:
            ref = refs[name]
            p = poses[ref]
            ox, oy = sensitive_offset(item, name, p.angle_deg, p.layer)
            points[ref] = (p.x_mm + ox, p.y_mm + oy)
            angles[ref] = round(p.angle_deg % 360, 7) % 360
            gname = item.group_assignments.get(name)
            if gname is not None:
                weight = float(item.member_weights.get(name, 1.0))
                groups.setdefault(gname, []).append((ref, weight))
        if len(groups) < 2:
            return _result(
                item, {}, dict(sensitive_centers_mm=points, group_centroids_mm={}),
                status="CONFLICTED", reasons=["insufficient_groups_for_common_centroid"],
            )
        group_centroids: dict[str, tuple[float, float]] = {}
        for gname, gmembers in sorted(groups.items()):
            wsum = sum(w for _, w in gmembers)
            cx = sum(w * points[r][0] for r, w in gmembers) / wsum
            cy = sum(w * points[r][1] for r, w in gmembers) / wsum
            group_centroids[gname] = (cx, cy)
        max_offset = 0.0
        max_linf = 0.0
        max_euclid = 0.0
        bad_groups: set[str] = set()
        limit = item.max_centroid_offset_mm if item.max_centroid_offset_mm is not None else item.tolerance_mm
        for ga, gb in combinations(sorted(group_centroids), 2):
            ax, ay = group_centroids[ga]
            bx, by = group_centroids[gb]
            d_linf = max(abs(ax - bx), abs(ay - by))
            d_euc = hypot(ax - bx, ay - by)
            max_linf = max(max_linf, d_linf)
            max_euclid = max(max_euclid, d_euc)
            max_offset = max(max_offset, d_linf)
            if d_linf > limit + _EPS:
                bad_groups.add(ga)
                bad_groups.add(gb)
        excess = max(0.0, max_offset - limit)
        errors = {}
        if excess > _EPS:
            for gname in bad_groups:
                for ref, _ in groups[gname]:
                    errors[ref] = excess
        common = Counter(angles.values()).most_common(1)[0][0]
        wrong = [i for i, angle in angles.items() if item.orientation_mode == "uniform" and angle != common]
        evidence = dict(
            group_centroids_mm=group_centroids,
            max_centroid_offset_mm=max_offset,
            max_centroid_linf_mm=max_linf,
            max_centroid_euclidean_mm=max_euclid,
            limit_mm=limit,
            residual_mm=excess,
            sensitive_centers_mm=points,
            orientation_consistent=not wrong,
        )
        result = _result(item, errors, evidence)
        if wrong:
            result.status = "VIOLATED"
            result.violated_refs = sorted(set(result.violated_refs).union(wrong))
            result.blocking_reasons.append("orientation_mismatch")
        return result
    layout = slots(item)
    points, angles = {}, {}
    for name, slot in zip(item.members, layout):
        ref = refs[name]
        p = poses[ref]
        x, y = sensitive_offset(item, name, p.angle_deg, p.layer)
        points[ref] = (p.x_mm+x, p.y_mm+y)
        angles[ref] = round((p.angle_deg - 180*reflected(item, slot)) % 360, 7) % 360
    fits, pitch_errors, observed = [], [], {}
    for k, (values, coeffs) in enumerate(zip(zip(*points.values()), zip(*layout))):
        lo, hi = pitch_bounds(item, board, board.board_outline_bbox, k)
        center, pitch = _fit_axis(values, coeffs, lo, hi)
        fits.append((center, pitch))
        if any(coeffs):
            # Report the observed slope even when the best admissible template
            # hits a stop. Tolerance applies to each member, not to the pitch.
            axis = "xy"[k]
            observed[axis] = sum(a*(v-center) for a, v in zip(coeffs, values))/sum(a*a for a in coeffs)
            low = getattr(item, f"min_pitch_{axis}_mm") or lo
            high = getattr(item, f"max_pitch_{axis}_mm") or hi
            pitch_errors.append(max(0., low-pitch, pitch-high))
    (cx, px), (cy, py) = fits
    errors = {ref: max(abs(x-cx-a*px), abs(y-cy-b*py))
              for (ref, (x, y)), (a, b) in zip(points.items(), layout)}
    common = Counter(angles.values()).most_common(1)[0][0]
    wrong = [i for i, angle in angles.items() if item.orientation_mode != "free" and angle != common]
    excess = max(pitch_errors, default=0.)
    evidence = dict(center_mm=(cx, cy), pitch_x_mm=px, pitch_y_mm=py, sensitive_centers_mm=points,
                    observed_pitch_mm=observed, pitch_bound_excess_mm=excess,
                    max_err_mm=max(errors.values()), orientation_consistent=not wrong)
    result = _result(item, {i: max(e-item.tolerance_mm, excess) for i, e in errors.items()}, evidence)
    if wrong:
        result.status = "VIOLATED"
        result.violated_refs = sorted(set(result.violated_refs).union(wrong))
        result.blocking_reasons.append("orientation_mismatch")
    return result


def _norm(dx, dy, metric):
    if "euclidean" in metric:
        return hypot(dx, dy)
    if "linf" in metric:
        return max(abs(dx), abs(dy))
    return abs(dx)+abs(dy)


def _edge_distance(a, b, metric):
    """Exact polygon L1 or Linf distance, including nonrectangular courtyards."""
    if a.intersects(b):
        return 0.
    if a.equals(a.envelope) and b.equals(b.envelope):
        l, d, r, t = a.bounds
        x, y, u, v = b.bounds
        return _norm(max(l-u, x-r, 0), max(d-v, y-t, 0), metric)

    # On a segment the norm is piecewise linear. Test endpoints and
    # breakpoints (dx=0 or dy=0 in L1, dx=+/-dy in Linf) in both directions.
    best = float("inf")
    for source, target in ((a, b), (b, a)):
        segments = [edge for ring in get_rings(get_parts(target)) for edge in pairwise(ring.coords)]
        for ring in get_rings(get_parts(source)):
            for x, y in ring.coords:
                for (u, v), (s, t) in segments:
                    dx, dy, sx, sy = u-x, v-y, s-u, t-v
                    best = min(best, _norm(dx, dy, metric))
                    breaks = ((dx, sx), (dy, sy)) if metric == "l1_edge" else (
                        (dx+dy, sx+sy), (dx-dy, sx-sy))
                    for z, step in breaks:
                        if step and 0 < -z/step < 1:
                            best = min(best, _norm(dx-z/step*sx, dy-z/step*sy, metric))
    return best


def _spatial(item, board, poses, bodies, refs):
    subjects = [refs[i] for i in item.subject_refs]
    objects = [refs[i] for i in item.object_refs]
    parts = {c.id: c for c in board.components}
    xy = {i: (poses[i].x_mm, poses[i].y_mm) for i in subjects + objects}
    axis, sign = direction(item.axis)
    step = item.min_dist_mm if item.min_dist_mm is not None else .1
    limit = item.max_dist_mm if item.max_dist_mm is not None else 2.5
    rel = item.relation
    errors, samples = {}, []

    def record(ids, value, excess):
        samples.append(value)
        for ref in ids:
            errors[ref] = max(errors.get(ref, 0.), excess)

    def locations(i, pin):
        if not pin and not item.metric.startswith("pad_to_pad"):
            return [xy[i]]
        return [(pt.x, pt.y) for pad in parts[i].pads
                if (not pin or pin in (pad.pad_number, pad.pad_id)) and (not item.net or pad.net == item.net)
                for pt in [pad_center_world(pad, poses[i])]]

    if rel == "align":
        # X aligns X coordinates (vertical column), Y aligns Y (horizontal row).
        first = subjects[0]
        for i in subjects[1:]+objects:
            delta = abs(xy[i][axis]-xy[first][axis])
            record([first, i], delta, delta-item.tolerance_mm)
    elif rel == "ordered_path":
        for a, b in pairwise(subjects):
            gap = sign*(xy[b][axis]-xy[a][axis])
            record([a, b], gap, step-gap)
    elif rel in {"inside", "outside"}:
        l, d, r, t = item.region_bbox.bounds
        for i in subjects:
            x, y, u, v = bodies[i].bounds
            error = max(l-x, d-y, u-r, v-t) if rel == "inside" else min(r-x, t-y, u-l, v-d)
            record([i], error, error)
    elif rel in {"between", "opposite_side"} and len(objects) >= 2:
        a, b = objects[:2]
        if not item.axis:
            axis = max(range(2), key=lambda k: abs(xy[a][k]-xy[b][k]))
        x, y = xy[a][axis], xy[b][axis]
        for i in subjects:
            z = xy[i][axis]
            if rel == "between":
                error = max(min(x, y)-z, z-max(x, y))
            else:
                error = step+(z-x)*(1 if y > x else -1) if x != y else max(step, .001)
            record([i, a, b], (x, z, y), error)
    else:
        for i, j in product(subjects, objects):
            if rel in {"near", "separate"}:
                if item.metric.endswith("_edge") and not (item.subject_pin or item.object_pin):
                    value = _edge_distance(bodies[i], bodies[j], item.metric)
                else:
                    pairs = product(locations(i, item.subject_pin), locations(j, item.object_pin))
                    value = min((_norm(x-u, y-v, item.metric) for (x, y), (u, v) in pairs), default=None)
                    if value is None:
                        return _result(item, {}, {}, status="UNVERIFIED", reasons=["missing_pad"])
                record([i, j], value, value-limit if rel == "near" else step-value)
            elif rel == "face_towards":
                u, v = facing_vector(parts[i], poses[i].angle_deg, poses[i].layer)
                dx, dy = xy[j][0]-xy[i][0], xy[j][1]-xy[i][1]
                projection = u*dx+v*dy
                record([i, j], projection, max(abs(v*dx-u*dy), 1e-7)-projection)
            else:
                gap = sign*(xy[i][axis]-xy[j][axis])*(-1 if rel == "opposite_side" else 1)
                record([i, j], gap, step-gap)
    if not samples:
        return _result(item, {}, {}, status="UNVERIFIED", reasons=["missing_operand"])
    measured = dict(samples_mm=samples)
    if rel in {"near", "separate"}:
        measured.update(metric=item.metric, distance_mm=(max if rel == "near" else min)(samples))
    return _result(item, errors, measured)


def _region_scope(item, poses, bodies, refs):
    owner = None
    if item.scope == "component_bound":
        owner = refs[item.owner_ref]
        x, y, u, v = bodies[owner].bounds
        m = item.margin_mm
        shape = box(x-m, y-m, u+m, v+m)
    else:
        shape = Polygon(item.polygon_mm) if item.polygon_mm else box(*item.bbox.bounds)
    targets = {refs[r] for r in item.target_refs} if item.target_refs else set(poses)
    targets -= {owner, *(refs[r] for r in item.except_refs)}
    ids = {i for i in targets if 12 in item.layer_ids or (1 if poses[i].layer == "TOP" else 2) in item.layer_ids}
    return shape, ids, owner


def _region(item, poses, bodies, refs, copper=None):
    region, targets, _ = _region_scope(item, poses, bodies, refs)
    kinds = set(map(str.upper, item.prohibit_types))
    areas, errors = {}, {}

    def check(key, shape):
        if item.mode == "keepout":
            if not shape.intersects(region):
                return
            outside = shape.intersection(region)
        else:
            if region.covers(shape):
                return
            outside = shape.difference(region)
        areas[key] = outside.area
        # Area-equivalent side length retains millimetre units for arbitrary
        # polygons. For rectangles report the actual axial penetration/excess.
        residual = sqrt(outside.area)
        if shape.equals(shape.envelope) and region.equals(region.envelope):
            x, y, u, v = shape.bounds
            l, b, r, t = region.bounds
            residual = (min(u-l, r-x, v-b, t-y) if item.mode == "keepout"
                        else max(l-x, b-y, u-r, v-t))
        errors[key] = max(residual, 1e-7)

    if "COMPONENT" in kinds:
        for i in sorted(targets):
            check(i, bodies[i])
    if copper is not None and kinds - {"COMPONENT"}:
        for obj in copper:
            if obj.kind == "PAD" or not (12 in item.layer_ids or set(obj.layers).intersection(item.layer_ids)):
                continue
            if obj.kind in kinds or (obj.kind == "COPPER" and "POUR" in kinds):
                check(obj.ref, obj.geometry)
    return _result(item, errors, dict(violation_area_mm2=sum(areas.values()), area_by_ref_mm2=areas))


def _is_tht(comp) -> bool:
    return any(p.is_through_hole or p.hole_mm > 0 or p.layer_id == 11 for p in comp.pads)


def _current_loop(item: CurrentLoop, board, poses, refs, routing):
    parts = {c.id: c for c in board.components}
    pts = []
    cids = []
    nets = set()
    for ep in item.endpoints:
        cid = refs[ep.comp_ref]
        cids.append(cid)
        if ep.net:
            nets.add(ep.net)
        comp = parts[cid]
        pads = [p for p in comp.pads if (not ep.pin or ep.pin in (p.pad_number, p.pad_id))
                and (not ep.net or p.net == ep.net)]
        if pads:
            pt = pad_center_world(pads[0], poses[cid])
            pts.append((pt.x, pt.y))
        else:
            pts.append((poses[cid].x_mm, poses[cid].y_mm))
    loop_l1 = sum(abs(pts[(i + 1) % len(pts)][0] - pts[i][0]) + abs(pts[(i + 1) % len(pts)][1] - pts[i][1])
                  for i in range(len(pts)))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    same_side = len({poses[cid].layer for cid in cids}) == 1
    via_count = sum(1 for v in routing.vias if v.net in nets) if (routing is not None and nets) else None
    errors = {}
    reasons = []
    if item.max_loop_l1_mm is not None and loop_l1 > item.max_loop_l1_mm + _EPS:
        reasons.append("loop_l1_exceeded")
        for cid in cids:
            errors[cid] = max(errors.get(cid, 0.0), loop_l1 - item.max_loop_l1_mm)
    if item.max_span_x_mm is not None and span_x > item.max_span_x_mm + _EPS:
        reasons.append("loop_span_x_exceeded")
        for cid in cids:
            errors[cid] = max(errors.get(cid, 0.0), span_x - item.max_span_x_mm)
    if item.max_span_y_mm is not None and span_y > item.max_span_y_mm + _EPS:
        reasons.append("loop_span_y_exceeded")
        for cid in cids:
            errors[cid] = max(errors.get(cid, 0.0), span_y - item.max_span_y_mm)
    if item.prefer_same_side and not same_side:
        reasons.append("loop_split_sides")
        for cid in cids:
            errors[cid] = max(errors.get(cid, 0.0), 1e-6)
    if item.max_vias is not None and via_count is not None and via_count > item.max_vias:
        reasons.append("loop_max_vias_exceeded")
        for cid in cids:
            errors[cid] = max(errors.get(cid, 0.0), float(via_count - item.max_vias))
    measured = dict(loop_l1_mm=loop_l1, span_x_mm=span_x, span_y_mm=span_y, same_side=same_side,
                    via_count=via_count)
    return _result(item, errors, measured, reasons=reasons)


def _electrical_path(item: ElectricalPath, poses, refs):
    stages = [refs[r] for r in item.stages]
    axis_idx, sign = direction(item.axis) if item.axis else (None, 1)
    gaps = []
    errors = {}
    reasons = []
    for a, b in pairwise(stages):
        pa, pb = poses[a], poses[b]
        gap = abs(pb.x_mm - pa.x_mm) + abs(pb.y_mm - pa.y_mm)
        gaps.append(gap)
        if axis_idx is not None:
            coord_a = (pa.x_mm, pa.y_mm)[axis_idx]
            coord_b = (pb.x_mm, pb.y_mm)[axis_idx]
            if sign * (coord_b - coord_a) < 0.1 - 1e-6:
                reasons.append("stage_order_violated")
                deficit = 0.1 - sign * (coord_b - coord_a)
                errors[a] = max(errors.get(a, 0.0), deficit)
                errors[b] = max(errors.get(b, 0.0), deficit)
        if item.max_stage_gap_mm is not None and gap > item.max_stage_gap_mm + _EPS:
            reasons.append("stage_gap_exceeded")
            errors[a] = max(errors.get(a, 0.0), gap - item.max_stage_gap_mm)
            errors[b] = max(errors.get(b, 0.0), gap - item.max_stage_gap_mm)
    total = sum(gaps)
    if item.max_total_l1_mm is not None and total > item.max_total_l1_mm + _EPS:
        reasons.append("total_path_l1_exceeded")
        for cid in stages:
            errors[cid] = max(errors.get(cid, 0.0), total - item.max_total_l1_mm)
    return _result(item, errors, dict(stage_gaps_mm=gaps, total_l1_mm=total),
                   reasons=list(dict.fromkeys(reasons)))


def _power_branch(item: PowerBranch, routing):
    if routing is None:
        return _result(item, {}, {}, status="UNVERIFIED", reasons=["missing_routing"])
    tracks = [t for t in routing.tracks if t.net == item.net]
    vias = [v for v in routing.vias if v.net == item.net]
    if not tracks:
        return _result(item, {}, dict(track_count=0, via_count=len(vias)),
                       status="UNVERIFIED", reasons=["net_unrouted"])
    widths = [t.width_mm for t in tracks]
    min_w, max_w = min(widths), max(widths)
    layers = sorted({t.layer_id for t in tracks})
    reasons = []
    residual = 0.0
    floor_w = item.neck_down_width_mm or item.branch_width_mm or item.trunk_width_mm
    if floor_w is not None and min_w + _EPS < floor_w:
        reasons.append("track_below_min_width")
        residual = max(residual, floor_w - min_w)
    if item.trunk_width_mm is not None and item.neck_down_width_mm is None and min_w + _EPS < item.trunk_width_mm:
        reasons.append("trunk_width_not_met")
        residual = max(residual, item.trunk_width_mm - min_w)
    if len(layers) > 1 and len(vias) < item.min_vias_per_transition:
        reasons.append("insufficient_transition_vias")
        residual = max(residual, float(item.min_vias_per_transition - len(vias)))
    measured = dict(min_width_mm=min_w, max_width_mm=max_w, track_count=len(tracks),
                    via_count=len(vias), layers=layers)
    res = _result(item, {item.net: residual} if reasons else {}, measured,
                  status="VIOLATED" if reasons else "SATISFIED", reasons=reasons)
    return res


def _return_reference(item: ReturnReference, board, copper, routing):
    if routing is None:
        return _result(item, {}, {}, status="UNVERIFIED", reasons=["missing_routing"])
    ref_layers = set(item.reference_layer_ids) if item.reference_layer_ids else set(board.active_copper_layers)
    ref_polys = []
    if copper is not None:
        ref_polys.extend(
            obj.geometry for obj in copper
            if obj.kind == "COPPER" and obj.net == item.reference_net and set(obj.layers).intersection(ref_layers)
        )
    for region in board.geometry_regions:
        if (region.kind == "copper_zone" and region.net == item.reference_net and region.is_filled
                and (not region.layer_ids or 12 in region.layer_ids or set(region.layer_ids).intersection(ref_layers))):
            ref_polys.append(region.polygon)
    solid_plane = any(board.plane_layer_nets.get(l) == item.reference_net for l in ref_layers)
    has_plane_evidence = bool(ref_polys) or solid_plane
    ref_union = unary_union(ref_polys) if ref_polys else None

    sig_tracks = [t for t in routing.tracks if t.net in item.signal_nets]
    split_crossing = 0.0
    for t in sig_tracks:
        if ref_union is None:
            continue
        seg = LineString([(t.start_x_mm, t.start_y_mm), (t.end_x_mm, t.end_y_mm)])
        outside = seg.difference(ref_union)
        split_crossing += outside.length

    sig_vias = [v for v in routing.vias if v.net in item.signal_nets]
    ref_vias = [v for v in routing.vias if v.net == item.reference_net]
    max_ret_dist = 0.0
    missing_return = False
    bad_vias = []
    if item.require_return_via and sig_vias:
        for sv in sig_vias:
            if not ref_vias:
                missing_return = True
                max_ret_dist = float("inf")
                bad_vias.append(sv.id)
                continue
            d = min(hypot(sv.x_mm - rv.x_mm, sv.y_mm - rv.y_mm) for rv in ref_vias)
            max_ret_dist = max(max_ret_dist, d)
            if d > item.max_return_via_dist_mm + _EPS:
                bad_vias.append(sv.id)

    reasons = []
    residual = 0.0
    if has_plane_evidence and ref_union is not None and split_crossing > item.max_split_crossing_mm + _EPS:
        reasons.append("split_plane_crossing")
        residual = max(residual, split_crossing - item.max_split_crossing_mm)
    if bad_vias:
        reasons.append("missing_return_via" if missing_return else "return_via_too_far")
        residual = max(residual, item.max_return_via_dist_mm if missing_return else (max_ret_dist - item.max_return_via_dist_mm))
    measured = dict(
        split_crossing_mm=split_crossing if ref_union is not None else (0.0 if solid_plane else None),
        max_return_via_dist_mm=None if max_ret_dist == float("inf") else max_ret_dist,
        signal_via_count=len(sig_vias),
        reference_via_count=len(ref_vias),
        has_plane_evidence=has_plane_evidence,
    )
    if reasons:
        res = _result(item, {v: residual for v in (bad_vias or item.signal_nets)}, measured,
                      status="VIOLATED", reasons=reasons)
        res.residual_mm = residual
        return res
    if not has_plane_evidence:
        return _result(item, {}, measured, status="UNVERIFIED", reasons=["missing_reference_plane"])
    return _result(item, {}, measured, status="SATISFIED")


def _copper_pour_intent(item: CopperPourIntent, board, copper):
    if item.polygon_mm and len(item.polygon_mm) >= 3:
        target = Polygon(item.polygon_mm)
    elif item.bbox is not None:
        target = box(*item.bbox.bounds)
    elif board.board_outline_bbox is not None:
        target = box(*board.board_outline_bbox.bounds)
    else:
        return _result(item, {}, {}, status="UNVERIFIED", reasons=["missing_region"])
    fills = []
    if copper is not None:
        fills.extend(obj.geometry for obj in copper
                     if obj.kind == "COPPER" and obj.net == item.net
                     and (12 in item.layer_ids or set(obj.layers).intersection(item.layer_ids)))
    for region in board.geometry_regions:
        if (region.kind == "copper_zone" and region.net == item.net and region.is_filled
                and (12 in item.layer_ids or not region.layer_ids
                     or set(region.layer_ids).intersection(item.layer_ids))):
            fills.append(region.polygon)
    if not fills:
        res = _result(item, {}, dict(covered_area_mm2=0.0, target_area_mm2=target.area),
                      status="UNVERIFIED", reasons=["no_filled_copper"])
        res.evidence_level = "UNFILLED_BOUNDARY"
        return res
    covered = unary_union(fills).intersection(target).area
    measured = dict(covered_area_mm2=covered, target_area_mm2=target.area)
    if item.min_area_mm2 is not None and covered + 1e-6 < item.min_area_mm2:
        res = _result(item, {item.net: item.min_area_mm2 - covered}, measured,
                      status="VIOLATED", reasons=["pour_area_below_min"])
        return res
    return _result(item, {}, measured, status="SATISFIED")


def _intent_region_shape(board, poses, bodies, refs, target_refs, bbox, polygon_mm, *, pad_mm=0.0):
    if polygon_mm and len(polygon_mm) >= 3:
        shape = Polygon(polygon_mm)
    elif bbox is not None:
        shape = box(*bbox.bounds)
    elif target_refs:
        polys = [bodies[refs[r]] for r in target_refs if r in refs and refs[r] in bodies]
        shape = unary_union(polys) if polys else Polygon()
    else:
        shape = Polygon()
    if pad_mm > 0 and not shape.is_empty:
        shape = shape.buffer(pad_mm)
    return shape


def _via_pattern(item: ViaPattern, board, poses, bodies, refs, routing):
    if routing is None:
        return _result(item, {}, {}, status="UNVERIFIED", reasons=["missing_routing"])
    shape = _intent_region_shape(board, poses, bodies, refs, item.target_refs, item.bbox, item.polygon_mm,
                                 pad_mm=item.max_dist_mm if item.target_refs else 0.0)
    vias = [v for v in routing.vias if v.net == item.net]
    if not shape.is_empty:
        matched = [v for v in vias if shape.distance(Point(v.x_mm, v.y_mm)) <= item.max_dist_mm + _EPS]
    else:
        matched = vias
    measured = dict(observed_count=len(matched), min_vias=item.min_vias, pitch_mm=item.pitch_mm)
    if len(matched) < item.min_vias:
        res = _result(item, {item.net: float(item.min_vias - len(matched))}, measured,
                      status="VIOLATED", reasons=["insufficient_vias"])
        return res
    return _result(item, {}, measured, status="SATISFIED")


def _shield_boundary(item: ShieldBoundary, board, poses, bodies, refs, routing):
    if routing is None:
        return _result(item, {}, {}, status="UNVERIFIED", reasons=["missing_routing"])
    shape = _intent_region_shape(board, poses, bodies, refs, item.owner_refs, item.bbox, item.polygon_mm)
    if shape.is_empty:
        return _result(item, {}, {}, status="UNVERIFIED", reasons=["missing_shield_boundary"])
    perimeter = shape.boundary
    reach = max(item.margin_mm + 1.0, item.via_pitch_mm)
    fence = [v for v in routing.vias if v.net == item.ground_net
             and perimeter.distance(Point(v.x_mm, v.y_mm)) <= reach + _EPS]
    guards = [t for t in routing.tracks if t.net == item.ground_net
              and perimeter.distance(LineString([(t.start_x_mm, t.start_y_mm), (t.end_x_mm, t.end_y_mm)])) <= reach + _EPS]
    expected_min = max(1, int(perimeter.length / max(item.via_pitch_mm * 1.5, 1.0)))
    measured = dict(fence_via_count=len(fence), expected_min_vias=expected_min,
                    guard_trace_count=len(guards), perimeter_mm=perimeter.length)
    if len(fence) < expected_min:
        return _result(item, {item.ground_net: float(expected_min - len(fence))}, measured,
                       status="VIOLATED", reasons=["insufficient_shield_vias"])
    return _result(item, {}, measured, status="SATISFIED")


def _ground_domain(item: GroundDomain, board, poses, bodies, refs, contract):
    members = [refs[r] for r in item.member_refs]
    errors = {}
    reasons = []
    if item.tie_ref and item.tie_ref not in refs:
        return _result(item, {}, {}, status="UNVERIFIED", reasons=[f"missing_tie_ref:{item.tie_ref}"])
    if item.bbox is not None:
        l, b, r, t = item.bbox.bounds
        for cid in members:
            x, y, u, v = bodies[cid].bounds
            excess = max(l - x, b - y, u - r, v - t)
            if excess > _EPS:
                reasons.append("member_outside_domain_bbox")
                errors[cid] = max(errors.get(cid, 0.0), excess)
    if item.isolated_from_domains and contract is not None:
        tie = refs.get(item.tie_ref) if item.tie_ref else None
        min_gap = float("inf")
        for other in contract.ground_domains:
            if other is item or other.domain_name not in item.isolated_from_domains:
                continue
            other_tie = refs.get(other.tie_ref) if other.tie_ref else None
            for m in members:
                if m == tie:
                    continue
                for o in (refs[r] for r in other.member_refs if r in refs):
                    if o == m or o == tie or o == other_tie:
                        continue
                    gap = _edge_distance(bodies[m], bodies[o], "linf_edge")
                    min_gap = min(min_gap, gap)
                    if gap + _EPS < item.min_separation_mm:
                        reasons.append("domain_isolation_violated")
                        deficit = item.min_separation_mm - gap
                        errors[m] = max(errors.get(m, 0.0), deficit)
                        errors[o] = max(errors.get(o, 0.0), deficit)
        measured = dict(min_domain_separation_mm=None if min_gap == float("inf") else min_gap)
    else:
        measured = dict(member_count=len(members))
    return _result(item, errors, measured, reasons=list(dict.fromkeys(reasons)))


def _thermal_relation(item: ThermalRelation, board, poses, bodies, refs, routing):
    sources = [refs[r] for r in item.heat_source_refs]
    sensitives = [refs[r] for r in item.sensitive_refs]
    errors = {}
    reasons = []
    min_sep = None
    if item.min_separation_mm is not None and sensitives:
        min_sep = float("inf")
        for h, s in product(sources, sensitives):
            if h == s:
                continue
            gap = _edge_distance(bodies[h], bodies[s], "linf_edge")
            min_sep = min(min_sep, gap)
            if gap + _EPS < item.min_separation_mm:
                reasons.append("thermal_separation_violated")
                deficit = item.min_separation_mm - gap
                errors[h] = max(errors.get(h, 0.0), deficit)
                errors[s] = max(errors.get(s, 0.0), deficit)
        if min_sep == float("inf"):
            min_sep = None
    if item.thermal_zone_bbox is not None:
        l, b, r, t = item.thermal_zone_bbox.bounds
        for h in sources:
            x, y, u, v = bodies[h].bounds
            excess = max(l - x, b - y, u - r, v - t)
            if excess > _EPS:
                reasons.append("heat_source_outside_thermal_zone")
                errors[h] = max(errors.get(h, 0.0), excess)
    via_counts = {}
    if item.min_thermal_vias is not None:
        if routing is None:
            res = _result(item, errors, dict(min_separation_mm=min_sep),
                          status="UNVERIFIED", reasons=[*reasons, "missing_routing"])
            res.evidence_level = "GEOMETRY_ONLY_NOT_P2_THERMAL"
            return res
        for h in sources:
            zone = box(*item.thermal_zone_bbox.bounds) if item.thermal_zone_bbox else bodies[h].buffer(0.8)
            count = sum(1 for v in routing.vias
                        if (not item.thermal_net or v.net == item.thermal_net)
                        and zone.buffer(0.2).covers(Point(v.x_mm, v.y_mm)))
            via_counts[h] = count
            if count < item.min_thermal_vias:
                reasons.append("insufficient_thermal_vias")
                errors[h] = max(errors.get(h, 0.0), float(item.min_thermal_vias - count))
    res = _result(item, errors, dict(min_separation_mm=min_sep, thermal_via_counts=via_counts),
                  reasons=list(dict.fromkeys(reasons)))
    res.evidence_level = "GEOMETRY_ONLY_NOT_P2_THERMAL"
    return res


def _height_region(item: HeightRegion, board, poses, bodies, refs):
    shape = Polygon(item.polygon_mm) if item.polygon_mm else box(*item.bbox.bounds)
    exempt = {refs[r] for r in item.except_refs if r in refs}
    errors = {}
    missing = []
    heights = {}
    for comp in board.components:
        cid = comp.id
        if cid in exempt or poses[cid].layer != item.layer:
            continue
        if not bodies[cid].intersects(shape):
            continue
        h = item.component_heights_mm.get(cid)
        if h is None:
            h = item.component_heights_mm.get(comp.designator)
        if h is None:
            h = comp.body_height_mm
        if h is None:
            missing.append(f"missing_component_height:{comp.designator or cid}")
            continue
        heights[cid] = h
        if h > item.max_height_mm + _EPS:
            errors[cid] = h - item.max_height_mm
    measured = dict(max_height_mm=item.max_height_mm, observed_heights_mm=heights)
    if errors:
        reasons = ["height_limit_exceeded", *missing]
        return _result(item, errors, measured, status="VIOLATED", reasons=reasons)
    if missing:
        return _result(item, {}, measured, status="UNVERIFIED", reasons=missing)
    return _result(item, {}, measured, status="SATISFIED")


def _side_policy(item: SidePolicy, board, poses, bodies, refs):
    parts = {c.id: c for c in board.components}
    dynamic = {"TOP", "BOTTOM"} <= set(item.allowed_layers)
    if dynamic and len(item.comp_refs) > 15:
        return _result(item, {}, dict(count=len(item.comp_refs), cap=15),
                       status="CONFLICTED", reasons=["side_policy_cap_exceeded"])
    errors = {}
    reasons = []
    layers_by_ref = {}
    cids = [refs[r] for r in item.comp_refs]
    for cid in cids:
        layers_by_ref[cid] = poses[cid].layer
        if _is_tht(parts[cid]):
            reasons.append("tht_component_in_side_policy")
            errors[cid] = max(errors.get(cid, 0.0), 1e-6)
        if poses[cid].layer not in item.allowed_layers:
            reasons.append("layer_not_allowed")
            errors[cid] = max(errors.get(cid, 0.0), 1e-6)
        # Verify no overlap against THT components on either side
        for other_id, other_comp in parts.items():
            if other_id == cid or not _is_tht(other_comp):
                continue
            if bodies[cid].intersection(bodies[other_id]).area > 1e-4:
                reasons.append("tht_dual_side_overlap")
                errors[cid] = max(errors.get(cid, 0.0), 1e-6)
    for other_ref in item.require_same_side_with:
        other_id = refs[other_ref]
        layers_by_ref[other_id] = poses[other_id].layer
        for cid in cids:
            if poses[cid].layer != poses[other_id].layer:
                reasons.append("same_side_mismatch")
                errors[cid] = max(errors.get(cid, 0.0), 1e-6)
    return _result(item, errors, dict(layers_by_ref=layers_by_ref, bottom_count=sum(
        1 for cid in cids if poses[cid].layer == "BOTTOM")),
        reasons=list(dict.fromkeys(reasons)))


def _impedance_target(item: ImpedanceTarget, board, contract, routing):
    from ..plugins.impedance import ImpedancePlugin

    spec: dict = {
        "name": item.intent_id or item.diff_pair_name or item.net or f"{item.positive_net}/{item.negative_net}",
        "mode": item.mode,
        "target_ohm": item.target_ohm,
        "tolerance_pct": item.tolerance_pct,
    }
    if item.mode == "single_ended":
        spec["net"] = item.net
    else:
        pos_net = item.positive_net
        neg_net = item.negative_net
        matched_pair = None
        if contract is not None:
            for dp in contract.diff_pairs:
                if (item.diff_pair_name and dp.name == item.diff_pair_name) or (
                    pos_net and neg_net and dp.positive_net == pos_net and dp.negative_net == neg_net
                ):
                    matched_pair = dp
                    break
        if matched_pair is not None:
            pos_net = pos_net or matched_pair.positive_net
            neg_net = neg_net or matched_pair.negative_net
            spec["gap_mm"] = matched_pair.gap_mm
            spec["width_mm"] = matched_pair.width_mm
        elif item.diff_pair_name and not (pos_net and neg_net):
            for dp in board.diff_pairs:
                if dp.name == item.diff_pair_name:
                    pos_net = dp.positive_net
                    neg_net = dp.negative_net
                    break
        if not (pos_net and neg_net):
            return IntentEvaluation(
                intent_id=item.intent_id,
                strength=item.strength,
                kind=item.kind,
                status="UNVERIFIED",
                target=item.model_dump(mode="json", exclude_none=True),
                measured={},
                blocking_reasons=[f"unresolved_diff_pair:{item.diff_pair_name}"],
                evidence_level="UNVERIFIED",
            )
        spec["positive_net"] = pos_net
        spec["negative_net"] = neg_net
        if item.max_delay_skew_ps is not None:
            spec["max_skew_ps"] = item.max_delay_skew_ps

    eff_routing = routing
    if item.layer_ids:
        layer_set = set(item.layer_ids)
        src_tracks = routing.tracks if routing is not None else board.tracks
        src_vias = routing.vias if routing is not None else board.vias
        eff_routing = SimpleNamespace(
            tracks=[t for t in src_tracks if t.layer_id in layer_set],
            vias=list(src_vias),
        )

    plugin_res = ImpedancePlugin().analyze(
        board,
        contract=contract,
        placement=None,
        routing=eff_routing,
        targets=[spec],
        confirmed_stackup=contract.confirmed_stackup if contract is not None else None,
    )
    if plugin_res.evidence_level == "UNVERIFIED" or not plugin_res.items:
        return IntentEvaluation(
            intent_id=item.intent_id,
            strength=item.strength,
            kind=item.kind,
            status="UNVERIFIED",
            target=item.model_dump(mode="json", exclude_none=True),
            measured={
                "stackup_confirmed": bool(plugin_res.metrics.get("stackup_confirmed")),
                "unknowns": list(plugin_res.unknowns),
                "assumptions": list(plugin_res.assumptions),
            },
            blocking_reasons=list(plugin_res.unknowns) or ["unverified_impedance"],
            evidence_level="UNVERIFIED",
        )
    entry = dict(plugin_res.items[0])
    if entry.get("passed") is None:
        return IntentEvaluation(
            intent_id=item.intent_id,
            strength=item.strength,
            kind=item.kind,
            status="UNVERIFIED",
            target=item.model_dump(mode="json", exclude_none=True),
            measured=entry,
            blocking_reasons=list(plugin_res.unknowns) or ["missing_routed_copper"],
            evidence_level="UNVERIFIED",
        )

    passed = bool(entry.get("passed"))
    reasons: list[str] = []
    tol_ohm = item.target_ohm * (item.tolerance_pct / 100.0)
    if item.mode == "differential":
        z_meas = entry.get("z_diff_ohm")
        if z_meas is not None and abs(z_meas - item.target_ohm) > tol_ohm + _EPS:
            reasons.append("impedance_out_of_tolerance")
        if (
            item.max_delay_skew_ps is not None
            and entry.get("delay_skew_ps") is not None
            and entry["delay_skew_ps"] > item.max_delay_skew_ps + _EPS
        ):
            reasons.append("delay_skew_exceeded")
        delay_vals = [
            v for v in (entry.get("total_delay_pos_ps"), entry.get("total_delay_neg_ps")) if v is not None
        ]
        max_delay = max(delay_vals) if delay_vals else None
        bad_refs = [spec["positive_net"], spec["negative_net"]]
    else:
        z_meas = entry.get("z0_ohm")
        if z_meas is not None and abs(z_meas - item.target_ohm) > tol_ohm + _EPS:
            reasons.append("impedance_out_of_tolerance")
        max_delay = entry.get("total_delay_ps")
        bad_refs = [spec["net"]]

    if item.max_delay_ps is not None and max_delay is not None and max_delay > item.max_delay_ps + _EPS:
        passed = False
        reasons.append("delay_exceeded")
    if not passed and not reasons:
        reasons.append("impedance_target_violated")

    entry["assumptions"] = list(plugin_res.assumptions)
    entry["unknowns"] = list(plugin_res.unknowns)
    return IntentEvaluation(
        intent_id=item.intent_id,
        strength=item.strength,
        kind=item.kind,
        status="SATISFIED" if passed else "VIOLATED",
        target=item.model_dump(mode="json", exclude_none=True),
        measured=entry,
        residual_mm=0.0 if passed else None,
        violated_refs=[] if passed else bad_refs,
        blocking_reasons=list(dict.fromkeys(reasons)),
        evidence_level=plugin_res.evidence_level,
    )


def _pad_physical_sides(pad, comp_layer: str) -> set[str]:
    if (
        pad.is_through_hole
        or pad.layer_id == 11
        or 11 in pad.layer_ids
        or (1 in pad.layer_ids and 2 in pad.layer_ids)
    ):
        return {"TOP", "BOTTOM"}
    sides: set[str] = set()
    layer_ids = [pad.layer_id, *pad.layer_ids]
    for lid in layer_ids:
        if lid == 1:
            sides.add("TOP" if comp_layer == "TOP" else "BOTTOM")
        elif lid == 2:
            sides.add("BOTTOM" if comp_layer == "TOP" else "TOP")
    return sides


def _is_testpoint_component(comp) -> bool:
    des = (comp.designator or "").upper()
    if des.startswith("TP"):
        return True
    tags = {t.lower() for t in comp.tags}
    if "testpoint" in tags or "test_point" in tags:
        return True
    text = f"{comp.package} {comp.description} {comp.symbol_title}".lower()
    return "testpoint" in text or "test point" in text


def _test_access(item: TestAccess, board, poses, bodies, refs, routing):
    allowed_sides = {"TOP", "BOTTOM"} if item.probe_side == "ANY" else {item.probe_side}
    vias = list(routing.vias) if routing is not None else list(board.vias)
    bodies_by_side = {
        "TOP": [(cid, poly) for cid, poly in bodies.items() if poses[cid].layer == "TOP"],
        "BOTTOM": [(cid, poly) for cid, poly in bodies.items() if poses[cid].layer == "BOTTOM"],
    }

    def _is_unshadowed(x: float, y: float, candidate_sides: set[str], owner_id: str | None) -> list[str]:
        pt = Point(x, y)
        clear_sides: list[str] = []
        for side in sorted(candidate_sides & allowed_sides):
            blocked = False
            for other_id, poly in bodies_by_side[side]:
                if owner_id is not None and other_id == owner_id:
                    continue
                if item.probe_keepout_radius_mm > 0:
                    if poly.distance(pt) < item.probe_keepout_radius_mm - _EPS:
                        blocked = True
                        break
                elif poly.intersects(pt):
                    blocked = True
                    break
            if not blocked:
                clear_sides.append(side)
        return clear_sides

    candidates_by_net: dict[str, list[dict]] = {net: [] for net in item.target_nets}
    shadowed_nets: set[str] = set()
    target_set = set(item.target_nets)

    for comp in board.components:
        cid = comp.id
        pose = poses[cid]
        is_tp = _is_testpoint_component(comp)
        for pad in comp.pads:
            if pad.net not in target_set:
                continue
            sides = _pad_physical_sides(pad, pose.layer)
            if not (sides & allowed_sides):
                continue
            diam = min(pad.width_mm, pad.height_mm)
            if diam + _EPS < item.min_pad_diameter_mm:
                continue
            pt = pad_center_world(pad, pose)
            clear_sides = _is_unshadowed(pt.x, pt.y, sides, cid)
            if not clear_sides:
                shadowed_nets.add(pad.net)
                continue
            candidates_by_net[pad.net].append({
                "kind": "testpoint" if is_tp else "pad",
                "rank": 0 if is_tp else 2,
                "ref": f"{comp.designator or cid}.{pad.pad_number or pad.pad_id}",
                "x_mm": float(pt.x),
                "y_mm": float(pt.y),
                "diameter_mm": float(diam),
                "sides": clear_sides,
            })

    for via in vias:
        if via.net not in target_set:
            continue
        vtype = (via.via_type or "").upper()
        if "NPTH" in vtype or "NON_PLATED" in vtype or "NON-PLATED" in vtype:
            continue
        if via.diameter_mm + _EPS < item.min_pad_diameter_mm:
            continue
        if via.layer_ids:
            vsides: set[str] = set()
            if 1 in via.layer_ids or 11 in via.layer_ids:
                vsides.add("TOP")
            if 2 in via.layer_ids or 11 in via.layer_ids:
                vsides.add("BOTTOM")
        else:
            vsides = {"TOP", "BOTTOM"}
        if not (vsides & allowed_sides):
            continue
        clear_sides = _is_unshadowed(via.x_mm, via.y_mm, vsides, None)
        if not clear_sides:
            shadowed_nets.add(via.net)
            continue
        candidates_by_net[via.net].append({
            "kind": "via",
            "rank": 1,
            "ref": via.id,
            "x_mm": float(via.x_mm),
            "y_mm": float(via.y_mm),
            "diameter_mm": float(via.diameter_mm),
            "sides": clear_sides,
        })

    for net in candidates_by_net:
        candidates_by_net[net].sort(
            key=lambda c: (c["rank"], -c["diameter_mm"], c["ref"], c["x_mm"], c["y_mm"])
        )

    missing_nets = sorted(net for net in item.target_nets if not candidates_by_net[net])
    available_nets = sorted(
        (net for net in item.target_nets if candidates_by_net[net]),
        key=lambda n: (len(candidates_by_net[n]), n),
    )

    def _pitch_ok(cand_a: dict, cand_b: dict) -> bool:
        return hypot(cand_a["x_mm"] - cand_b["x_mm"], cand_a["y_mm"] - cand_b["y_mm"]) >= item.min_probe_pitch_mm - _EPS

    selected: dict[str, dict] = {}
    greedy_conflict = False
    for net in available_nets:
        chosen = None
        for cand in candidates_by_net[net]:
            if all(_pitch_ok(cand, prev) for prev in selected.values()):
                chosen = cand
                break
        if chosen is None:
            greedy_conflict = True
            chosen = candidates_by_net[net][0]
        selected[net] = chosen

    if greedy_conflict and len(available_nets) <= 20:
        nodes = [0]
        bt_sel: dict[str, dict] = {}

        def _backtrack(idx: int) -> bool:
            if idx == len(available_nets):
                return True
            if nodes[0] >= 500:
                return False
            nodes[0] += 1
            net = available_nets[idx]
            for cand in candidates_by_net[net]:
                if all(_pitch_ok(cand, prev) for prev in bt_sel.values()):
                    bt_sel[net] = cand
                    if _backtrack(idx + 1):
                        return True
                    bt_sel.pop(net, None)
            return False

        if _backtrack(0):
            selected = bt_sel

    pitch_violations: list[dict] = []
    max_pitch_deficit = 0.0
    sel_nets = sorted(selected)
    for net_a, net_b in combinations(sel_nets, 2):
        pa, pb = selected[net_a], selected[net_b]
        dist = hypot(pa["x_mm"] - pb["x_mm"], pa["y_mm"] - pb["y_mm"])
        if dist + _EPS < item.min_probe_pitch_mm:
            deficit = item.min_probe_pitch_mm - dist
            max_pitch_deficit = max(max_pitch_deficit, deficit)
            pitch_violations.append({
                "net_a": net_a,
                "net_b": net_b,
                "probe_a": pa["ref"],
                "probe_b": pb["ref"],
                "distance_mm": round(dist, 5),
                "min_pitch_mm": item.min_probe_pitch_mm,
                "deficit_mm": round(deficit, 5),
            })

    reasons: list[str] = []
    violated_refs: list[str] = []
    if missing_nets:
        reasons.append("missing_test_access_pad")
        violated_refs.extend(missing_nets)
    if pitch_violations:
        reasons.append("probe_pitch_violation")
        for v in pitch_violations:
            violated_refs.extend([v["net_a"], v["net_b"]])

    debug_connector_ok: bool | None = None
    if item.debug_connector_ref:
        conn_cid = refs.get(item.debug_connector_ref)
        if conn_cid is None or conn_cid not in bodies:
            debug_connector_ok = False
            reasons.append("missing_debug_connector")
            violated_refs.append(item.debug_connector_ref)
        else:
            conn_layer = poses[conn_cid].layer
            conn_body = bodies[conn_cid]
            overlaps = [
                other_id
                for other_id, other_body in bodies.items()
                if other_id != conn_cid
                and poses[other_id].layer == conn_layer
                and conn_body.intersection(other_body).area > 1e-4
            ]
            if overlaps:
                debug_connector_ok = False
                reasons.append("debug_connector_blocked")
                violated_refs.extend([conn_cid, *overlaps])
            else:
                debug_connector_ok = True

    passed = not reasons
    measured = {
        "fixture_type": item.fixture_type,
        "probe_side": item.probe_side,
        "probes_by_net": selected,
        "missing_nets": missing_nets,
        "shadowed_nets": sorted(shadowed_nets & set(missing_nets)),
        "pitch_violations": pitch_violations,
        "debug_connector_ok": debug_connector_ok,
    }
    residual = max_pitch_deficit if pitch_violations else (0.0 if passed else None)
    return IntentEvaluation(
        intent_id=item.intent_id,
        strength=item.strength,
        kind=item.kind,
        status="SATISFIED" if passed else "VIOLATED",
        target=item.model_dump(mode="json", exclude_none=True),
        measured=measured,
        residual_mm=residual,
        violated_refs=sorted(set(violated_refs)),
        blocking_reasons=list(dict.fromkeys(reasons)),
        evidence_level="EXACT_GEOMETRY",
    )


def _assembly_3d(item: Assembly3DCheck, board, contract, placement, routing):
    from ..plugins.step3d import Step3DPlugin

    plugin_res = Step3DPlugin().analyze(
        board,
        contract=contract,
        placement=placement,
        routing=routing,
        obstacles=item.obstacles,
        component_models=item.component_models,
        board_thickness_mm=item.board_thickness_mm,
        min_clearance_mm=item.min_clearance_mm,
        target_refs=item.target_refs or None,
        except_refs=item.except_refs or None,
    )
    if plugin_res.evidence_level == "UNVERIFIED" or plugin_res.passed is None:
        return IntentEvaluation(
            intent_id=item.intent_id,
            strength=item.strength,
            kind=item.kind,
            status="UNVERIFIED",
            target=item.model_dump(mode="json", exclude_none=True),
            measured={
                "metrics": dict(plugin_res.metrics),
                "collisions": [],
                "unknowns": list(plugin_res.unknowns),
                "assumptions": list(plugin_res.assumptions),
            },
            blocking_reasons=list(plugin_res.unknowns) or ["missing_3d_geometry"],
            evidence_level="UNVERIFIED",
        )
    collisions = list(plugin_res.items)
    passed = bool(plugin_res.passed)
    violated_refs = sorted({
        str(col["comp_ref"]) for col in collisions if col.get("comp_ref")
    })
    max_pen = max((float(col.get("penetration_mm", 0.0)) for col in collisions), default=0.0)
    max_clr_deficit = max(
        (
            max(0.0, float(col.get("min_clearance_mm", 0.0)) - float(col.get("clearance_mm", 0.0)))
            for col in collisions
            if col.get("penetration_mm", 0.0) <= 0.0
        ),
        default=0.0,
    )
    reasons = list(dict.fromkeys(str(col.get("check_kind", "collision_3d")) for col in collisions))
    return IntentEvaluation(
        intent_id=item.intent_id,
        strength=item.strength,
        kind=item.kind,
        status="SATISFIED" if passed else "VIOLATED",
        target=item.model_dump(mode="json", exclude_none=True),
        measured={
            "metrics": dict(plugin_res.metrics),
            "collisions": collisions,
            "unknowns": list(plugin_res.unknowns),
            "assumptions": list(plugin_res.assumptions),
        },
        residual_mm=0.0 if passed else max(max_pen, max_clr_deficit),
        violated_refs=violated_refs,
        blocking_reasons=reasons,
        evidence_level=plugin_res.evidence_level,
    )


def primitive_evaluation(intent, board, poses, courtyards, *, copper=None, routing=None, lengths=None, contract=None,
                         placement=None):
    refs = _refs(board)
    try:
        if isinstance(intent, SpatialRelation):
            return _spatial(intent, board, poses, courtyards, refs)
        if isinstance(intent, SymmetryArray):
            return _array(intent, board, poses, refs)
        if isinstance(intent, RegionConstraint):
            return _region(intent, poses, courtyards, refs, copper)
        if isinstance(intent, CurrentLoop):
            return _current_loop(intent, board, poses, refs, routing)
        if isinstance(intent, ElectricalPath):
            return _electrical_path(intent, poses, refs)
        if isinstance(intent, PowerBranch):
            return _power_branch(intent, routing)
        if isinstance(intent, ReturnReference):
            return _return_reference(intent, board, copper, routing)
        if isinstance(intent, CopperPourIntent):
            return _copper_pour_intent(intent, board, copper)
        if isinstance(intent, ViaPattern):
            return _via_pattern(intent, board, poses, courtyards, refs, routing)
        if isinstance(intent, ShieldBoundary):
            return _shield_boundary(intent, board, poses, courtyards, refs, routing)
        if isinstance(intent, GroundDomain):
            return _ground_domain(intent, board, poses, courtyards, refs, contract)
        if isinstance(intent, ThermalRelation):
            return _thermal_relation(intent, board, poses, courtyards, refs, routing)
        if isinstance(intent, HeightRegion):
            return _height_region(intent, board, poses, courtyards, refs)
        if isinstance(intent, SidePolicy):
            return _side_policy(intent, board, poses, courtyards, refs)
        if isinstance(intent, ImpedanceTarget):
            return _impedance_target(intent, board, contract, routing)
        if isinstance(intent, TestAccess):
            return _test_access(intent, board, poses, courtyards, refs, routing)
        if isinstance(intent, Assembly3DCheck):
            return _assembly_3d(intent, board, contract, placement, routing)
        return _result(intent, {}, {}, status="UNSUPPORTED", reasons=[f"unsupported_kind:{intent.kind}"])
    except KeyError as exc:
        return _result(intent, {}, {}, status="UNVERIFIED", reasons=[f"unknown_reference:{exc.args[0]}"])


def _zone(item, contract, poses, bodies, refs, outline):
    groups = {group.pack_id: group.members for group in contract.module_groups}

    def expand(values):
        return [refs.get(r, r) for name in values for r in groups.get(name, [name])]

    targets, others = expand(item.targets), expand(item.repel_from)
    errors = {}
    zone = (item.preferred_zone or "").removeprefix("EDGE_")
    k, sign = direction(zone)
    for i in targets:
        if i not in poses:
            continue
        x, y = poses[i].x_mm, poses[i].y_mm
        error = 0.
        if item.zone_bbox:
            l, b, r, t = item.zone_bbox.bounds
            error = max(l-x, x-r, 0.) + max(b-y, y-t, 0.)
        if outline is not None and zone and zone != "CENTER":
            center = (outline.bounds[k]+outline.bounds[k+2])/2
            error += max(0., sign*(center-(x, y)[k]))
        errors[i] = max(errors.get(i, 0.), error)
        for j in others:
            if i != j and j in bodies:
                gap = _edge_distance(bodies[i], bodies[j], "linf_edge")
                shortfall = item.min_separation_mm-gap
                errors[i] = max(errors[i], shortfall)
                errors[j] = max(errors.get(j, 0.), shortfall)
    if item.flow_axis:
        k, sign = direction(item.flow_axis.upper())
        for a, b in pairwise(targets):
            if a in poses and b in poses:
                axis = ("x_mm", "y_mm")[k]
                deficit = sign*(getattr(poses[a], axis)-getattr(poses[b], axis))
                for i in (a, b):
                    errors[i] = max(errors[i], deficit)
    return _result(item, errors, dict(excess_mm=errors), kind="zone_hint"), targets+others


def intent_trace_enabled(contract):
    return bool(contract.intents or contract.schema_version == "2.1" or contract.layer_policy.intent_id
                or any(rule.intent_id for group in (contract.zone_hints, contract.decoupling, contract.diff_pairs,
                                                    contract.spatial_locks, contract.component_keepouts,
                                                    contract.module_groups, contract.mobility_policies,
                                                    contract.net_classes) for rule in group))


def evaluate_intents(board, contract, placement, poses, bodies, outline, report, copper, target_nets, edge_checks,
                     *, routing=None, lengths=None):
    """Join independently measured geometry and routing evidence with provenance."""
    if not intent_trace_enabled(contract):
        return
    refs = _refs(board)
    metrics = placement.metrics if placement else {}
    frozen = set(metrics.get("frozen_comp_ids", ()))
    consumers = []
    if placement and contract.intent_meta:
        consumers.append("intent_compiler")
    if "frozen_comp_ids" in metrics:
        if metrics.get("polish_active") or metrics.get("seeded"):
            consumers.append("hierarchical_seed")
        consumers.append("cpsat_placer")
    consumers.append("independent_auditor")

    def emit(result, names, fallback):
        result.intent_id = result.intent_id or fallback
        result.frozen_by_solver = sorted(frozen.intersection(refs.get(i, i) for i in names))
        result.consumers = consumers.copy()
        report.intent_evaluations.append(result)

    def legacy(item, kind, names, key, bad, measured, status=None, reasons=()):
        result = _result(item, {}, measured, kind=kind, status=status, reasons=reasons)
        result.violated_refs = sorted(set(bad))
        if bad and not status:
            result.status = "VIOLATED"
        result.residual_mm = None
        emit(result, names, key)

    for index, item in enumerate(contract.intents):
        result = primitive_evaluation(item, board, poses, bodies, copper=copper, routing=routing,
                                      lengths=lengths, contract=contract, placement=placement)
        if isinstance(item, SpatialRelation):
            names = item.subject_refs+item.object_refs
        elif isinstance(item, SymmetryArray):
            names = item.members
        elif isinstance(item, RegionConstraint):
            if result.status == "UNVERIFIED":
                names = item.target_refs
            else:
                _, names, owner = _region_scope(item, poses, bodies, refs)
                if owner:
                    names.add(owner)
        elif isinstance(item, CurrentLoop):
            names = [e.comp_ref for e in item.endpoints]
        elif isinstance(item, ElectricalPath):
            names = item.stages
        elif isinstance(item, PowerBranch):
            names = [item.source_ref, *item.sink_refs]
        elif isinstance(item, ViaPattern):
            names = item.target_refs
        elif isinstance(item, ShieldBoundary):
            names = item.owner_refs
        elif isinstance(item, GroundDomain):
            names = [*item.member_refs, *([item.tie_ref] if item.tie_ref else [])]
        elif isinstance(item, ThermalRelation):
            names = [*item.heat_source_refs, *item.sensitive_refs]
        elif isinstance(item, SidePolicy):
            names = [*item.comp_refs, *item.require_same_side_with]
        elif isinstance(item, TestAccess):
            names = [item.debug_connector_ref] if item.debug_connector_ref else []
        elif isinstance(item, Assembly3DCheck):
            names = list(dict.fromkeys([*item.target_refs, *(m.comp_ref for m in item.component_models)]))
        else:
            names = result.violated_refs
        emit(result, names, evaluation_id(item, index))

    for index, item in enumerate(contract.spatial_locks):
        i = refs.get(item.comp_ref, item.comp_ref)
        evidence = edge_checks.get(index, {})
        if item.lock_type == "board_edge":
            bad = [] if evidence["passed"] else [i]
        elif item.lock_type == "fixed":
            bad = [i] if i in report.fixed_comp_violations else []
        else:
            bad = [d["comp_id"] for d in report.component_keepout_violations
                   if d["region_id"] == f"forbid_zone:{item.comp_ref}"]
        legacy(item, "spatial_lock", [i] if i else poses, f"spatial_lock:{item.lock_type}:{i}", bad,
               dict(evidence, lock_type=item.lock_type, passed=not bad))

    cap_reports = iter(report.decoupling_reports)
    for item in contract.decoupling:
        names = [item.cap_endpoint.comp_id if item.cap_endpoint else item.cap_ref,
                 item.target_endpoint.comp_id if item.target_endpoint else item.target_ic]
        sample = next(cap_reports) if target_nets is None or item.power_net in target_nets else None
        status, bad = None, []
        if not sample or sample.length_uncertain:
            status = "UNVERIFIED"
        elif not (sample.geom_pass and sample.routed_pass):
            bad = [refs.get(i, i) for i in names]
        legacy(item, "decoupling", names, evaluation_id(item, 0), bad,
               sample.model_dump(mode="json") if sample else {}, status)

    pair_reports = iter(report.diff_pair_reports)
    for item in contract.diff_pairs:
        names = [s.comp_id for s in item.stages] or item.flow_chain or [e.comp_id for e in item.endpoint_refs]
        included = target_nets is None or {item.positive_net, item.negative_net}.intersection(target_nets)
        sample = next(pair_reports) if included else None
        status, bad, reasons = None, [], []
        if not sample or item.intent_status == "ambiguous":
            status = "UNVERIFIED"
        elif (not sample.via_pass or not sample.flow_chain_pass or sample.unconnected_endpoints
              or sample.polarity_crossings or sample.bypass_violations or sample.same_layer_copper_conflicts):
            status, bad = "VIOLATED", [refs.get(i, i) for i in names]
        elif item.max_skew_mm is not None:
            if sample.skew_mm is None:
                status, reasons = "UNVERIFIED", ["missing_diff_pair_length"]
            elif not sample.skew_pass:
                status, bad, reasons = "VIOLATED", [refs.get(i, i) for i in names], ["diff_pair_skew_exceeded"]
            else:
                status = "SATISFIED"
        result = _result(item, {}, sample.model_dump(mode="json") if sample else {},
                         kind="diff_pair", status=status, reasons=reasons)
        result.violated_refs = sorted(set(bad))
        if bad and not status:
            result.status = "VIOLATED"
        if "diff_pair_skew_exceeded" in reasons and sample and sample.skew_mm is not None and item.max_skew_mm is not None:
            result.residual_mm = max(0.0, sample.skew_mm - item.max_skew_mm)
        else:
            result.residual_mm = None
        emit(result, names, evaluation_id(item, 0))

    for item in contract.module_groups:
        drift = [d for d in report.rigid_drift_violations if d.get("pack_id") == item.pack_id]
        bad = [d.get("comp_id", d.get("comp_ref", item.pack_id)) for d in drift]
        legacy(item, "module_group", item.members, f"module_group:{item.pack_id}", bad, dict(drift=drift))
    legacy(contract.layer_policy, "layer_policy", poses, "layer_policy", report.layer_policy_violations,
           dict(bottom_component_count=report.bottom_component_count))

    derived = {i.intent_id for i in contract.region_constraints if i.intent_id}
    for index, item in enumerate(contract.component_keepouts):
        if item.intent_id in derived:
            continue
        region = RegionConstraint(scope="component_bound", owner_ref=item.comp_ref, layer_ids=item.layer_ids,
                                  except_refs=item.except_refs, margin_mm=item.margin_mm, strength=item.strength,
                                  prohibit_types=item.prohibit_types, intent_id=item.intent_id)
        result = primitive_evaluation(region, board, poses, bodies, copper=copper)
        result.kind = "component_keepout"
        names = {item.comp_ref}
        if result.status != "UNVERIFIED" and "COMPONENT" in map(str.upper, item.prohibit_types):
            _, targets, _ = _region_scope(region, poses, bodies, refs)
            names.update(targets)
        emit(result, names, f"component_keepout:{item.comp_ref}:{index}")

    for item in contract.zone_hints:
        result, names = _zone(item, contract, poses, bodies, refs, outline)
        emit(result, names, evaluation_id(item, 0))
