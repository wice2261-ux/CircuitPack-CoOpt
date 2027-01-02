"""Post-placement intent evidence, computed from world geometry, without solver variables."""

from collections import Counter
from itertools import pairwise, product
from math import hypot, isfinite, sqrt

from shapely import get_parts, get_rings
from shapely.geometry import Polygon, box

from .._geometry import pad_center_world
from ..intent_geometry import direction, facing_vector, pitch_bounds, reflected, sensitive_offset, slots
from ..protocol import (
    DecouplingV2Constraint, DiffPairV2Constraint, IntentEvaluation, RegionConstraint, SpatialRelation,
    SymmetryArray, ZoneHint,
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


def primitive_evaluation(intent, board, poses, courtyards, *, copper=None):
    refs = _refs(board)
    try:
        if isinstance(intent, SpatialRelation):
            return _spatial(intent, board, poses, courtyards, refs)
        if isinstance(intent, SymmetryArray):
            return _array(intent, board, poses, refs)
        return _region(intent, poses, courtyards, refs, copper)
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


def evaluate_intents(board, contract, placement, poses, bodies, outline, report, copper, target_nets, edge_checks):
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
        result = primitive_evaluation(item, board, poses, bodies, copper=copper)
        if isinstance(item, SpatialRelation):
            names = item.subject_refs+item.object_refs
        elif isinstance(item, SymmetryArray):
            names = item.members
        elif result.status == "UNVERIFIED":
            names = item.target_refs
        else:
            _, names, owner = _region_scope(item, poses, bodies, refs)
            if owner:
                names.add(owner)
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
            status, reasons = "PARTIALLY_SATISFIED", ["skew_unverified"]
        legacy(item, "diff_pair", names, evaluation_id(item, 0), bad,
               sample.model_dump(mode="json") if sample else {}, status, reasons)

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
