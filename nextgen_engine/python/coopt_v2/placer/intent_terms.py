"""Linear placement primitives. No geometry or solver expressions enter audit evidence."""
from itertools import pairwise, product
from math import ceil, floor

from shapely.geometry import Polygon

from .._geometry import courtyard_world
from ..intent_geometry import direction, facing_vector, pitch_bounds, reflected, sensitive_offset, slots
from .packing import component_gaps, keepins


def _select(bits, values):
    return sum(bit * value for bit, value in zip(bits, values, strict=True))


def _gaps(a, b):
    return a[0]-b[2], b[0]-a[2], a[1]-b[3], b[1]-a[3]


def _contain(rect, region):
    return [region[j]-v if j < 2 else v-region[j] for j, v in enumerate(rect)]


def _array(model, array, board, outline, refs, poses, xy, rotations, scale, constrain, costs):
    if array.pattern == "common_centroid" and array.group_assignments:
        members = [refs[m] for m in array.members]
        groups: dict[str, list[tuple[str, str, int]]] = {}
        for ref, cid in zip(array.members, members):
            gname = array.group_assignments.get(ref)
            if gname is None:
                continue
            w = max(1, round(array.member_weights.get(ref, 1.0) * 100))
            groups.setdefault(gname, []).append((ref, cid, w))
        if len(groups) < 2:
            model.add(False)
            return
        tol_mm = (
            array.max_centroid_offset_mm
            if array.max_centroid_offset_mm is not None
            else array.tolerance_mm
        )
        for d in range(2):
            center = model.new_int_var(
                ceil(outline.bounds[d] * scale),
                floor(outline.bounds[d + 2] * scale),
                "hetero_centroid",
            )
            for group_members in groups.values():
                total_w = sum(w for _, _, w in group_members)
                weighted_sum = 0
                for ref, cid, w in group_members:
                    pose = poses[cid]
                    offsets = [
                        round(scale * sensitive_offset(array, ref, pose.angle_deg + 90 * k, pose.layer)[d])
                        for k in range(4)
                    ]
                    weighted_sum += w * (xy[cid][d] + _select(rotations[cid], offsets))
                delta = weighted_sum - total_w * center
                # Triangle inequality: bounding each group within tol_mm/2 of the shared
                # center strictly guarantees pairwise group centroid offset <= tol_mm.
                tol = floor(0.5 * tol_mm * scale * total_w + 1e-8)
                constrain(array, [delta - tol, -delta - tol], factor=total_w)
        if array.orientation_mode == "uniform":
            first = members[0]
            for cid in members[1:]:
                angle = poses[first].angle_deg - poses[cid].angle_deg
                shift = round(angle / 90)
                if abs(shift * 90 - angle) > 1e-6:
                    model.add(False)
                for k, bit in enumerate(rotations[first]):
                    model.add(bit == rotations[cid][(k + shift) % 4])
        return
    layout = slots(array)
    members = [refs[m] for m in array.members]
    for d in range(2):
        center = model.new_int_var(ceil(outline.bounds[d]*scale), floor(outline.bounds[d+2]*scale),
                                   "array_center")
        # Use integer half-pitches for regular half-slots. For irregular templates
        # retain the exact rational centroid by multiplying through by N.
        values = [slot[d] for slot in layout]
        pitch = 0
        denominator = 1
        if any(values):
            lo, hi = pitch_bounds(array, board, outline, d)
            half = all((2*v).is_integer() for v in values) and any(not v.is_integer() for v in values)
            step = 2 if half and (lo != hi or round(lo*scale) % 2 == 0) else 1
            low, high = ceil(lo*scale/step-1e-8), floor(hi*scale/step+1e-8)
            if low > high:
                model.add(False)
                return
            pitch = model.new_int_var(low, high, "half_pitch" if step == 2 else "pitch")
            if low != high:
                costs.append(step*pitch)
            denominator = 1 if all((step*v).is_integer() for v in values) else len(values)
            values = [round(v*step*denominator) for v in values]
        for ref, i, coeff in zip(array.members, members, values):
            pose = poses[i]
            offsets = [round(scale*sensitive_offset(array, ref, pose.angle_deg+90*k, pose.layer)[d])
                       for k in range(4)]
            delta = denominator*(xy[i][d] + _select(rotations[i], offsets) - center) - int(coeff)*pitch
            tol = floor(array.tolerance_mm*scale*denominator + 1e-8)
            constrain(array, [delta-tol, -delta-tol], factor=denominator)
    if array.orientation_mode != "free":
        first = members[0]
        for i, slot in zip(members[1:], layout[1:]):
            angle = poses[first].angle_deg - poses[i].angle_deg
            if reflected(array, slot) != reflected(array, layout[0]):
                angle += 180
            shift = round(angle/90)
            if abs(shift*90-angle) > 1e-6:
                model.add(False)
            for k, bit in enumerate(rotations[first]):
                model.add(bit == rotations[i][(k+shift) % 4])


def _relation(model, p, refs, components, poses, xy, rotations, rects, scale, pad_offsets,
              constrain, maximum, costs):
    subjects = [refs[r] for r in p.subject_refs]
    objects = [refs[r] for r in p.object_refs]
    axis, sign = direction(p.axis)
    step = ceil((p.min_dist_mm if p.min_dist_mm is not None else .1)*scale)
    tol = floor(p.tolerance_mm*scale)
    relation = p.relation

    def points(i, pin):
        if not (pin or p.metric.startswith("pad_to_pad")):
            return [xy[i]]
        result = []
        for pad in components[i].pads:
            if (pin and pin not in (pad.pad_number, pad.pad_id)) or (p.net and pad.net != p.net):
                continue
            offsets = pad_offsets(pad, poses[i], scale)
            result.append(tuple(v+_select(rotations[i], column) for v, column in zip(xy[i], zip(*offsets))))
        return result

    def distance(i, j):
        edge = p.metric.endswith("_edge") and not (p.subject_pin or p.object_pin)
        if edge:
            left, right, down, up = _gaps(rects[i], rects[j])
            pairs = [(maximum(0, left, right), maximum(0, down, up))]
        else:
            pairs = [(maximum(a-x, x-a), maximum(b-y, y-b))
                     for (a, b), (x, y) in product(points(i, p.subject_pin), points(j, p.object_pin))]
        if not pairs:
            if p.strength.startswith("H"):
                model.add(False)
            return
        selectors = []
        for dx, dy in pairs:
            if relation == "separate":
                constrain(p, [step-maximum(dx, dy)])
                continue
            radius = floor((p.max_dist_mm if p.max_dist_mm is not None else 2.5)*scale)
            active = []
            if len(pairs) > 1:
                selectors.append(model.new_bool_var("nearest_pad_pair"))
                active = [selectors[-1]]
            if "euclidean" in p.metric:
                # Inscribed octagon, expressed only in L1 and Linf norms.
                constrain(p, [585*dx+415*(dx+dy)-1000*radius,
                              585*dy+415*(dx+dy)-1000*radius], active, factor=1000)
            elif p.metric.startswith("linf"):
                constrain(p, [dx-radius, dy-radius], active)
            else:
                constrain(p, [dx+dy-radius], active)
        if selectors:
            model.add_bool_or(selectors)

    if relation == "ordered_path":
        for i, j in pairwise(subjects):
            constrain(p, [step-sign*(xy[j][axis]-xy[i][axis])])
    elif relation == "align":
        # X means equal X coordinates, Y means equal Y coordinates.
        for i in subjects[1:]+objects:
            delta = xy[i][axis]-xy[subjects[0]][axis]
            constrain(p, [delta-tol, -delta-tol])
    elif relation in ("inside", "outside"):
        region = tuple(round(v*scale) for v in p.region_bbox.bounds)
        for i in subjects:
            constrain(p, _contain(rects[i], region) if relation == "inside"
                      else [-maximum(*_gaps(rects[i], region))])
    elif relation in ("between", "opposite_side") and len(objects) >= 2:
        a, b = map(xy.get, objects[:2])
        axes = [(axis, [])]
        if not p.axis:
            dx, dy = [maximum(x-y, y-x) for x, y in zip(a, b)]
            horizontal = model.new_bool_var("dominant_x")
            model.add(dx >= dy).only_enforce_if(horizontal)
            model.add(dx < dy).only_enforce_if(horizontal.Not())
            axes = [(0, [horizontal]), (1, [horizontal.Not()])]
        for d, active in axes:
            forward = model.new_bool_var("forward")
            model.add(b[d] >= a[d]).only_enforce_if(forward)
            model.add(b[d] < a[d]).only_enforce_if(forward.Not())
            for i in subjects:
                for s, literal in ((1, forward), (-1, forward.Not())):
                    u, v = s*(xy[i][d]-a[d]), s*(b[d]-a[d])
                    constrain(p, [-u, u-v] if relation == "between" else [step+u, 1-v],
                              [*active, literal])
                if relation == "between":
                    delta = 2*xy[i][1-d]-a[1-d]-b[1-d]
                    transverse = model.new_int_var(0, 10**9, "transverse")
                    for val in (delta, -delta):
                        model.add(transverse >= val).only_enforce_if(active)
                    costs.append(transverse)
    else:
        for i, j in product(subjects, objects):
            if relation in ("near", "separate"):
                distance(i, j)
            elif relation == "face_towards":
                dx, dy = (b-a for a, b in zip(xy[i], xy[j]))
                for k, bit in enumerate(rotations[i]):
                    u, v = facing_vector(components[i], poses[i].angle_deg+90*k, poses[i].layer)
                    axial, lateral = u*dx+v*dy, u*dy-v*dx
                    constrain(p, [lateral-axial, -lateral-axial, 1-axial], [bit])
            else:
                side = -sign if relation == "opposite_side" else sign
                constrain(p, [step-side*(xy[i][axis]-xy[j][axis])])


def _ep_point(model, ep, refs, components, poses, xy, rotations, scale, pad_offsets, is_bottom=None):
    cid = refs[ep.comp_ref]
    comp = components[cid]
    pads = [
        pad for pad in comp.pads
        if (not ep.pin or ep.pin in (pad.pad_number, pad.pad_id))
        and (not ep.net or pad.net == ep.net)
    ]
    if not pads:
        return xy[cid], cid
    pad = pads[0]
    if is_bottom is not None and cid in is_bottom:
        top_pose = poses[cid].model_copy(update={"layer": "TOP"})
        bot_pose = poses[cid].model_copy(update={"layer": "BOTTOM"})
        top_off = pad_offsets(pad, top_pose, scale)
        bot_off = pad_offsets(pad, bot_pose, scale)
        pt = []
        for d, v in enumerate(xy[cid]):
            coord = model.new_int_var(-10**9, 10**9, "loop_pad")
            t_off = _select(rotations[cid], [c[d] for c in top_off])
            b_off = _select(rotations[cid], [c[d] for c in bot_off])
            model.add(coord == v + t_off).only_enforce_if(is_bottom[cid].Not())
            model.add(coord == v + b_off).only_enforce_if(is_bottom[cid])
            pt.append(coord)
        return tuple(pt), cid
    offsets = pad_offsets(pad, poses[cid], scale)
    return tuple(v + _select(rotations[cid], col) for v, col in zip(xy[cid], zip(*offsets))), cid


def _side_literal(model, cid, layer, layers, is_bottom):
    """Return literal list enforcing cid is on `layer`, or None if impossible."""
    if is_bottom is not None and cid in is_bottom:
        return [is_bottom[cid]] if layer == "BOTTOM" else [is_bottom[cid].Not()]
    return [] if layers[cid] == layer else None


def _current_loop(model, loop, refs, components, poses, layers, xy, rotations, scale, pad_offsets,
                  constrain, maximum, costs, is_bottom=None):
    """Strictly linear pad-pair L1 perimeter, X/Y span, and same-side preference. NO dx*dy."""
    pts = []
    cids = []
    for ep in loop.endpoints:
        pt, cid = _ep_point(model, ep, refs, components, poses, xy, rotations, scale, pad_offsets, is_bottom)
        pts.append(pt)
        cids.append(cid)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x = model.new_int_var(-10**9, 10**9, "loop_min_x")
    max_x = model.new_int_var(-10**9, 10**9, "loop_max_x")
    min_y = model.new_int_var(-10**9, 10**9, "loop_min_y")
    max_y = model.new_int_var(-10**9, 10**9, "loop_max_y")
    model.add_min_equality(min_x, xs)
    model.add_max_equality(max_x, xs)
    model.add_min_equality(min_y, ys)
    model.add_max_equality(max_y, ys)
    span_x = max_x - min_x
    span_y = max_y - min_y
    if loop.max_span_x_mm is not None:
        constrain(loop, [span_x - floor(loop.max_span_x_mm * scale)])
    if loop.max_span_y_mm is not None:
        constrain(loop, [span_y - floor(loop.max_span_y_mm * scale)])
    edges = [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    l1_terms = []
    for a, b in edges:
        dx = maximum(a[0] - b[0], b[0] - a[0])
        dy = maximum(a[1] - b[1], b[1] - a[1])
        l1_terms.append(dx + dy)
    loop_l1 = sum(l1_terms)
    if loop.max_loop_l1_mm is not None:
        constrain(loop, [loop_l1 - floor(loop.max_loop_l1_mm * scale)])
    weight = max(1, min(loop.net_priority_boost, 20))
    costs.append(weight * (loop_l1 + span_x + span_y))
    if loop.prefer_same_side and is_bottom is not None:
        unique = list(dict.fromkeys(cids))
        for a, b in pairwise(unique):
            if a in is_bottom and b in is_bottom:
                diff = model.new_bool_var("loop_diff_side")
                model.add(is_bottom[a] != is_bottom[b]).only_enforce_if(diff)
                model.add(is_bottom[a] == is_bottom[b]).only_enforce_if(diff.Not())
                costs.append(weight * 50 * scale * diff)
            elif a in is_bottom:
                fixed_b = 1 if layers[b] == "BOTTOM" else 0
                costs.append(weight * 50 * scale * (1 - is_bottom[a] if fixed_b else is_bottom[a]))
            elif b in is_bottom:
                fixed_a = 1 if layers[a] == "BOTTOM" else 0
                costs.append(weight * 50 * scale * (1 - is_bottom[b] if fixed_a else is_bottom[b]))


def _electrical_path_scaled(model, path, refs, xy, scale, constrain, maximum, costs):
    stages = [refs[r] for r in path.stages]
    axis_idx, sign = direction(path.axis) if path.axis else (None, 1)
    step = ceil(0.1 * scale)
    total = []
    for a, b in pairwise(stages):
        dx = maximum(xy[b][0] - xy[a][0], xy[a][0] - xy[b][0])
        dy = maximum(xy[b][1] - xy[a][1], xy[a][1] - xy[b][1])
        gap = dx + dy
        total.append(gap)
        if axis_idx is not None:
            constrain(path, [step - sign * (xy[b][axis_idx] - xy[a][axis_idx])])
        if path.max_stage_gap_mm is not None:
            constrain(path, [gap - floor(path.max_stage_gap_mm * scale)])
    if path.max_total_l1_mm is not None:
        constrain(path, [sum(total) - floor(path.max_total_l1_mm * scale)])
    costs.append(2 * sum(total))


def _thermal_relation(model, rule, refs, rects, scale, constrain, maximum):
    sources = [refs[r] for r in rule.heat_source_refs if r in refs]
    sensitives = [refs[r] for r in rule.sensitive_refs if r in refs]
    if rule.min_separation_mm is not None and sensitives:
        sep = ceil(rule.min_separation_mm * scale)
        for h, s in product(sources, sensitives):
            if h == s:
                continue
            constrain(rule, [sep - maximum(*_gaps(rects[h], rects[s]))])
    if rule.thermal_zone_bbox is not None:
        region = tuple(round(v * scale) for v in rule.thermal_zone_bbox.bounds)
        for h in sources:
            constrain(rule, _contain(rects[h], region))


def _ground_domain(model, domain, all_domains, refs, rects, scale, constrain, maximum):
    members = [refs[r] for r in domain.member_refs if r in refs]
    if domain.bbox is not None:
        region = tuple(round(v * scale) for v in domain.bbox.bounds)
        for m in members:
            constrain(domain, _contain(rects[m], region))
    if domain.isolated_from_domains:
        sep = ceil(domain.min_separation_mm * scale)
        tie = refs.get(domain.tie_ref) if domain.tie_ref else None
        for other in all_domains:
            if other is domain or other.domain_name not in domain.isolated_from_domains:
                continue
            other_tie = refs.get(other.tie_ref) if other.tie_ref else None
            for m in members:
                if m == tie:
                    continue
                for o in (refs[r] for r in other.member_refs if r in refs):
                    if o == m or o == other_tie or o == tie:
                        continue
                    constrain(domain, [sep - maximum(*_gaps(rects[m], rects[o]))])


def _height_region(model, region, refs, components, layers, rects, scale, constrain, maximum, is_bottom=None):
    shape = Polygon(region.polygon_mm).bounds if region.polygon_mm else region.bbox.bounds
    envelope = tuple(round(v * scale) for v in shape)
    exempt = {refs[r] for r in region.except_refs if r in refs}
    for cid, comp in components.items():
        if cid in exempt or cid not in rects:
            continue
        active = _side_literal(model, cid, region.layer, layers, is_bottom)
        if active is None:
            continue
        canonical = refs.get(cid, cid)
        height = region.component_heights_mm.get(canonical)
        if height is None:
            height = region.component_heights_mm.get(comp.designator)
        if height is None:
            height = comp.body_height_mm
        if height is None or height <= region.max_height_mm + 1e-9:
            continue
        # Boundary contact counts as an intersection in Shapely audit.
        constrain(region, [1 - maximum(*_gaps(rects[cid], envelope))], active)


def primitive_terms(model, request, original, base, layers, xy, rotations, outline, refs, scale, pad_offsets,
                    *, is_bottom=None):
    board, contract = request.board, request.contract
    costs = []
    components = {c.id: c for c in board.components}
    poses = {i: p.model_copy(update=dict(x_mm=0, y_mm=0, layer=layers[i])) for i, p in original.items()}
    xy, rotations = dict(xy), dict(rotations)
    rects = {}
    for i, pose in poses.items():
        if i not in xy:  # Outside a scoped local solve.
            pose.angle_deg = base[i].angle_deg
            xy[i] = round(base[i].x_mm*scale), round(base[i].y_mm*scale)
            rotations[i] = (1, 0, 0, 0)
        if is_bottom is not None and i in is_bottom:
            top_b = courtyard_world(components[i], pose.model_copy(update={"layer": "TOP"})).bounds
            bot_b = courtyard_world(components[i], pose.model_copy(update={"layer": "BOTTOM"})).bounds
            tv = (top_b, (-top_b[3], top_b[0], -top_b[1], top_b[2]),
                  (-top_b[2], -top_b[3], -top_b[0], -top_b[1]), (top_b[1], -top_b[2], top_b[3], -top_b[0]))
            bv = (bot_b, (-bot_b[3], bot_b[0], -bot_b[1], bot_b[2]),
                  (-bot_b[2], -bot_b[3], -bot_b[0], -bot_b[1]), (bot_b[1], -bot_b[2], bot_b[3], -bot_b[0]))
            rect = []
            for j in range(4):
                edge = model.new_int_var(-10**9, 10**9, "dyn_bound")
                model.add(edge == xy[i][j % 2] + _select(rotations[i], [round(v[j]*scale) for v in tv])).only_enforce_if(is_bottom[i].Not())
                model.add(edge == xy[i][j % 2] + _select(rotations[i], [round(v[j]*scale) for v in bv])).only_enforce_if(is_bottom[i])
                rect.append(edge)
            rects[i] = tuple(rect)
        else:
            l, b, r, t = courtyard_world(components[i], pose).bounds
            variants = ((l, b, r, t), (-t, l, -b, r), (-r, -t, -l, -b), (b, -r, t, -l))
            rects[i] = tuple(xy[i][j % 2]+_select(rotations[i], [round(v[j]*scale) for v in variants])
                             for j in range(4))

    def maximum(*values):
        result = model.new_int_var(-10**9, 10**9, "maximum")
        model.add_max_equality(result, values)
        return result

    def constrain(intent, excesses, active=(), factor=1):
        slack = 0
        if intent.strength in ("S1", "S2"):
            slack = model.new_int_var(0, 10**9, "intent_excess")
            costs.append((400 if intent.strength == "S1" else 120)*slack)
        for value in excesses:
            model.add(value <= factor*slack).only_enforce_if(active)

    for i, rect in rects.items():
        for region, envelope in keepins(contract, refs, i, layers[i]):
            for excess in _contain(rect, [round(v*scale) for v in envelope]):
                constrain(region, [excess])
    for i, gaps in component_gaps(contract, refs, layers).items():
        for j, margin in gaps.items():
            if i < j:
                model.add(maximum(*_gaps(rects[i], rects[j])) >= round(margin*scale))
    for array in contract.symmetry_arrays:
        _array(model, array, board, outline, refs, poses, xy, rotations, scale, constrain, costs)
    for p in contract.spatial_relations:
        _relation(model, p, refs, components, poses, xy, rotations, rects, scale, pad_offsets,
                  constrain, maximum, costs)
    for loop in contract.current_loops:
        _current_loop(model, loop, refs, components, poses, layers, xy, rotations, scale, pad_offsets,
                      constrain, maximum, costs, is_bottom=is_bottom)
    for path in contract.electrical_paths:
        _electrical_path_scaled(model, path, refs, xy, scale, constrain, maximum, costs)
    for rule in contract.thermal_relations:
        _thermal_relation(model, rule, refs, rects, scale, constrain, maximum)
    all_domains = contract.ground_domains
    for domain in all_domains:
        _ground_domain(model, domain, all_domains, refs, rects, scale, constrain, maximum)
    for region in contract.height_regions:
        _height_region(model, region, refs, components, layers, rects, scale, constrain, maximum,
                       is_bottom=is_bottom)
    return costs
