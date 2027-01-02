"""Linear placement primitives. No geometry or solver expressions enter audit evidence."""
from itertools import pairwise, product
from math import ceil, floor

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


def primitive_terms(model, request, original, base, layers, xy, rotations, outline, refs, scale, pad_offsets):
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
    return costs
