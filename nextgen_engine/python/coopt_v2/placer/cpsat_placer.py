"""Joint discrete placement. Anchor decisions use a 50/100 micron lattice.
Member offsets are compiled in microns and reconstructed at full precision.
"""

from collections import defaultdict
from dataclasses import dataclass
from time import monotonic
from math import ceil, floor, hypot, isqrt

from ortools.sat.python import cp_model as cp
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .._geometry import (courtyard_world, footprint_to_world, packing_footprint_world, pad_center_world,
                         silkscreen_overlaps, silkscreen_world)
from ..eval import audit_board_v2
from ..eval._intent_eval import evaluation_id, intent_trace_enabled, primitive_evaluation
from ..intent_geometry import direction, slots
from ..planner.density_field import escape_throats
from ..planner.mating import EDGES, opening_edge
from ..planner.topology import evaluate_port_inversions, port_face_misalignments
from ..waivers import bottom_exemptions, effective_contract
from ..planner.placement import (
    PlacementScorer, component_refs, cut_boxes, elastic_members, fixed_components, pose_map,
    resolve_mobility_policies, translate,
)
from ..protocol import EngineCapabilities, PlacementEngineV2, PlacementPlanV2
from ..protocol.rules import resolve_effective_rules
from .objective import _pad_offsets, objective_terms, placement_intent_terms
from ..planner.urban import derive_urban_zone_hints
from .hierarchical import hierarchical_seed, zone_constraints, zone_overflow
from .packing import Obstacle, region_obstacles, pack_seed

S = 1000


def _turns(x, y):
    return ((x, y), (-y, x), (-x, -y), (y, -x))


def _rotated_bounds(rect):
    l, b, r, t = rect
    return ((l,b,r,t),(-t,l,-b,r),(-r,-t,-l,-b),(b,-r,t,-l))


def _select(bits, values):
    return sum(bit * value for bit, value in zip(bits, values, strict=True))


@dataclass
class _Block:
    anchor: str
    offsets: dict
    fixed: bool
    rotate: bool
    pack_id: str = ""
    tolerance: float = 0


def _rigid_template(g, refs, original):
    key = g.anchor_ref or next((k for k, v in g.template_offsets_mm.items() if v == (0, 0, 0)), g.members[0])
    anchor = refs[key]
    a = original[anchor]
    poses = {}
    for member in g.members:
        i = refs[member]
        p = original[i]
        template = g.template_offsets_mm.get(i, g.template_offsets_mm.get(p.designator))
        if template:
            dx, dy, angle = template
            angle = (a.angle_deg + angle) % 360
        else:
            dx, dy, angle = p.x_mm - a.x_mm, p.y_mm - a.y_mm, p.angle_deg
        poses[i] = p.model_copy(update=dict(x_mm=dx, y_mm=dy, angle_deg=angle))
    return anchor, poses


def _rigid_template_has_silkscreen_overlap(board, contract, components, original):
    refs = component_refs(board)
    for group in contract.module_groups:
        if group.mode != "rigid":
            continue
        ink = {refs[m]: components[refs[m]] for m in group.members
               if components[refs[m]].silkscreen_bbox is not None}
        if len(ink) >= 2:
            _, poses = _rigid_template(group, refs, original)
            if silkscreen_overlaps(ink, poses):
                return True
    return False


def _blocks(request, refs, original, previous, unlocks, *, movable_edges=()):
    fixed = fixed_components(request.board, request.contract, movable_edges=movable_edges)
    policies = resolve_mobility_policies(request.board, request.contract)
    window = request.local_window if request.mode == "optimize" else None
    grouped = set()

    def outside(ids):
        if not window:
            return False
        a, b, c, d = window.bounds
        return not any(a <= previous[i].x_mm <= c and b <= previous[i].y_mm <= d for i in ids)

    for g in request.contract.module_groups:
        if g.mode != "rigid":
            continue
        ids = [refs[m] for m in g.members]
        if grouped.intersection(ids):
            raise ValueError("Overlapping rigid groups")
        grouped.update(ids)
        anchor, poses = _rigid_template(g, refs, original)
        offsets = {i: (p.x_mm, p.y_mm) for i, p in poses.items()}
        for i, p in poses.items():
            original[i].angle_deg = p.angle_deg
        frozen = bool(fixed.intersection(ids))
        if unlocks.intersection(ids):
            unlocks.difference_update(set(ids) - elastic_members(request.board, request.contract, g))
            unlocks.discard(anchor)
        rotate = g.allow_rotation and all(policies[i].allowed_rotation for i in ids if i in policies)
        yield _Block(anchor, offsets, frozen or outside(ids), rotate, g.pack_id,
                     g.edge_fallback_tolerance_mm)
    unlocks.intersection_update(grouped)
    for i in sorted(original.keys() - grouped):
        yield _Block(i, {i: (0, 0)}, i in fixed or outside([i]), i not in policies or policies[i].allowed_rotation)


def _exclude(model, request, xy, rotations, original, *, fixed=None, exclusions=()):
    # Retry exclusions have zero radius and never enter the proof-only protocol.
    boxes = [(blocked, .25) for _, blocked in cut_boxes(request)]
    boxes.extend((blocked, 0.) for blocked in exclusions)
    for blocked, radius in boxes:
        alternatives = []
        for i, (x, y, angle) in blocked.items():
            if i not in xy:
                p = fixed[i]
                if (abs(p.x_mm-x) > radius or abs(p.y_mm-y) > radius
                        or abs((p.angle_deg-angle+180) % 360-180) > 1e-6):
                    alternatives.append(True)
                continue
            for k, bit in enumerate(rotations[i]):
                if abs((original[i].angle_deg + 90*k - angle + 180) % 360 - 180) > 1e-6:
                    alternatives.append(bit)
            for var, center in zip(xy[i], (x,y)):
                for sign in (-1, 1):
                    outside = model.new_bool_var("outside_cut")
                    model.add(sign*var > round((sign*center+radius)*S)).only_enforce_if(outside)
                    alternatives.append(outside)
        if blocked:
            model.add_bool_or(alternatives)


def _edge_shift(model, tolerance, pitch):
    radius = floor(tolerance*S/pitch)
    u, v = [model.new_int_var(-radius, radius, "edge") for _ in range(2)]
    # A disk, matching the auditor's Euclidean tolerance.
    model.add_allowed_assignments([u, v], [(x,y) for x in range(-radius, radius+1)
                                           for r in [isqrt(radius**2-x**2)] for y in range(-r,r+1)])
    model.add_hint(u, 0)
    model.add_hint(v, 0)
    return pitch*u, pitch*v


def _anchor_terms(model, xy, hint, site, limit):
    """Keep a feasible disk hard. Price extra squared radius if it needs relaxing."""
    center = (hint.x_mm, hint.y_mm)
    radius = min(3*limit, ceil(hint.radius_mm*S))
    squares = []
    weight = 100 if hint.priority == "core" else 40
    for var, value in zip(xy, center):
        delta = var-round(value*S)
        distance = model.new_int_var(0, 2*limit, "anchor_distance")
        model.add_abs_equality(distance, delta)
        yield weight * distance
        square = model.new_int_var(0, (2*limit)**2, "anchor_sq")
        model.add_multiplication_equality(square, [delta, delta])
        squares.append(square)
    # Use the same integer lattice as the geometry constraints, including
    # rounding of off-grid hints. A legal seed bounds any necessary overflow.
    bound = (sum((round(x*S)-round(y*S))**2 for x, y in zip(site, center))
             if site else 8*limit**2)
    if bound <= radius**2:
        model.add(sum(squares) <= radius**2)
    else:
        excess = model.new_int_var(0, bound-radius**2, "anchor_excess_sq")
        model.add(sum(squares) <= radius**2 + excess)
        yield weight * excess


def _intervals(model, bounds, limit):
    intervals = []
    for start, end in zip(bounds[:2], bounds[2:]):
        size = model.new_int_var(1, 2*limit, "extent")
        intervals.append(model.new_interval_var(start, size, end, "courtyard"))
    return intervals


def _is_tht_component(comp) -> bool:
    return any(p.is_through_hole or p.hole_mm > 0 or p.layer_id == 11 for p in comp.pads)


def _constrain_geometry_dynamic(model, bounds, layers, is_bottom, components, obstacles, limit, frozen):
    """Side-aware 2D non-overlap with optional intervals for dynamic SMD parts and dual-side THT."""
    side_items = {"TOP": [], "BOTTOM": []}
    opt_intervals = {}
    static_intervals = {}
    groups = defaultdict(list)

    def include(side, rect, item):
        for shapes, items in groups[side]:
            if not any(rect.intersection(s).area > 1e-10 for s in shapes):
                shapes.append(rect)
                items.append(item)
                return
        groups[side].append(([rect], [item]))

    for i, rect in bounds.items():
        if i in is_bottom:
            top_iv, bot_iv = [], []
            for start, end in zip(rect[:2], rect[2:]):
                size = model.new_int_var(1, 2 * limit, "extent_dyn")
                top_iv.append(model.new_optional_interval_var(start, size, end, is_bottom[i].Not(), "dyn_top"))
                bot_iv.append(model.new_optional_interval_var(start, size, end, is_bottom[i], "dyn_bot"))
            opt_intervals[i] = {"TOP": top_iv, "BOTTOM": bot_iv}
            side_items["TOP"].append(top_iv)
            side_items["BOTTOM"].append(bot_iv)
        else:
            iv = _intervals(model, rect, limit)
            static_intervals[i] = iv
            tht = _is_tht_component(components[i])
            if i in frozen:
                if tht:
                    include("TOP", frozen[i], iv)
                    include("BOTTOM", frozen[i], iv)
                else:
                    include(layers[i], frozen[i], iv)
            else:
                if tht:
                    side_items["TOP"].append(iv)
                    side_items["BOTTOM"].append(iv)
                else:
                    side_items[layers[i]].append(iv)

    for rect, side, targets, margin, exceptions in obstacles:
        a, b, c, d = [round(v * S) for v in rect]
        gap = round(margin * S)
        if a >= c or b >= d:
            continue
        obstacle = [model.new_fixed_size_interval_var(lo - gap, hi - lo + 2 * gap, "obstacle")
                    for lo, hi in ((a, c), (b, d))]
        target_sides = (side,) if side else ("TOP", "BOTTOM")
        if targets or exceptions:
            for layer in target_sides:
                for cid in bounds:
                    if cid in exceptions or cid in frozen or (targets and cid not in targets):
                        continue
                    if cid in opt_intervals:
                        model.add_no_overlap_2d(*zip(obstacle, opt_intervals[cid][layer]))
                    elif layers[cid] == layer or _is_tht_component(components[cid]):
                        model.add_no_overlap_2d(*zip(obstacle, static_intervals[cid]))
        else:
            for layer in target_sides:
                include(layer, box(a - gap, b - gap, c + gap, d + gap), obstacle)

    for layer in ("TOP", "BOTTOM"):
        items = side_items[layer]
        for _, group in groups[layer] or [([], [])]:
            if len(items) + len(group) >= 2:
                model.add_no_overlap_2d(*zip(*items, *group))


def _constrain_geometry(model, bounds, layers, obstacles, limit, frozen):
    by_side = defaultdict(list)
    intervals = {}
    for i, rect in bounds.items():
        intervals[i] = _intervals(model, rect, limit)
        if i not in frozen:
            by_side[layers[i]].append(intervals[i])
    # Group mutually disjoint obstacles. Fixed-to-fixed intersections are
    # checked exactly, since rotated header envelopes can overlap empty space.
    groups = defaultdict(list)

    def include(side, rect, item):
        for shapes, items in groups[side]:
            if not any(rect.intersection(s).area > 1e-10 for s in shapes):
                shapes.append(rect)
                items.append(item)
                return
        groups[side].append(([rect], [item]))

    for i, rect in frozen.items():
        include(layers[i], rect, intervals[i])
    # Obstacles may intersect one another. Never impose mutual disjointness on them.
    for rect, side, targets, margin, exceptions in obstacles:
        a,b,c,d = [round(v*S) for v in rect]
        gap = round(margin*S)
        if a >= c or b >= d:
            continue
        obstacle = [model.new_fixed_size_interval_var(lo-gap, hi-lo+2*gap, "obstacle")
                    for lo, hi in ((a,c), (b,d))]
        for layer, items in by_side.items():
            if side and layer != side:
                continue
            if targets or exceptions:
                for cid, part in intervals.items():
                    if (layers[cid] == layer and cid not in exceptions and cid not in frozen
                            and (not targets or cid in targets)):
                        model.add_no_overlap_2d(*zip(obstacle, part))
            else:
                include(layer, box(a-gap,b-gap,c+gap,d+gap), obstacle)
    for layer, items in by_side.items():
        for _, group in groups[layer] or [([], [])]:
            model.add_no_overlap_2d(*zip(*items, *group))


def _seed_intent_residuals(board, contract, blocks, seed, seed_turns, layers, refs, *, include_ids=None):
    """Reconstruct world poses before testing residuals, including rigid members."""
    poses = pose_map(board, None)
    owners = {i: b.anchor for b in blocks if not b.fixed for i in b.offsets}
    for group in contract.module_groups:
        if group.mode == "rigid":
            _, template = _rigid_template(group, refs, poses)
            for i, p in template.items():
                poses[i].angle_deg = p.angle_deg
    for block in blocks:
        k = seed_turns[block.anchor]
        x, y = seed[block.anchor]
        for i, offset in block.offsets.items():
            dx, dy = _turns(*offset)[k]
            px, py = seed.get(i, (x+dx, y+dy))
            poses[i] = poses[i].model_copy(update=dict(x_mm=px, y_mm=py, layer=layers[i],
                                                       angle_deg=(poses[i].angle_deg+90*k)%360))
    result = _placement_residuals(board, contract, poses, refs, owners)
    # Original v2.0 callers unpacked a pair before intent IDs existed.
    if include_ids is None:
        include_ids = intent_trace_enabled(contract)
    return result if include_ids else result[:2]


def _placement_residuals(board, contract, poses, refs, owners):
    components = {c.id: c for c in board.components}
    dirty, electrical, ids = set(), set(), set()
    targets = []
    zones, gaps = zone_constraints(contract, contract.zone_hints, refs)
    outline = board.board_outline_bbox
    if outline:
        l, b, r, t = outline.bounds
        center = ((l+r)/2, (b+t)/2)
    for i, hints in zones.items():
        p = poses[i]
        for hint in hints:
            if zone_overflow(hint, p.x_mm, p.y_mm, center if outline else (p.x_mm, p.y_mm)) > 1e-9:
                dirty.add(i)
                ids.add(evaluation_id(hint, 0))
                if hint.zone_bbox:
                    targets.append(box(*hint.zone_bbox.bounds))
    packs = {group.pack_id: group.members for group in contract.module_groups}
    for hint in contract.zone_hints:
        if hint.flow_axis:
            axis, sign = direction(hint.flow_axis.upper())
            coord = ("x_mm", "y_mm")[axis]
            chain = [refs[r] for target in hint.targets for r in packs.get(target, [target]) if r in refs]
            if any(sign*(getattr(poses[j], coord)-getattr(poses[i], coord)) < -1e-9
                   for i, j in zip(chain, chain[1:])):
                dirty.update(chain)
                ids.add(evaluation_id(hint, 0))
    boxes = {}
    if gaps:
        rules = resolve_effective_rules(board, contract)
        half_gap = max(.20, board.default_clearance_mm, rules.native_contact_mm) / 2 + .002
        for i in gaps:
            shapes = [courtyard_world(components[i], poses[i])]
            shapes.extend(footprint_to_world(p.local_copper(), poses[i]).buffer(half_gap)
                          for p in components[i].pads)
            boxes[i] = unary_union(shapes).bounds
    for i, others in gaps.items():
        l, b, r, t = boxes[i]
        for j, gap in others.items():
            x, y, u, v = boxes[j]
            if max(l-u, x-r, b-v, y-t) < gap-1e-9:
                dirty.update((i, j))
                for hint in zones[i] + zones[j]:
                    _, links = zone_constraints(contract, [hint], refs)
                    if max(l-u, x-r, b-v, y-t) < links[i].get(j, -float("inf"))-1e-9:
                        ids.add(evaluation_id(hint, 0))

    def point(i, endpoint, net, pin=""):
        matches = [p for p in components[i].pads if p.net == net and (not pin or p.pad_number == pin)
                   and (not endpoint or not endpoint.pad_id or endpoint.pad_id == p.pad_id)]
        return pad_center_world(matches[0], poses[i]) if len(matches) == 1 else None

    for pair in contract.decoupling:
        a, b = pair.cap_endpoint, pair.target_endpoint
        i = a.comp_id if a else refs.get(pair.cap_ref)
        j = b.comp_id if b else refs.get(pair.target_ic)
        if i not in poses or j not in poses:
            continue
        cap = point(i, a, pair.power_net, a.pad_number if a else "")
        target = point(j, b, pair.power_net, b.pad_number if b else pair.target_pin)
        if cap is None or target is None or cap.distance(target) > pair.max_dist_mm+1e-9:
            electrical.update((i, j))
            ids.add(evaluation_id(pair, 0))
    if contract.diff_pairs:
        plan = PlacementPlanV2(poses=list(poses.values()))
        flow, _ = zone_constraints(contract, derive_urban_zone_hints(board, contract), refs)
        for pair in contract.diff_pairs:
            chain = [s.comp_id for s in pair.stages] or [refs[t] for t in pair.flow_chain if t in refs]
            axis = next((h.flow_axis.upper() for i in chain for h in flow[i] if h.flow_axis), "")
            if axis:
                d, sign = direction(axis)
                attr = ("x_mm", "y_mm")[d]
                for i, j in zip(chain, chain[1:]):
                    if sign*(getattr(poses[j], attr)-getattr(poses[i], attr)) < .1-1e-9:
                        electrical.update(chain)
                        ids.add(evaluation_id(pair, 0))
            for src, dst in zip(pair.stages, pair.stages[1:]):
                segment = pair.model_copy(update={"stages": [src, dst]})
                view = contract.model_copy(update={"diff_pairs": [segment]})
                nets = {pair.positive_net, pair.negative_net}
                if (evaluate_port_inversions(board, plan, view, nets).polarity_crossings
                        or port_face_misalignments(board, plan, view)):
                    electrical.update(chain)
                    ids.add(evaluation_id(pair, 0))
    if contract.intents or targets:
        bodies = {i: courtyard_world(components[i], p) for i, p in poses.items()}
    for index, item in enumerate(contract.intents):
        result = primitive_evaluation(item, board, poses, bodies)
        if result.status == "SATISFIED":
            continue
        ids.add(evaluation_id(item, index))
        dirty.update(result.violated_refs)
        if item.kind == "symmetry_array":
            members = [refs[m] for m in item.members]
            dirty.update(members)
            cx, cy = item.center_hint_mm or result.measured["center_mm"]
            px, py = (result.measured[f"pitch_{axis}_mm"] for axis in "xy")
            for i, (a, b) in zip(members, slots(item)):
                x, y, u, v = bodies[i].bounds
                tx, ty = cx+a*px, cy+b*py
                targets.append(box(tx-(u-x)/2, ty-(v-y)/2, tx+(u-x)/2, ty+(v-y)/2))
        elif item.kind == "spatial_relation":
            dirty.update(refs[m] for m in item.subject_refs + item.object_refs)
            if item.region_bbox:
                targets.append(box(*item.region_bbox.bounds))
        elif item.kind == "region_constraint":
            if item.owner_ref:
                dirty.add(refs[item.owner_ref])
            elif item.mode == "keepin":
                targets.append(box(*item.bbox.bounds) if item.bbox else Polygon(item.polygon_mm))
        elif item.kind == "current_loop":
            dirty.update(refs[e.comp_ref] for e in item.endpoints if e.comp_ref in refs)
        elif item.kind == "electrical_path":
            dirty.update(refs[r] for r in item.stages if r in refs)
        elif item.kind == "thermal_relation":
            dirty.update(refs[r] for r in item.heat_source_refs + item.sensitive_refs if r in refs)
            if item.thermal_zone_bbox:
                targets.append(box(*item.thermal_zone_bbox.bounds))
        elif item.kind == "ground_domain":
            dirty.update(refs[r] for r in item.member_refs if r in refs)
            if item.tie_ref and item.tie_ref in refs:
                dirty.add(refs[item.tie_ref])
            if item.bbox:
                targets.append(box(*item.bbox.bounds))
        elif item.kind == "height_region":
            targets.append(box(*item.bbox.bounds) if item.bbox else Polygon(item.polygon_mm))
        elif item.kind == "side_policy":
            dirty.update(refs[r] for r in item.comp_refs + item.require_same_side_with if r in refs)
    if targets:
        area = unary_union(targets)
        dirty.update(i for i in owners if area.distance(bodies[i]) <= 2.)
    return ({owners[i] for i in dirty | electrical if i in owners},
            {owners[i] for i in electrical if i in owners}, ids)


def _refine_electrical(model, request, original, layers, xy, rotations, *, soft=False):
    """Return electrical penalties. Standalone feasibility probes require zero penalty."""
    components = {c.id: c for c in request.board.components}
    penalties = []

    def point(e, offsets_only=False):
        i = e.comp_id
        pads = [p for p in components[i].pads if p.pad_number == e.pad_number and p.net == e.net
                and (not e.pad_id or p.pad_id == e.pad_id)]
        if len(pads) != 1:
            return None
        pose = original[i].model_copy(update={"layer": layers[i]})
        offsets = _pad_offsets(pads[0], pose, S)
        if offsets_only:
            return offsets
        return tuple(v + _select(rotations[i], axis) for v, axis in zip(xy[i], zip(*offsets)))

    # Match topology's signed projection on the moving centre-to-centre axis.
    for pair in request.contract.diff_pairs:
        for src, dst in zip(pair.stages, pair.stages[1:]):
            dx, dy = (v-u for u,v in zip(xy[src.comp_id], xy[dst.comp_id]))
            positive = model.new_bool_var("port_order")
            coincident = model.new_bool_var("coincident")
            misaligned = model.new_bool_var("misaligned_ports")
            penalties.append(100 * S * misaligned)
            model.add(dx == 0).only_enforce_if(coincident)
            model.add(dy == 0).only_enforce_if(coincident)
            for stage, direction in ((src, "out"), (dst, "in")):
                ends = [next((e for e in stage.endpoint_refs if e.role == f"diff_{pol}_{direction}"), None)
                        for pol in ("pos", "neg")]
                if not all(ends):
                    continue
                offsets = [point(e, offsets_only=True) for e in ends]
                if not all(offsets):
                    continue
                if soft:
                    face_away = model.new_bool_var("face_away")
                    penalties.append(5 * S * face_away)
                for bit, (a,b), (c,d) in zip(rotations[stage.comp_id], *offsets):
                    if soft and (a + c or b + d):
                        dot = dx * (a + c) + dy * (b + d)
                        model.add(dot >= 0 if direction == "out" else dot <= 0).only_enforce_if(
                            [bit, face_away.Not()])
                    if (a, b) == (c, d):
                        continue
                    projection = dx*(d-b)-dy*(c-a)
                    active = [bit, coincident.Not(), misaligned.Not()]
                    model.add(projection >= 1).only_enforce_if([*active, positive])
                    model.add(projection <= -1).only_enforce_if([*active, positive.Not()])

    for pair in request.contract.decoupling:
        if not pair.cap_endpoint or not pair.target_endpoint:
            continue
        a, b = point(pair.cap_endpoint), point(pair.target_endpoint)
        if a and b:
            # Inscribed octagon gives a conservative Euclidean proximity target.
            dx, dy = (u-v for u,v in zip(a,b))
            radius = floor(pair.max_dist_mm*S)-2
            excess = model.new_int_var(0, 10**9, "proximity_excess")
            missed = model.new_bool_var("proximity_missed")
            model.add(excess == 0).only_enforce_if(missed.Not())
            penalties.extend((10 * S * missed, excess))
            for x in (-dx, dx):
                for y in (-dy, dy):
                    model.add(1000*x + 415*y <= 1000*(radius + excess))
                    model.add(415*x + 1000*y <= 1000*(radius + excess))
    if not soft:
        model.add(sum(penalties) == 0)
    return penalties


def _density_terms(model, throats, xy, rotations, bounds, original, layers):
    for throat in throats:
        port = throat.port
        i = port.comp_id
        if i in xy:
            pose = original[i].model_copy(update={"layer": layers[i]})
            offsets = _pad_offsets(port.pad, pose, S)
            center = [v + _select(rotations[i], axis) for v, axis in zip(xy[i], zip(*offsets))]
        else:
            center = [round(v*S) for v in port.xy]
        radius = ceil(throat.demand_mm*S/2)
        missed = model.new_bool_var("escape_unreserved")
        for blocker in throat.blockers:
            alternatives = [missed]
            for axis, delta in enumerate(throat.delta):
                start = center[axis] + round(min(delta, 0)*S) - radius
                end = center[axis] + round(max(delta, 0)*S) + radius
                lo, hi = bounds[blocker][axis::2]
                for condition in (hi <= start, lo >= end):
                    outside = model.new_bool_var("outside_escape")
                    model.add(condition).only_enforce_if(outside)
                    alternatives.append(outside)
            # Paying the deficit always permits the original placement.
            model.add_bool_or(alternatives)
        yield 12 * ceil((throat.demand_mm - throat.supply_mm)*S) * missed


class NoLegalPlacement(ValueError):
    """No verified candidate survived this solve."""


class CPSATPlacementEngineV2(PlacementEngineV2):
    def describe(self):
        return EngineCapabilities(engine_name="cpsat_placer_v2", engine_version="0.3.0", role="placement",
                                  supports_polygon_regions=True, supports_typed_endpoints=True,
                                  supports_rigid_rotation=True, supports_benders_cuts=True, supports_local_window=True)

    def place(self, request, *, scope=None, corridor=None):
        board = request.board
        # A reroute may already have stripped all replaceable tracks. The
        # source snapshot distinguishes that case from a genuinely blank PCB.
        routed_source = board.source_snapshot and any(board.source_snapshot.source_layer_track_counts.values())
        if not any(c.silkscreen_bbox for c in board.components):
            return self._place(request, scope, corridor, True)
        components = {c.id: c for c in board.components}
        original = pose_map(board, None)
        if _rigid_template_has_silkscreen_overlap(board, request.contract, components, original):
            reason = "silkscreen overlap within a rigid template"
        elif scope is not None or not (board.tracks or routed_source):
            return self._place(request, scope, corridor, True)
        elif (request.mode != "fresh" and silkscreen_overlaps(components, original)
                and silkscreen_overlaps(components, pose_map(board, request.previous_placement))):
            reason = "existing silkscreen overlaps"
        else:
            try:
                return self._place(request, scope, corridor, True)
            except NoLegalPlacement as exc:
                reason = f"routed source has no legal placement with silkscreen expansion ({exc})"
        plan = self._place(request, scope, corridor, False)
        plan.warnings.append(f"Board packed without silkscreen expansion: {reason}")
        return plan

    def _place(self, request, scope, corridor, use_silkscreen):
        started = monotonic()
        board, contract = request.board, request.contract
        if contract.equity_waivers:
            contract = effective_contract(board, contract)
            request = request.model_copy(update={"contract": contract})
        scorer = PlacementScorer(request)
        contract = scorer.contract
        # Share the scorer's premise-checked permanent cuts with CP-SAT.
        request = scorer.request.model_copy(update={"contract": contract})
        refs = component_refs(board)
        components = {c.id: c for c in board.components}
        original = pose_map(board, None)
        previous = pose_map(board, request.previous_placement)
        fresh = request.mode == "fresh"
        movable_edges = {i for i, lock in scorer.mating.items()
                         if not lock.allow_courtyard_overhang and not request.local_window and scope is None}
        fixed = fixed_components(board, contract, movable_edges=movable_edges)
        unlocks = {refs[r] for r in request.rigid_edge_unlocks if r in refs}
        blocks = list(_blocks(request, refs, original, previous, unlocks, movable_edges=movable_edges))
        authorized = unlocks.copy()
        hints = {refs[h.comp_ref]: h for h in contract.anchor_hints if h.comp_ref in refs}
        movable_count = sum(not b.fixed for b in blocks)
        large = movable_count >= 20 and scope is None and not request.local_window
        construct = False
        if scope is None and not request.local_window and not unlocks:
            construct = bool(hints or (fresh and contract.intents)) or (large and not request.iteration and
                (fresh or not scorer.legal(PlacementPlanV2(poses=list(previous.values())))))
        # A non-cardinal source (e.g. diagonal header) cannot reach an absolute
        # cardinal lock by quarter turns. Rebase independent rotatable parts.
        for block in blocks:
            i = block.anchor
            if (i in hints and hints[i].angle_deg is not None and i not in scorer.mating
                    and not block.fixed and block.rotate and len(block.offsets) == 1
                    and original[i].angle_deg % 90):
                original[i].angle_deg = hints[i].angle_deg
        if scope is not None:
            blocks = [b for b in blocks if not b.fixed and b.offsets.keys() <= scope.members]
            if not 2 <= len(blocks) <= 4 or set().union(*(b.offsets for b in blocks)) != scope.members:
                raise NoLegalPlacement("Invalid local block selection")
            unlocks.intersection_update(scope.members)
        if request.local_window and not fresh:
            x0, y0, x1, y1 = request.local_window.bounds
            for block in blocks:
                if all(not (x0 <= previous[i].x_mm <= x1 and y0 <= previous[i].y_mm <= y1)
                       for i in block.offsets):
                    unlocks.difference_update(block.offsets)
        base = pose_map(board, None if fresh else request.previous_placement)
        for block in blocks:
            if fixed.intersection(block.offsets):
                for i in block.offsets:
                    base[i] = original[i]
        locked = {refs[k]: v for k,v in contract.layer_policy.locked_layers.items()}
        exempt = bottom_exemptions(board, contract, refs)
        layers = {}
        for i, p in base.items():
            top = contract.layer_policy.policy == "top_only" and i not in exempt
            layers[i] = locked.get(i, "BOTTOM" if i in exempt else "TOP" if top else p.layer)
            if top and layers[i] != "TOP":
                raise ValueError("Conflicting layer constraints")
        dynamic_side_ids: set[str] = set()
        side_policies = contract.side_policies
        if side_policies:
            block_of = {i: b for b in blocks for i in b.offsets}
            for pol in side_policies:
                allowed = set(pol.allowed_layers)
                if len(allowed) == 1:
                    only_side = next(iter(allowed))
                    for ref in pol.comp_refs:
                        cid = refs.get(ref)
                        if cid and cid not in locked and cid not in fixed:
                            layers[cid] = only_side
                elif {"TOP", "BOTTOM"} <= allowed:
                    for ref in pol.comp_refs:
                        cid = refs.get(ref)
                        if not cid:
                            continue
                        if _is_tht_component(components[cid]):
                            raise ValueError(f"H0_RULE_CONFLICT: SidePolicy cannot include THT component {ref}")
                        if cid in fixed or components[cid].locked or cid in locked:
                            raise ValueError(f"H0_RULE_CONFLICT: SidePolicy cannot include fixed/locked component {ref}")
                        if scope is not None and cid not in scope.members:
                            continue
                        blk = block_of.get(cid)
                        if blk is None or not blk.fixed:
                            dynamic_side_ids.add(cid)
            if len(dynamic_side_ids) > 15:
                raise ValueError("H0_RULE_CONFLICT: SidePolicy dynamic double-sided cap is 15 components")
            if dynamic_side_ids and contract.layer_policy.policy == "top_only":
                if not (dynamic_side_ids <= exempt):
                    raise ValueError("H0_RULE_CONFLICT: SidePolicy allows BOTTOM under top_only without waiver")
        body_local, pack_local, edge_bounds, shell = {}, {}, {}, {}
        body_local_alt, pack_local_alt, edge_bounds_alt = {}, {}, {}
        # Reserve half the inter-component clearance on each part. Keep the
        # larger board-edge allowance separate from component packing.
        half_gap = scorer.pad_gap / 2 + .002
        edge_gap = scorer.edge_gap + (.002 if board.native_rules else 0)
        # A fresh placement beside mechanical openings needs an escape
        # channel around the outer row of lands. Otherwise even a legal
        # packing can trap a return pad between a slot and the outline.
        if (not board.tracks and board.native_rules and board.native_rules.native_edge_mm
                and any(r.feature_role == "mechanical_obstacle" for r in board.geometry_regions)):
            edge_gap += board.default_track_width_mm + board.default_clearance_mm
        for i, c in components.items():
            if scope is not None and i not in scope.members:
                continue
            pose = original[i].model_copy(update={"x_mm": 0, "y_mm": 0, "layer": layers[i]})
            # Land patterns can extend well beyond the mechanical courtyard.
            shapes = [courtyard_world(c, pose)]
            if i in scorer.mating:
                shell[i] = _rotated_bounds(shapes[0].bounds)
            lands = [footprint_to_world(pad.local_copper(), pose).envelope for pad in c.pads]
            if lands:
                copper = unary_union(lands).envelope
                shapes.append(copper.buffer(half_gap).envelope)
                setback = scorer.edge_gap + .002 if i in shell else edge_gap
                edge_bounds[i] = _rotated_bounds(copper.buffer(setback).bounds)
            if fresh or not board.tracks:
                # When a mechanical opening closes one end of a narrow land,
                # leave space for a dog-bone at the other end. A neighbouring
                # courtyard packed flush here can make the land unreachable.
                openings = [r.projected(pose).polygon for r in board.geometry_regions
                            if r.footprint and r.footprint.comp_id == i
                            and r.feature_role == "mechanical_obstacle"]
                if openings:
                    reserve = board.default_via_diameter_mm + board.default_clearance_mm
                    for pad in c.pads:
                        if not pad.net or pad.is_through_hole:
                            continue
                        land = footprint_to_world(pad.local_copper(), pose)
                        for opening in openings:
                            if land.distance(opening) > board.default_via_diameter_mm / 2:
                                continue
                            x, y, u, v = land.bounds
                            if min(u-x, v-y) >= board.default_via_diameter_mm:
                                continue
                            if v-y > u-x:
                                dy = reserve if land.centroid.y > opening.centroid.y else -reserve
                                shapes.append(box(x, y+dy, u, v+dy))
                            elif u-x > v-y:
                                dx = reserve if land.centroid.x > opening.centroid.x else -reserve
                                shapes.append(box(x+dx, y, u+dx, v))
            body_local[i] = pack_local[i] = unary_union(shapes).bounds
            if use_silkscreen and c.silkscreen_bbox is not None:
                silk = silkscreen_world(c, pose)
                # Round printed edges outward on the solver's micron lattice.
                l, b, r, t = silk.bounds
                pack_local[i] = box(*body_local[i]).union(box(
                    floor(l*S)/S, floor(b*S)/S, ceil(r*S)/S, ceil(t*S)/S)).bounds
            if i in dynamic_side_ids:
                alt_pose = original[i].model_copy(update={"x_mm": 0, "y_mm": 0, "layer": "BOTTOM"})
                alt_shapes = [courtyard_world(c, alt_pose)]
                alt_lands = [footprint_to_world(pad.local_copper(), alt_pose).envelope for pad in c.pads]
                if alt_lands:
                    alt_copper = unary_union(alt_lands).envelope
                    alt_shapes.append(alt_copper.buffer(half_gap).envelope)
                    setback = scorer.edge_gap + .002 if i in shell else edge_gap
                    edge_bounds_alt[i] = _rotated_bounds(alt_copper.buffer(setback).bounds)
                body_local_alt[i] = pack_local_alt[i] = unary_union(alt_shapes).bounds
                if use_silkscreen and c.silkscreen_bbox is not None:
                    alt_silk = silkscreen_world(c, alt_pose)
                    al, ab, ar, at = alt_silk.bounds
                    pack_local_alt[i] = box(*body_local_alt[i]).union(box(
                        floor(al*S)/S, floor(ab*S)/S, ceil(ar*S)/S, ceil(at*S)/S)).bounds
                # Ensure primary body_local/pack_local/edge_bounds represent TOP for dynamic parts.
                if layers[i] != "TOP":
                    top_pose = original[i].model_copy(update={"x_mm": 0, "y_mm": 0, "layer": "TOP"})
                    top_shapes = [courtyard_world(c, top_pose)]
                    top_lands = [footprint_to_world(pad.local_copper(), top_pose).envelope for pad in c.pads]
                    if top_lands:
                        top_copper = unary_union(top_lands).envelope
                        top_shapes.append(top_copper.buffer(half_gap).envelope)
                        setback = scorer.edge_gap + .002 if i in shell else edge_gap
                        edge_bounds[i] = _rotated_bounds(top_copper.buffer(setback).bounds)
                    body_local[i] = pack_local[i] = unary_union(top_shapes).bounds
                    if use_silkscreen and c.silkscreen_bbox is not None:
                        top_silk = silkscreen_world(c, top_pose)
                        tl, tb, tr, tt = top_silk.bounds
                        pack_local[i] = box(*body_local[i]).union(box(
                            floor(tl*S)/S, floor(tb*S)/S, ceil(tr*S)/S, ceil(tt*S)/S)).bounds
        outline = scorer.outline
        if outline is None:
            extent = 10 + max((abs(v) for p in base.values() for v in (p.x_mm,p.y_mm)), default=0)
            outline = box(-extent, -extent, extent, extent)
        # Already reserved half_gap in the packing boxes. Notches and internal
        # cutouts need the remaining setback, as does the coarse seed.
        margin = max(0., edge_gap - half_gap) if edge_bounds else 0.
        avoid = list(region_obstacles(board, contract, outline, scorer.cutouts, refs, edge_margin=margin))
        neighbours = []
        if scope is not None:
            # Frozen footprints are obstacles, with no rotation, grid or objective variables.
            window = box(*request.local_window.bounds)
            avoid = [o for o in avoid if (not o.target_ids or o.target_ids & scope.members)
                     and window.intersects(box(*o.bounds).buffer(o.margin))]
            for i in sorted(components.keys() - scope.members):
                c, pose = components[i], base[i]
                shapes = [packing_footprint_world(c, pose, include_silkscreen=use_silkscreen)]
                shapes.extend(footprint_to_world(p.local_copper(), pose).buffer(half_gap) for p in c.pads)
                rect = unary_union(shapes).envelope
                if rect.intersects(window):
                    neighbours.append(Obstacle(rect.bounds, pose.layer, frozenset(), 0))
        seed, seed_turns = {}, {}
        if construct:
            seed, seed_turns = hierarchical_seed(
                scorer, blocks, components, original, layers, outline, avoid,
                {i: _rotated_bounds(rect) for i, rect in pack_local.items()}, edge_bounds, shell, hints,
                body_variants={i: _rotated_bounds(rect) for i, rect in body_local.items()})
        if fresh and not seed and not hints:
            seed = pack_seed(request, blocks, components, layers, outline, avoid, pack_local, refs,
                             body_bounds=body_local)
        polish = large and bool(seed_turns)
        residuals, electrical_residuals, residual_ids = set(), set(), set()
        if polish:
            residuals, electrical_residuals, residual_ids = _seed_intent_residuals(
                board, contract, blocks, seed, seed_turns, layers, refs, include_ids=True)
        pinned = {b.anchor for b in blocks if polish and not b.fixed
                  and b.anchor not in residuals and not hints.keys() & b.offsets.keys()}
        macros = {b.anchor for b in blocks if len(b.offsets) > 1 or len(components[b.anchor].pads) > 3}

        def metrics(plan):
            frozen = (initial_pins if plan is pinned_candidate else pinned) & macros
            result = dict(frozen_by_solver=len(frozen), unfrozen_for_residuals=len(residuals))
            if intent_trace_enabled(contract) or residuals or request.local_window or status == cp.UNKNOWN:
                result.update(frozen_comp_ids=sorted(i for b in blocks if b.anchor in frozen for i in b.offsets),
                              unfrozen_comp_ids=sorted(i for b in blocks if b.anchor in residuals for i in b.offsets),
                              residual_intent_ids=sorted(residual_ids), polish_active=polish, seeded=bool(seed_turns),
                              global_infeasibility_proven=False)
            return result

        # A coarse grid relative to each source pose can make exact alignment
        # or a sensitive offset impossible even when the board has ample room.
        precise = {refs[m] for a in contract.symmetry_arrays for m in a.members}
        for rule in contract.spatial_relations:
            if rule.relation == "align" and rule.tolerance_mm < .1:
                precise.update(refs[m] for m in rule.subject_refs + rule.object_refs)
        pitch = 50 if request.local_window and not fresh else 100
        model = cp.CpModel()
        if pinned:
            freeze = model.new_bool_var("polish")
            model.add_assumption(freeze)
        limit = ceil((max(map(abs, outline.bounds)) + 100)*S)
        xy, rotations, bounds, shifts, anchors = {}, {}, {}, {}, {}
        decisions = defaultdict(list)
        frozen = {}
        packing_bounds = {}
        is_bottom: dict[str, cp.IntVar] = {}
        costs = []
        if dynamic_side_ids:
            for cid in sorted(dynamic_side_ids):
                var = model.new_bool_var(f"is_bottom:{cid}")
                model.add_hint(var, 1 if base[cid].layer == "BOTTOM" else 0)
                is_bottom[cid] = var
            for pol in side_policies:
                if not ({"TOP", "BOTTOM"} <= set(pol.allowed_layers)):
                    continue
                dyn_refs = [refs[r] for r in pol.comp_refs if refs.get(r) in is_bottom]
                pen = round(pol.bottom_penalty * S)
                for cid in dyn_refs:
                    if pen > 0:
                        costs.append(pen * (is_bottom[cid] if pol.prefer_layer == "TOP" else (1 - is_bottom[cid])))
                    for other_ref in pol.require_same_side_with:
                        other = refs.get(other_ref)
                        if not other or other == cid:
                            continue
                        if other in is_bottom:
                            model.add(is_bottom[cid] == is_bottom[other])
                        else:
                            model.add(is_bottom[cid] == (1 if layers[other] == "BOTTOM" else 0))
            for block in blocks:
                members_dyn = [i for i in block.offsets if i in is_bottom]
                for other in members_dyn[1:]:
                    model.add(is_bottom[other] == is_bottom[members_dyn[0]])
        for block in blocks:
            anchor = block.anchor
            a = base[anchor]
            turn = seed_turns.get(anchor, round((a.angle_deg-original[anchor].angle_deg)/90) % 4)
            bits = tuple(model.new_bool_var(f"{anchor}:{90*k}") for k in range(4))
            decisions[anchor].extend(bits)
            if scope is not None:
                costs.append(2 * pitch * (1 - bits[turn]))
            model.add_exactly_one(bits)
            if anchor in pinned:
                model.add(bits[turn] == 1).only_enforce_if(freeze)
            if block.fixed or not block.rotate:
                model.add(bits[turn if block.fixed else 0] == 1)
            for k, bit in enumerate(bits):
                model.add_hint(bit, int(k == turn))
            coords = []
            normal_axes = {EDGES.index(scorer.mating[i].edge) % 2 for i in block.offsets if i in shell}
            for axis, (value, hint) in enumerate(zip((a.x_mm,a.y_mm), seed.get(anchor,(a.x_mm,a.y_mm)))):
                if block.fixed:
                    coords.append(round(value*S))
                else:
                    step = 1 if axis in normal_axes or precise.intersection(block.offsets) else pitch
                    grid = model.new_int_var(-limit//step, limit//step, "grid")
                    decisions[anchor].append(grid)
                    origin = round(hint*S) % step if seed_turns else 0 if fresh else round(value*S) % step
                    model.add_hint(grid, round((hint*S-origin)/step))
                    coords.append(grid*step+origin)
                    if anchor in pinned:
                        # Pin the macro skeleton and polish passive neighbourhoods.
                        span = 0 if anchor in macros else 500
                        model.add_linear_constraint(coords[-1], round(hint*S)-span,
                                                    round(hint*S)+span).only_enforce_if(freeze)
            anchors[anchor] = coords
            for i, (dx,dy) in block.offsets.items():
                rotations[i] = bits
                policy = scorer.mobility.get(i)
                tolerance = block.tolerance
                if policy and policy.max_drift_mm is not None:
                    tolerance = min(tolerance, policy.max_drift_mm)
                shifts[i] = _edge_shift(model, tolerance, pitch) if i in unlocks else (0,0)
                xy[i] = tuple(model.new_int_var(-limit,limit,i) for _ in range(2))
                for axis, var in enumerate(xy[i]):
                    if policy and policy.allowed_translation_region:
                        region = policy.allowed_translation_region.bounds
                        model.add_linear_constraint(var, round(region[axis]*S), round(region[axis+2]*S))
                    if block.fixed and i not in unlocks:
                        model.add(var == round((base[i].x_mm,base[i].y_mm)[axis]*S))
                    else:
                        offset = _select(bits, [round(v[axis]*S) for v in _turns(dx,dy)])
                        model.add(var == coords[axis]+offset+shifts[i][axis])
                    if not fresh and not construct and (not block.fixed or i in unlocks):
                        displacement = model.new_int_var(0, 2*limit, "motion")
                        model.add_abs_equality(displacement, var-round((base[i].x_mm,base[i].y_mm)[axis]*S))
                        costs.append(displacement)
                if i in hints and not block.fixed:
                    h = hints[i]
                    weight = 100 if h.priority == "core" else 40
                    if h.angle_deg is not None and i not in shell and block.rotate:
                        preferred = round((h.angle_deg-original[i].angle_deg)/90) % 4
                        if h.lock_rotation:
                            model.add(bits[preferred] == 1)
                        else:
                            costs.append(weight * S * (1-bits[preferred]))
                    costs.extend(_anchor_terms(model, xy[i], h, seed.get(i), limit))
                if policy and policy.max_drift_mm is not None:
                    # Source-relative disk, including any previous moves and group translation.
                    radius = ceil(policy.max_drift_mm * S) + 1
                    squares = []
                    for var, start in zip(xy[i], (original[i].x_mm, original[i].y_mm), strict=True):
                        delta = var - round(start * S)
                        square = model.new_int_var(0, radius**2, "drift_sq")
                        model.add_multiplication_equality(square, [delta, delta])
                        squares.append(square)
                    model.add(sum(squares) <= radius**2)
                variants = _rotated_bounds(body_local[i])
                packed = _rotated_bounds(pack_local[i])
                if i in shell:
                    j = EDGES.index(scorer.mating[i].edge)
                    sign = 1 if j < 2 else -1
                    for k, bit in enumerate(bits):
                        facing = opening_edge(components[i], original[i].angle_deg + k*90, layers[i])
                        if (facing is not None and facing != j) or (facing is None and k):
                            model.add(bit == 0)
                        if not block.fixed:
                            # Quantize toward the interior so the physical face never crosses the edge.
                            target = ceil(sign * (outline.bounds[j] - shell[i][k][j]) * S)
                            model.add(sign * xy[i][j%2] == target).only_enforce_if(bit)
                if block.fixed and i not in unlocks:
                    frozen[i] = box(*(round(v*S)+round((base[i].x_mm, base[i].y_mm)[j%2]*S)
                                      for j,v in enumerate(packed[turn])))
                bounds[i] = tuple(model.new_int_var(-limit,limit,"bound") for _ in range(4))
                if i in is_bottom:
                    alt_variants = _rotated_bounds(body_local_alt[i])
                    for j, edge in enumerate(bounds[i]):
                        model.add(edge == xy[i][j%2] + _select(bits,[round(v[j]*S) for v in variants])).only_enforce_if(is_bottom[i].Not())
                        model.add(edge == xy[i][j%2] + _select(bits,[round(v[j]*S) for v in alt_variants])).only_enforce_if(is_bottom[i])
                        if not block.fixed or i in unlocks:
                            sign = 1 if j < 2 else -1
                            model.add(sign*edge >= sign*round(outline.bounds[j]*S))
                            if i in edge_bounds and scorer.outline is not None:
                                offsets = [round(v[j]*S) for v in edge_bounds[i]]
                                model.add(sign*(xy[i][j%2] + _select(bits, offsets))
                                          >= sign*round(outline.bounds[j]*S)).only_enforce_if(is_bottom[i].Not())
                            if i in edge_bounds_alt and scorer.outline is not None:
                                alt_offsets = [round(v[j]*S) for v in edge_bounds_alt[i]]
                                model.add(sign*(xy[i][j%2] + _select(bits, alt_offsets))
                                          >= sign*round(outline.bounds[j]*S)).only_enforce_if(is_bottom[i])
                            if scope is not None:
                                model.add(sign*edge >= ceil(sign*request.local_window.bounds[j]*S))
                    packing_bounds[i] = bounds[i]
                    if packed != variants or pack_local_alt[i] != body_local_alt[i]:
                        alt_packed = _rotated_bounds(pack_local_alt[i])
                        packing_bounds[i] = tuple(model.new_int_var(-limit, limit, "pack") for _ in range(4))
                        for j, edge in enumerate(packing_bounds[i]):
                            model.add(edge == xy[i][j%2] + _select(bits, [round(v[j]*S) for v in packed])).only_enforce_if(is_bottom[i].Not())
                            model.add(edge == xy[i][j%2] + _select(bits, [round(v[j]*S) for v in alt_packed])).only_enforce_if(is_bottom[i])
                else:
                    for j, edge in enumerate(bounds[i]):
                        model.add(edge == xy[i][j%2] + _select(bits,[round(v[j]*S) for v in variants]))
                        if not block.fixed or i in unlocks:
                            sign = 1 if j < 2 else -1
                            model.add(sign*edge >= sign*round(outline.bounds[j]*S))
                            if i in edge_bounds and scorer.outline is not None:
                                offsets = [round(v[j]*S) for v in edge_bounds[i]]
                                model.add(sign*(xy[i][j%2] + _select(bits, offsets))
                                          >= sign*round(outline.bounds[j]*S))
                            if scope is not None:
                                model.add(sign*edge >= ceil(sign*request.local_window.bounds[j]*S))
                    packing_bounds[i] = bounds[i]
                    if packed != variants:
                        packing_bounds[i] = tuple(model.new_int_var(-limit, limit, "pack") for _ in range(4))
                        for j, edge in enumerate(packing_bounds[i]):
                            model.add(edge == xy[i][j%2] + _select(bits, [round(v[j]*S) for v in packed]))
        for i in shell:
            lock = scorer.mating[i]
            j = EDGES.index(lock.edge)
            rect = list(packing_bounds[i])
            rect[j] += (-1 if j < 2 else 1) * ceil(lock.mating_clearance_mm * S)
            packing_bounds[i] = tuple(rect)
        if is_bottom:
            if avoid and pack_local != body_local:
                _constrain_geometry_dynamic(
                    model, {i: rect for i, rect in bounds.items() if i not in frozen},
                    layers, is_bottom, components, avoid, limit, {},
                )
                avoid = []
            _constrain_geometry_dynamic(
                model, packing_bounds, layers, is_bottom, components, avoid + neighbours, limit, frozen,
            )
        else:
            if avoid and pack_local != body_local:
                # The outline's notches and cutouts constrain bodies, not ink.
                _constrain_geometry(model, {i: rect for i, rect in bounds.items() if i not in frozen},
                                    layers, avoid, limit, {})
                avoid = []
            _constrain_geometry(model, packing_bounds, layers, avoid + neighbours, limit, frozen)
        if corridor is not None:
            corridor.constrain(model, bounds)
            # Supply constant poses for frozen electrical partners.
            fixed_xy = {i: (round(p.x_mm*S), round(p.y_mm*S)) for i, p in base.items() if i not in xy}
            turns = {i: round((base[i].angle_deg-original[i].angle_deg)/90) % 4 for i in fixed_xy}
            fixed_rot = {i: tuple(int(k == turn) for k in range(4)) for i, turn in turns.items()}
            linked = [pair for pair in contract.decoupling if any(
                end and end.comp_id in xy for end in (pair.cap_endpoint, pair.target_endpoint))]
            electrical = contract.model_copy(update=dict(decoupling=linked, diff_pairs=[]))
            _refine_electrical(model, request.model_copy(update=dict(contract=electrical)),
                               original, layers, xy | fixed_xy, rotations | fixed_rot)
        movable = bounds.keys() - frozen.keys()
        if movable and corridor is None and not request.ablation.get("ablate_density_cuts"):
            poses = {i: p.model_copy(update={"layer": layers[i]}) for i, p in base.items()}
            throats = escape_throats(request, poses, outline, scorer.cutouts, movable)
            costs.extend(_density_terms(model, throats, xy, rotations, bounds, original, layers))
        if scope is None:
            _exclude(model, request, xy, rotations, original)
            costs.extend(objective_terms(model, request, xy, rotations, bounds, S, layers=layers))
        else:
            _exclude(model, request, xy, rotations, original, fixed=base, exclusions=scope.exclusions)
            for first, other in scope.sync_pairs:
                mismatch = model.new_bool_var("rotation_mismatch")
                for left, right in zip(rotations[first], rotations[other]):
                    model.add(left == right).only_enforce_if(mismatch.Not())
                costs.append(limit * mismatch)
        costs.extend(placement_intent_terms(model, request, original, base, layers, xy, rotations, outline, S,
                                            is_bottom=is_bottom or None))
        # A large solve can consume the whole budget. Include electrical
        # residuals in its first objective rather than relying on spare time.
        if electrical_residuals:
            costs.extend(100 * term for term in _refine_electrical(
                model, request, original, layers, xy, rotations, soft=True))
        model.minimize(sum(costs))
        solver = cp.CpSolver()
        params = solver.parameters
        params.num_search_workers = 1
        params.random_seed = request.seed
        params.max_time_in_seconds = request.time_budget_s or 2.5
        if scope is not None:
            params.max_time_in_seconds -= monotonic() - started
            if params.max_time_in_seconds <= 0:
                raise NoLegalPlacement("Local placement deadline")
        params.max_deterministic_time = .25
        if large and params.max_time_in_seconds >= 10:
            params.max_deterministic_time = min(params.max_time_in_seconds/5, movable_count/15)
        if polish:
            available = params.max_time_in_seconds - (monotonic()-started)
            # Leave a budget for a full-model retry when the seed has unresolved goals.
            params.max_time_in_seconds = min(4., max(.01, available * (.65 if pinned and residual_ids else 1)))
        params.cp_model_probing_level = 0
        params.linearization_level = 0
        status = solver.solve(model)
        if status == cp.MODEL_INVALID:
            raise ValueError(model.validate())
        solved = status in (cp.FEASIBLE, cp.OPTIMAL)

        def extract(use_solver):
            poses = dict(base)
            for block in blocks:
                anchor = block.anchor
                a = base[anchor]
                if use_solver:
                    k = next(k for k, bit in enumerate(rotations[anchor]) if solver.value(bit))
                    x,y = ((solver.value(v)/S for v in anchors[anchor]) if not block.fixed else (a.x_mm,a.y_mm))
                else:
                    k = seed_turns.get(anchor, 0)
                    x,y = seed.get(anchor, (a.x_mm,a.y_mm))
                for i, offset in block.offsets.items():
                    if block.fixed and i not in unlocks:
                        continue
                    dx,dy = _turns(*offset)[k]
                    u,v = (solver.value(s)/S for s in shifts[i]) if use_solver else (0,0)
                    side = ("BOTTOM" if solver.value(is_bottom[i]) else "TOP") if (use_solver and i in is_bottom) else layers[i]
                    poses[i] = original[i].model_copy(update=dict(
                        x_mm=x+dx+u, y_mm=y+dy+v, layer=side, angle_deg=(original[i].angle_deg+90*k)%360))
            return PlacementPlanV2(poses=list(poses.values()))

        reports = {}

        def report_for(plan):
            # Cache only actual candidates, never the many transient rounding probes.
            key = id(plan)
            if key not in reports:
                report = audit_board_v2(board, plan, contract=contract, rigid_edge_unlocks=authorized)
                if not any(plan is candidate for candidate in candidates) and plan is not refined:
                    return report
                reports[key] = report
            return reports[key]

        def verified(plan):
            baseline = scope.source_audit if scope is not None else None
            if use_silkscreen and silkscreen_overlaps(components, pose_map(board, plan), movable):
                return False
            if not scorer.legal(plan, authorized, source_audit=baseline):
                return False
            if board.tracks or board.vias or any(r.is_filled and r.kind == "copper_zone"
                                                 for r in board.geometry_regions):
                audit = report_for(plan)
                if baseline is not None:
                    changes = audit.compare_defects(baseline)
                    return not changes.new and not changes.worsened
                return not audit.lexicographic_key()[0]
            return True

        refined = None
        elapsed = solver.wall_time
        candidates = [extract(True)] if solved else []
        initial_pins = pinned.copy()
        pinned_candidate = candidates[0] if pinned and solved else None
        if pinned:
            owners = {i: b.anchor for b in blocks if not b.fixed for i in b.offsets}
            remaining_ids = set()
            if solved and residual_ids:
                _, _, remaining_ids = _placement_residuals(board, contract, pose_map(board, candidates[0]),
                                                           refs, owners)
            if not solved or remaining_ids & residual_ids or not verified(candidates[0]):
                # Drop *all* polish assumptions, keeping the same exact geometry and hard rules.
                model.clear_assumptions()
                model.add(freeze == 0)
                pinned.clear()
                params.max_time_in_seconds = max(.01, (request.time_budget_s or 2.5) - (monotonic()-started))
                status = solver.solve(model)
                elapsed += solver.wall_time
                if status == cp.MODEL_INVALID:
                    raise ValueError(model.validate())
                if status in (cp.FEASIBLE, cp.OPTIMAL):
                    solved = True
                    candidates.insert(0, extract(True))
        # Reserve a short second search for the electrically critical neighbourhood.
        # Fix unrelated blocks and bound base-cost degradation.
        if solved and not request.local_window and not request.target_nets and not polish:
            critical = {e.comp_id for p in contract.decoupling for e in (p.cap_endpoint, p.target_endpoint)
                        if e}
            critical.update(s.comp_id for p in contract.diff_pairs for s in p.stages)
            remaining = params.max_time_in_seconds - elapsed
            if critical and remaining > .1:
                if not fresh:
                    # Leave room to turn an interposed stage by including adjacent components.
                    points = [(base[s.comp_id].x_mm, base[s.comp_id].y_mm)
                              for pair in contract.diff_pairs for s in pair.stages[1:-1]]
                    critical.update(i for i,p in base.items() if any(
                        abs(p.x_mm-x) <= 5 and abs(p.y_mm-y) <= 5 for x,y in points))
                critical.update(b.anchor for b in blocks if critical.intersection(b.offsets))
                model.clear_hints()
                for anchor, variables in decisions.items():
                    for var in variables:
                        if anchor not in critical:
                            model.add(var == solver.value(var))
                        else:
                            model.add_hint(var, solver.value(var))
                penalties = _refine_electrical(model, request, original, layers, xy, rotations, soft=True)
                incumbent_obj = round(solver.objective_value)
                delta = max(500, round(.02 * abs(incumbent_obj)))
                model.add(sum(costs) <= incumbent_obj + delta)
                # Keep even the unconstrained slack domains inside CP-SAT's
                # integer objective range when many capacitors share a rail.
                weight = min(abs(incumbent_obj) + delta + 1, 10**6)
                model.minimize(sum(costs) + weight * sum(penalties))
                params.max_time_in_seconds = remaining
                params.max_deterministic_time = .12
                refined_status = solver.solve(model)
                if refined_status == cp.MODEL_INVALID:
                    raise ValueError(model.validate())
                if refined_status in (cp.FEASIBLE, cp.OPTIMAL):
                    refined = extract(True)
                    refined_obj = solver.value(sum(costs))
                elapsed += solver.wall_time
        if (fresh or seed_turns) and all(b.fixed or b.anchor in seed for b in blocks):
            candidates.append(extract(False))
        if not fresh and scope is None and not hints:
            candidates.append(PlacementPlanV2(poses=list(base.values())))
        def quality(plan):
            ports = evaluate_port_inversions(board, plan, contract)
            passed = sum(item.geom_pass for item in report_for(plan).decoupling_reports)
            return (ports.polarity_crossings, ports.inversions, -passed,
                    port_face_misalignments(board, plan, contract), round(scorer.hpwl(scorer.positions(plan)), 9))

        if refined is not None:
            incumbent = candidates[0]
            incumbent_ok = verified(incumbent)
            if verified(refined) and not report_for(refined).lexicographic_key()[0]:
                if not incumbent_ok or (
                    report_for(refined).lexicographic_key()[1] <= report_for(incumbent).lexicographic_key()[1]
                    and (quality(refined), refined_obj) <= (quality(incumbent), incumbent_obj)
                ):
                    candidates[0] = refined

        # Polishing can push a bypass outside its Euclidean radius. Keep a
        # better seed available, with anchor overflow still taking precedence.
        if polish and not board.tracks and contract.decoupling and len(candidates) > 1:
            candidates.sort(key=lambda plan: -sum(d.geom_pass for d in report_for(plan).decoupling_reports))
        if hints and seed_turns:
            def overflow(plan):
                poses = pose_map(board, plan)
                return sum((2 if h.priority == "core" else 1) * max(0., hypot(
                    poses[i].x_mm-h.x_mm, poses[i].y_mm-h.y_mm) - h.radius_mm)
                           for i, h in hints.items())

            candidates.sort(key=overflow)
        for index, plan in enumerate(candidates):
            if verified(plan):
                plan.engine_name = self.describe().engine_name
                plan.metrics.update(metrics(plan))
                plan.iteration = request.iteration
                plan.score = scorer.hpwl(scorer.positions(plan))
                plan.score_breakdown = {"cp_seconds": elapsed, "placement_seconds": monotonic()-started}
                if index or not solved:
                    plan.warnings.append(f"Verified fallback after {solver.status_name(status)}")
                return plan
        # A rounded offset can move an edge across a polygon by a fraction of
        # a micron. Translate the whole affected block, preserving its template.
        if candidates and solved and scope is None:
            trial = candidates[0]
            report = audit_board_v2(board, trial, contract=contract, rigid_edge_unlocks=authorized)
            affected = set(report.out_of_board_comps)
            affected.update(i["comp_id"] for i in report.component_keepout_violations)
            affected.update(i for pair in report.overlap_pairs for i in pair)
            for block in blocks:
                if block.fixed or not affected.intersection(block.offsets):
                    continue
                for delta in (.002, .01, .04):
                    for dx, dy in ((delta,0), (-delta,0), (0,delta), (0,-delta)):
                        repaired = translate(trial, block.offsets, dx, dy)
                        if verified(repaired):
                            repaired.engine_name = self.describe().engine_name
                            repaired.metrics.update(metrics(repaired))
                            repaired.iteration = request.iteration
                            repaired.score = scorer.hpwl(scorer.positions(repaired))
                            repaired.warnings.append(f"Repaired rounding at {block.anchor} by {delta} mm")
                            return repaired
        raise NoLegalPlacement(f"No verified legal placement ({solver.status_name(status)})")
