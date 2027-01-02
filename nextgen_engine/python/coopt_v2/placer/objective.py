"""Integer objective terms for joint placement, in solver units per mm."""
from collections import defaultdict
from itertools import pairwise, product
from math import cos, radians, sin
import re

from cpco.pack.clustering import classify_component, is_ground_net, is_power_net

from ..protocol.rules import dedicated_plane_nets
from .._geometry import courtyard_world, pad_center_world
from ..planner.placement import component_refs, pose_map
from ..planner.topology import _port_map, _stage_chords, _tree_chords, count_inversions
from ..planner.urban import derive_urban_zone_hints
from .halo import compute_routing_halos_mm
from .intent_terms import primitive_terms


def _halo_terms(model, board, contract, poses, bounds, scale):
    # Shrink each side independently so a tight neighbor only costs space on its side.
    halos = compute_routing_halos_mm(board, contract)
    # Never turn a legal interlock between polygonal courtyards into a
    # mandatory AABB separation (e.g. a 45-degree header beside resistors).
    rectangles = []
    for c in board.components:
        geometry = courtyard_world(c, poses[c.id])
        if geometry.equals(geometry.envelope):
            rectangles.append(c.id)
    for layer in ("TOP", "BOTTOM"):
        boxes = [cid for cid in rectangles if poses[cid].layer == layer]
        if len(boxes) < 2 or not any(halos[c] for c in boxes):
            continue
        axes = ([], [])
        for cid in boxes:
            target = round(halos[cid] * scale)
            for axis, intervals in enumerate(axes):
                r_lo = r_hi = 0
                if target > 0:
                    r_lo = model.new_int_var(0, target, f"escape:{cid}:{axis}:low")
                    r_hi = model.new_int_var(0, target, f"escape:{cid}:{axis}:high")
                    yield 6 * (target - r_lo)
                    yield 6 * (target - r_hi)
                low, high = bounds[cid][axis::2]
                left = model.new_int_var(-10**8, 10**8, "")
                right = model.new_int_var(-10**8, 10**8, "")
                width = model.new_int_var(1, 2 * 10**8, "")
                model.add(left == low - r_lo)
                model.add(right == high + r_hi)
                intervals.append(model.new_interval_var(left, width, right, ""))
        model.add_no_overlap_2d(*axes)


def _pad_offsets(pad, pose, scale):
    x, y = pad.rel_x_mm + pad.copper_offset_x_mm, pad.rel_y_mm + pad.copper_offset_y_mm
    if pose.layer == "BOTTOM":
        x = -x
    theta = radians(pose.angle_deg)
    a = round(scale * (x * cos(theta) - y * sin(theta)))
    b = round(scale * (x * sin(theta) + y * cos(theta)))
    return ((a, b), (-b, a), (-a, -b), (b, -a))


def placement_intent_terms(model, request, original, base, layers, xy, rotations, outline, scale,
                           *, is_bottom=None):
    if not (request.contract.intents or request.contract.component_keepouts):
        return []
    return primitive_terms(model, request, original, base, layers, xy, rotations, outline,
                           component_refs(request.board), scale, _pad_offsets, is_bottom=is_bottom)


def _orientation_terms(model, request, poses, rotations, xy, positions, offsets, scale):
    ports = _port_map(request.board, poses, request.target_nets, request.target_endpoints)
    explicit = set()
    links = defaultdict(dict)
    for _, source, target, chords in _stage_chords(request.contract, ports):
        for net, a, b in chords:
            explicit.add(net)
            links[a.comp_id, b.comp_id][net] = a.key, b.key
        if len(chords) != 2:
            continue
        # Crossing segments have no separating supporting line. For either
        # chord, the opposite pads' signed areas are linear once the local
        # pad vector at each end has been selected by its rotation literal.
        pair = [(a.key, b.key) for _, a, b in chords]
        crossed = model.new_bool_var("polarity")
        alternatives = [crossed]
        for start, end in pair:
            dx, dy = [v-u for u, v in zip(positions[start], positions[end])]
            opposite = pair[1] if pair[0] == (start, end) else pair[0]
            for sign in (-1, 1):
                separates = model.new_bool_var("")
                alternatives.append(separates)
                for p, q in zip((start, end), opposite):
                    for r, (x, y), (u, v) in zip(rotations[p[0]], offsets[p], offsets[q]):
                        model.add(sign * (dx*(v-y) - dy*(u-x)) >= 0).only_enforce_if([separates, r])
        model.add_bool_or(alternatives)
        yield 10000 * scale * crossed

    # Precompute all orientation pairs on the same Prim neighbour graph and
    # reference chord directions used by planner.topology.
    for net, group in ports.items():
        if net in explicit:
            continue
        for a, b in _tree_chords(group):
            if a.comp_id == b.comp_id:
                continue
            if a.comp_id > b.comp_id:
                a, b = b, a
            links[a.comp_id, b.comp_id].setdefault(net, (a.key, b.key))
    for (a, b), nets in links.items():
        if len(nets) < 2:
            continue
        dx = poses[b].x_mm - poses[a].x_mm
        dy = poses[b].y_mm - poses[a].y_mm

        def project(p, i):
            x, y = offsets[p][i]
            return round(dx*y - dy*x, 7)

        cap = len(nets) * (len(nets)-1) // 2
        cost = model.new_int_var(0, cap, "port_inversions")
        for i, j in product(range(4), repeat=2):
            count = count_inversions((project(u, i), project(v, j)) for u, v in nets.values())
            if count:
                model.add(cost >= count).only_enforce_if([rotations[a][i], rotations[b][j]])
        yield (1000 if set(nets) & explicit else 20) * scale * cost


def _functional_links(board, contract):
    """Pin pairs whose proximity is lost in the bounding box of a shared rail."""
    roles = {c.id: classify_component(c) for c in board.components}
    targets = defaultdict(list)
    for c in board.components:
        if roles[c.id] not in {"IC", "MCU", "SENSOR", "USB_BRIDGE", "POWER_REGULATOR"} or len(c.pads) < 3:
            continue
        for p in c.pads:
            if p.net:
                targets[p.net].append((c, p))
    refs = component_refs(board)
    constrained = {
        (d.cap_endpoint.comp_id if d.cap_endpoint else refs.get(d.cap_ref),
         d.power_net or (d.cap_endpoint.net if d.cap_endpoint else ""))
        for d in contract.decoupling
    }
    for c in board.components:
        clock = len(c.pads) in (2, 4) and (
            roles[c.id] == "OSCILLATOR" or bool(re.search(r"crystal|xtal|\d\s*[kmg]?hz", c.value, re.I)))
        bypass = (len(c.pads) == 2 and roles[c.id] == "CAPACITOR"
                  and any(is_ground_net(p.net) for p in c.pads))
        if not (clock or bypass):
            continue
        for pad in c.pads:
            if not pad.net or is_ground_net(pad.net) or is_power_net(pad.net) != bool(bypass):
                continue
            if (c.id, pad.net) in constrained:
                continue
            # A crystal can have two separate point-to-point signal nets. A
            # bypass can share its rail with several ICs. Prefer the original
            # local group, then the closest supply pin within it.
            candidates = [(t, p) for t, p in targets[pad.net] if t.id != c.id]
            if not candidates or (clock and len(candidates) != 1):
                continue

            def rank(item):
                t, p = item
                same = c.group_id not in ("", "0") and c.group_id == t.group_id
                return not same, pad_center_world(pad, c).distance(pad_center_world(p, t)), t.id, p.pad_number

            t, p = min(candidates, key=rank)
            yield (c.id, pad.pad_number, pad.pad_id, pad.net), (t.id, p.pad_number, p.pad_id, p.net), clock


def objective_terms(model, request, xy, rotations, bounds, scale, layers=None):
    """Return weighted terms. The caller owns hints and displacement regularization."""
    board, contract = request.board, request.contract
    refs = component_refs(board)
    poses = pose_map(board, None)
    if layers is None:
        layers = {k: p.layer for k, p in poses.items()}
    for cid, pose in poses.items():
        pose.layer = layers[cid]
    terms = list(_halo_terms(model, board, contract, poses, bounds, scale))

    def excess(*values):
        slack = model.new_int_var(0, 10**9, "")
        for value in values:
            model.add(slack >= value)
        return slack

    def span(values):
        if len(values) == 2:
            d = values[0] - values[1]
            return excess(d, -d)
        low = model.new_int_var(-10**8, 10**8, "")
        high = model.new_int_var(-10**8, 10**8, "")
        for value in values:
            model.add(low <= value)
            model.add(high >= value)
        return high - low

    positions, offsets = {}, {}
    by_net = defaultdict(list)
    targeted = defaultdict(set)
    for e in request.target_endpoints:
        targeted[e.net].add((e.comp_id, e.pad_number, e.pad_id))
    for c in board.components:
        for pad in c.pads:
            if not pad.net:
                continue
            key = c.id, pad.pad_number, pad.pad_id, pad.net
            offsets[key] = _pad_offsets(pad, poses[c.id], scale)
            positions[key] = tuple(x + sum(v*r for v, r in zip(axis, rotations[c.id]))
                                   for x, axis in zip(xy[c.id], zip(*offsets[key])))
            if request.target_nets is not None and pad.net not in request.target_nets:
                continue
            if pad.net in targeted and key[:3] not in targeted[pad.net] and (*key[:2], "") not in targeted[pad.net]:
                continue
            by_net[pad.net].append(positions[key])
    paired = {net for pair in contract.diff_pairs for net in (pair.positive_net, pair.negative_net)}
    planes = dedicated_plane_nets(board, contract)
    for net, points in by_net.items():
        if len(points) > 1:
            weight = 8 if net in paired else 1 if net in planes else 4
            terms.extend(weight * span(axis) for axis in zip(*points))

    def endpoint(e):
        matches = [pt for (cid, pin, pid, net), pt in positions.items()
                   if (cid, pin, net) == (e.comp_id, e.pad_number, e.net) and (not e.pad_id or e.pad_id == pid)]
        return matches[0] if len(matches) == 1 else None

    for pair in contract.decoupling:
        if not pair.cap_endpoint or not pair.target_endpoint:
            continue
        a, b = endpoint(pair.cap_endpoint), endpoint(pair.target_endpoint)
        if a and b:
            length = sum(span(axis) for axis in zip(a, b))
            terms.extend([12 * length, 500 * excess(length - round(pair.max_dist_mm * scale))])

    if not request.target_nets:
        for src, dst, clock in _functional_links(board, contract):
            length = sum(span(axis) for axis in zip(positions[src], positions[dst]))
            remote = model.new_bool_var("remote_clock" if clock else "remote_supply")
            model.add(length <= (4 if clock else 6) * scale).only_enforce_if(remote.Not())
            model.add_hint(remote, 0)
            terms.extend([(48 if clock else 20) * length, 500 * scale * remote])
    terms.extend(_orientation_terms(model, request, poses, rotations, xy, positions, offsets, scale))
    hints = derive_urban_zone_hints(board, contract)
    packs = {g.pack_id: g.members for g in contract.module_groups}

    def ids(targets):
        return sorted({refs[m] for t in targets for m in packs.get(t, [t]) if m in refs})

    def repel(a, b, gap, weight):
        separation = model.new_int_var(-10**8, 10**8, "")
        model.add_max_equality(separation, [a[0]-b[2], b[0]-a[2], a[1]-b[3], b[1]-a[3]])
        terms.append(weight * excess(round(gap * scale) - separation))

    for hint in hints:
        for cid in ids(hint.targets):
            x, y = xy[cid]
            if hint.zone_bbox:
                l, b, r, t = [round(scale*v) for v in hint.zone_bbox.bounds]
                terms.extend([3 * excess(l-x, x-r), 3 * excess(b-y, y-t)])
            elif hint.preferred_zone and board.board_outline_bbox:
                l, b, r, t = [round(scale*v) for v in board.board_outline_bbox.bounds]
                zone = hint.preferred_zone.removeprefix("EDGE_")
                if zone == "CENTER":
                    terms.extend([span((x, (l+r)//2)), span((y, (b+t)//2))])
                else:
                    distance = dict(LEFT=x-l, WEST=x-l, RIGHT=r-x, EAST=r-x,
                                    BOTTOM=y-b, SOUTH=y-b, TOP=t-y, NORTH=t-y)[zone]
                    terms.append((8 if hint.preferred_zone.startswith("EDGE_") else 2) * distance)
            for other in ids(hint.repel_from):
                if cid != other:
                    repel(bounds[cid], bounds[other], hint.min_separation_mm, 3)

    for pair in contract.diff_pairs:
        chain = [s.comp_id for s in pair.stages] or [refs[t] for t in pair.flow_chain if t in refs]
        axis = next((h.flow_axis.upper() for h in hints if h.flow_axis and set(chain).intersection(ids(h.targets))), "")
        if not axis:
            continue
        i, sign = int("Y" in axis), -1 if "-" in axis else 1
        for a, b in pairwise(chain):
            terms.append(200 * excess(scale//10 + sign * (xy[a][i]-xy[b][i])))
            terms.append(5 * span((xy[a][1-i], xy[b][1-i])))

    for w in request.feedback.witnesses if request.feedback else ():
        if w.kind == "solver_timeout":
            continue
        region = tuple(round(scale*v) for v in w.region_bbox.bounds)
        affected = ids(w.blocking_comp_ids) or ids(w.object_refs)
        if not affected:
            affected = [c.id for c in board.components if any(p.net in w.object_refs for p in c.pads)]
        for cid in affected:
            repel(bounds[cid], region, max(0.25, w.overflow_mm), 12)
    return terms
