"""Deterministic pin-driven macro packing and local legalization."""

from collections import Counter, defaultdict
from itertools import product
from math import ceil, cos, floor, hypot, pi, sin

import numpy as np
from ortools.sat.python import cp_model as cp

from cpco.pack.clustering import is_ground_net, is_power_net
from ..intent_geometry import pitch_bounds, reflected, sensitive_offset, slots
from ..planner.mating import EDGES, opening_edge
from ..planner.urban import derive_urban_zone_hints
from .halo import routing_halos_and_guard_owners
from .objective import _pad_offsets
from .packing import Obstacle
from ._seed_intents import SeedGuide


def zone_constraints(contract, hints, refs):
    """Expand pack references and make separation symmetric for either insertion order."""
    packs = {g.pack_id: g.members for g in contract.module_groups}

    def ids(names):
        return sorted({refs[m] for name in names for m in packs.get(name, [name]) if m in refs})

    zones, gaps = defaultdict(list), defaultdict(dict)
    for hint in hints:
        for i in ids(hint.targets):
            zones[i].append(hint)
            for j in ids(hint.repel_from):
                if i != j:
                    gaps[i][j] = gaps[j][i] = max(gaps[i].get(j, 0.), hint.min_separation_mm)
    return zones, gaps


def zone_overflow(hint, x, y, center):
    cx, cy = center
    zone = (hint.preferred_zone or "").removeprefix("EDGE_")
    value = 0.
    if hint.zone_bbox:
        l, b, r, t = hint.zone_bbox.bounds
        value = np.maximum(0, np.maximum(l-x, x-r)) + np.maximum(0, np.maximum(b-y, y-t))
    if zone in ("WEST", "LEFT", "EAST", "RIGHT"):
        value += np.maximum(0, x-cx if zone in ("WEST", "LEFT") else cx-x)
    if zone in ("NORTH", "TOP", "SOUTH", "BOTTOM"):
        value += np.maximum(0, cy-y if zone in ("NORTH", "TOP") else y-cy)
    return value


def _sites(lo, hi, pitch, target):
    grid = np.arange(ceil(lo/pitch), floor(hi/pitch)+1) * pitch
    if target is not None:
        # Keep the requested origin and include exact off-grid board limits.
        return np.unique(np.append(grid, [lo, hi, np.clip(target, lo, hi)])) if lo <= hi else grid
    return grid


def _mask(xs, ys, rect, obstacles, side, cid, halo):
    """Rasterize forbidden anchor rectangles, not individual pad pairs."""
    valid = np.ones((len(ys), len(xs)), dtype=bool)
    l, b, r, t = rect
    for obstacle in obstacles:
        if isinstance(obstacle, Obstacle):
            if not obstacle.applies_to(cid, side):
                continue
            (x, y, u, v), margin = obstacle.bounds, obstacle.margin
        else:
            (x, y, u, v), layer, ref, margin = obstacle
            if (layer and side != layer) or (ref and cid != ref):
                continue
        gap = margin + halo
        a, c = xs.searchsorted((x-r-gap, u-l+gap))
        d, e = ys.searchsorted((y-t-gap, v-b+gap))
        valid[d:e, a:c] = False
    return valid


def _array_seed(array, scorer, guide, pending, refs, layers, variants, bodies, edges,
                outline, avoid, placed, hints, zones, pads, nets, weights, pitch):
    """Score legal translations of a complete sensitive-center template."""
    members = [refs[r] for r in array.members]
    template = slots(array)
    board_center = outline.envelope.centroid.coords[0]
    center = array.center_hint_mm or board_center
    left, bottom, right, top = outline.bounds
    fixed = [j for j, i in enumerate(members) if i in guide.seed]
    if not fixed:
        xs = _sites(left, right, pitch, center[0])
        ys = _sites(bottom, top, pitch, center[1])

    def fixed_center(j, px, py):
        i = members[j]
        angle = guide.poses[i].angle_deg + 90*guide.turns[i]
        sx, sy = sensitive_offset(array, array.members[j], angle, layers[i])
        x, y = guide.seed[i]
        return x+sx-template[j][0]*px, y+sy-template[j][1]*py

    def pitches(d):
        if not any(slot[d] for slot in template):
            return [0.]
        low, high = pitch_bounds(array, scorer.board, outline, d)
        span = max(slot[d] for slot in template) - min(slot[d] for slot in template)
        high = min(high, (outline.bounds[d+2]-outline.bounds[d])/span)
        if high < low:
            return []
        return sorted({low, min(high, low+1.), (low+high)/2, high})

    def candidate(i, k, dx, dy):
        xx, yy = xs+dx, ys+dy
        body, rect = bodies[i][k], variants[i][k]
        lands = edges[i][k] if i in edges else body
        valid = _mask(xx, yy, body, avoid, layers[i], i, 0.)
        valid &= _mask(xx, yy, rect, placed, layers[i], i, 0.)
        valid &= (xx >= left-min(body[0], lands[0])) & (xx <= right-max(body[2], lands[2]))
        valid &= ((yy >= bottom-min(body[1], lands[1])) & (yy <= top-max(body[3], lands[3])))[:, None]
        x, y = xx[None, :], yy[:, None]
        policy = scorer.mobility.get(i)
        if policy and policy.allowed_translation_region:
            l, b, r, t = policy.allowed_translation_region.bounds
            valid &= (x >= l) & (x <= r) & (y >= b) & (y <= t)
        if policy and policy.max_drift_mm is not None:
            source = guide.components[i]
            valid &= np.hypot(x-source.x_mm, y-source.y_mm) <= policy.max_drift_mm
        cost = np.where(valid, 0., np.inf)
        cost += guide.cost(i, k, x, y)
        if i in hints:
            h = hints[i]
            displacement = np.hypot(x-h.x_mm, y-h.y_mm)
            cost += displacement + 1000*np.maximum(0., displacement-h.radius_mm)
        for zone in zones.get(i, ()):
            cost += 100*zone_overflow(zone, x, y, board_center)
        for pad, offsets in pads[i]:
            if nets[pad.net]:
                tx, ty = np.mean(nets[pad.net], axis=0) - offsets[k]
                cost += weights[pad.net]*(np.abs(x-tx)+np.abs(y-ty))
        return cost

    # A member's feasible turn can vary by site. Store the cheapest feasible
    # choice per translation, then install only the winning joint placement.
    best_cost, best = np.inf, {}
    bases = range(1 if array.orientation_mode == "free" else 4)
    for px, py, base in product(pitches(0), pitches(1), bases):
        if fixed:
            cx, cy = fixed_center(fixed[0], px, py)
            if not (left <= cx <= right and bottom <= cy <= top):
                continue
            xs, ys = np.array([cx]), np.array([cy])
        cost = np.abs(xs-center[0]) + np.abs(ys[:, None]-center[1])
        if fixed and array.center_hint_mm is None:
            cost.fill(0.)
        cost += .1*(px+py)
        selected = {}
        for j, (ref, i, slot) in enumerate(zip(array.members, members, template)):
            target = guide.poses[members[0]].angle_deg + 90*(base+2*reflected(array, slot))
            turns = (range(4) if array.orientation_mode == "free" else
                     [k for k in range(4) if abs((guide.poses[i].angle_deg+90*k-target+180) % 360-180) < 1e-6])
            if i in guide.seed:
                fx, fy = fixed_center(j, px, py)
                if guide.turns[i] not in turns or max(abs(fx-cx), abs(fy-cy)) > array.tolerance_mm+1e-9:
                    break
                continue
            choice = np.full_like(cost, np.inf)
            states = np.zeros(cost.shape, dtype=np.int8)
            loc = np.zeros((2, *cost.shape))
            for k in turns:
                angle = (guide.poses[i].angle_deg + 90*k) % 360
                h = hints.get(i)
                if (k and not pending[i].rotate) or (h and h.lock_rotation and h.angle_deg is not None
                                                     and angle != h.angle_deg):
                    continue
                sx, sy = sensitive_offset(array, ref, angle, layers[i])
                dx, dy = slot[0]*px-sx, slot[1]*py-sy
                value = candidate(i, k, dx, dy)
                l, b, r, t = variants[i][k]
                for j, (prior_turn, (ox, oy)) in selected.items():
                    gap = guide.gaps.get(i, {}).get(j)
                    if layers[i] != layers[j] and gap is None:
                        continue
                    u, v, w, z = np.asarray(variants[j]).T[:, prior_turn]
                    clearance = np.maximum(np.maximum(dx+l-ox-w, ox+u-dx-r),
                                           np.maximum(dy+b-oy-z, oy+v-dy-t))
                    value[clearance < (gap or 0.)-1e-9] = np.inf
                take = value < choice
                states[take] = k
                loc[0, take], loc[1, take] = dx, dy
                np.minimum(choice, value, out=choice)
            selected[i] = states, loc
            cost += choice
            if cost.min() >= best_cost:
                break
        else:
            row, col = np.unravel_index(cost.argmin(), cost.shape)
            best_cost = cost[row, col]
            best = {i: (int(turn[row, col]), float(xs[col]+dx[row, col]), float(ys[row]+dy[row, col]))
                    for i, (turn, (dx, dy)) in selected.items()}
    return best


def _bypass_bank(parent, caps, pairs, variants, endpoint):
    """Pack a bypass bank around its shared parent before other macros take its sites."""
    model = cp.CpModel()
    axes = [[], []]
    sites = {}
    distances = []
    scale = 100
    for i in [parent, *caps]:
        if i == parent:
            xy, turns = (0, 0), (1, 0, 0, 0)
        else:
            pair = pairs[i]
            target = endpoint(pair.target_endpoint, 0)
            offsets = [endpoint(pair.cap_endpoint, k) for k in range(4)]
            radius = pair.max_dist_mm
            turns = [model.new_bool_var("turn") for _ in range(4)]
            model.add_exactly_one(turns)
            xy, delta = [], []
            for axis in range(2):
                centers = [round((target[axis]-off[axis])*scale) for off in offsets]
                coord = model.new_int_var(min(centers)-ceil(radius*scale),
                                          max(centers)+ceil(radius*scale), "site")
                xy.append(coord)
                delta.append(coord - sum(bit*v for bit, v in zip(turns, centers)))
                distance = model.new_int_var(0, ceil(radius*scale), "distance")
                model.add_abs_equality(distance, delta[-1])
                distances.append(distance)
            # Inscribe a polygon in the proximity disk, reserving rounding error.
            for j in range(32):
                angle = j*pi/16
                model.add(round(1000*cos(angle))*delta[0] + round(1000*sin(angle))*delta[1]
                          <= floor(1000*scale*(radius-.012)*cos(pi/32)))
            sites[i] = (xy, turns)
        for axis in range(2):
            lo, hi = (model.new_int_var(-1000000, 1000000, "edge") for _ in range(2))
            for index, var, rounding in ((axis, lo, floor), (axis+2, hi, ceil)):
                model.add(var == xy[axis] + sum(bit*rounding(r[index]*scale)
                                               for bit, r in zip(turns, variants[i])))
            size = model.new_int_var(1, 2000000, "size")
            axes[axis].append(model.new_interval_var(lo, size, hi, "packed"))
    model.add_no_overlap_2d(*axes)
    model.minimize(sum(distances))
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_deterministic_time = .1
    if solver.solve(model) not in (cp.OPTIMAL, cp.FEASIBLE):
        return {}
    return {i: (solver.value(x)/scale, solver.value(y)/scale,
                next(k for k, v in enumerate(bits) if solver.value(v))) for i, ((x, y), bits) in sites.items()}


def hierarchical_seed(scorer, blocks, components, original, layers, outline, avoid,
                      variants, edge_bounds, shell, hints, *, body_variants=None):
    """Return absolute sites and quarter-turns for every member of each block."""
    board, contract = scorer.board, scorer.contract
    body_variants = body_variants or variants
    refs = {r: i for i, c in components.items() for r in (i, c.designator)}
    zones, gaps = zone_constraints(contract, derive_urban_zone_hints(board, contract), refs)
    x0, y0, x1, y1 = outline.bounds
    center = ((x0+x1)/2, (y0+y1)/2)
    pitch = max(.2, ceil(max(x1-x0, y1-y0)/30)/10)
    halos, guards = routing_halos_and_guard_owners(board, contract)
    nets = defaultdict(list)
    fanout = Counter(p.net for c in components.values() for p in c.pads if p.net)
    weights = {n: (.025 if is_ground_net(n) or is_power_net(n) else 1.) / count**.5
               for n, count in fanout.items()}
    pairs = {p.cap_endpoint.comp_id: p for p in contract.decoupling if p.cap_endpoint and p.target_endpoint}
    # Anchors consume sites before free macros. Reserve room for bypass banks
    # around shared pins on the first pass, retaining the zero-gap fallback.
    bypass_room = {}
    if hints and not board.tracks:
        pins = Counter((p.target_endpoint.comp_id, p.target_endpoint.pad_number) for p in pairs.values())
        for pair in pairs.values():
            end = pair.target_endpoint
            if pins[end.comp_id, end.pad_number] > 1:
                bypass_room[end.comp_id] = max(bypass_room.get(end.comp_id, 0.), pair.max_dist_mm)
    pads = {}
    for i, c in components.items():
        pose = original[i].model_copy(update={"layer": layers[i]})
        pads[i] = [(p, np.array(_pad_offsets(p, pose, 1000)) / 1000) for p in c.pads if p.net]
    placed = []
    reservations = {}

    def foreign_guards(parent):
        return [obstacle for owner, obstacle in reservations.items() if owner in guards and owner != parent]
    seed, turns = {}, {}

    def install(i, k, x, y):
        seed[i], turns[i] = (x, y), k
        rect = tuple(v+(x, y)[j%2] for j, v in enumerate(variants[i][k]))
        placed.append((rect, layers[i], None, .005))
        if halos[i] >= 1.5:
            reservations[i] = (rect, layers[i], None, halos[i])
        for p, offsets in pads[i]:
            nets[p.net].append(offsets[k] + (x, y))

    def endpoint(e, k):
        return next(offsets[k] for p, offsets in pads[e.comp_id] if p.pad_number == e.pad_number
                    and p.net == e.net and (not e.pad_id or p.pad_id == e.pad_id))

    pending = {}
    for block in blocks:
        i = block.anchor
        if block.fixed:
            for j in block.offsets:
                install(j, 0, original[j].x_mm, original[j].y_mm)
        else:
            pending[i] = block

    guide = None
    protected = set()
    if contract.intents or any("COMPONENT" in rule.prohibit_types for rule in contract.component_keepouts):
        guide = SeedGuide(contract, components, original, refs, layers, seed, turns)
        protected.update(guide.protected)
        for array in contract.symmetry_arrays:
            ids = [refs[r] for r in array.members]
            protected.update(ids)
            # Heterogeneous common-centroid arrays do not share a uniform pitch template.
            if array.pattern == "common_centroid" and array.group_assignments:
                continue
            # Rigid packs and edge locks retain their native placement rules.
            if any(i not in pending or i in shell or len(pending[i].offsets) > 1 for i in ids if i not in seed):
                continue
            sites = _array_seed(array, scorer, guide, pending, refs, layers, variants, body_variants,
                                edge_bounds, outline, avoid, placed, hints, zones, pads, nets, weights, pitch)
            for i, (k, x, y) in sites.items():
                pending.pop(i)
                install(i, k, x, y)

    banks = defaultdict(list)
    if not board.tracks and body_variants != variants:
        for i, pair in pairs.items():
            parent = pair.target_endpoint.comp_id
            if (parent in pending and i in pending and i not in hints and i not in scorer.mobility
                    and len(pending[parent].offsets) == len(pending[i].offsets) == 1
                    and i not in shell and pending[i].rotate and layers[parent] == layers[i]):
                banks[parent].append(i)

    def priority(i):
        hint = hints.get(i)
        pair = pairs.get(i)
        l, b, r, t = variants[i][0]
        area = (r-l)*(t-b)
        ready = pair and pair.target_endpoint.comp_id in seed
        # Reserve constrained sites before flexible placements. Interleave bypass
        # caps with their parents before other macros can close off the pin row.
        rank = (0 if i in shell else 1 if hint and hint.priority == "core" else
                2 if hint else 3 if ready else 5 if pair else 4)
        members = pending[i].offsets
        strength = sum(weights[p.net] for j in members for p, _ in pads[j] if nets[p.net])
        # Site large hinted bodies before the bypass banks close off narrow strips.
        return rank, hint.radius_mm if hint else pair.max_dist_mm if ready else 0, -area if hint and banks else 0, -(
            sum(len(pads[j]) for j in members) + area**.5 + 2*strength), i

    while pending:
        i = min(pending, key=priority)
        block = pending.pop(i)
        hint, pair = hints.get(i), pairs.get(i)
        policy = scorer.mobility.get(i)
        edge = EDGES.index(scorer.mating[i].edge) if i in shell else None
        best = None
        caps = [c for c in banks.get(i, ()) if c in pending]
        bank = _bypass_bank(i, caps, pairs, variants, endpoint) if caps else {}
        for k in range(4 if block.rotate else 1):
            angle = (original[i].angle_deg+90*k) % 360
            mismatch = hint and hint.angle_deg is not None and angle != hint.angle_deg
            if edge is not None:
                facing = opening_edge(components[i], angle, layers[i])
                if (facing is None and k) or (facing is not None and facing != edge):
                    continue
            elif mismatch and hint.lock_rotation:
                continue
            rect = variants[i][k]
            body = body_variants[i][k]
            copper = edge_bounds[i][k] if i in edge_bounds else body
            relatives = {c: (*((dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx))[k], (turn+k)%4)
                         for c, (dx, dy, turn) in bank.items()}
            rigid = {c: (*((dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx))[k], k)
                     for c, (dx, dy) in block.offsets.items() if c != i}
            relatives.update(rigid)
            # Intersect the board limits for the entire rotated envelope.
            members = {i: (0., 0., k), **relatives}
            if rigid:
                # Internal overlaps cannot be repaired by translating the block.
                packed = []
                for c, (dx, dy, _) in members.items():
                    bounds = tuple(v+(dx, dy)[j%2] for j, v in enumerate(variants[c][k]))
                    l, b, r, t = bounds
                    if any(l < u and x < r and b < v and y < t for (x, y, u, v), layer in packed
                           if layer == layers[c]):
                        break
                    packed.append((bounds, layers[c]))
                if len(packed) != len(members):
                    continue
            limits = []
            for j, boundary in enumerate(outline.bounds):
                sign = 1 if j < 2 else -1
                limit = sign*boundary - min(sign*body[j], sign*copper[j])
                for c, offset in rigid.items():
                    extent = min(sign*body_variants[c][k][j],
                                 sign*edge_bounds.get(c, body_variants[c])[k][j])
                    limit = max(limit, sign*(boundary-offset[j%2])-extent)
                if policy and policy.allowed_translation_region:
                    limit = max(limit, sign*policy.allowed_translation_region.bounds[j])
                limits.append(sign*limit)
            axes = []
            for axis in range(2):
                target = (hint.x_mm, hint.y_mm)[axis] if hint else None
                sites = _sites(limits[axis], limits[axis+2], pitch, target)
                if edge is not None and edge%2 == axis:
                    sign = 1 if edge < 2 else -1
                    face = sign*ceil(sign*(outline.bounds[edge]-shell[i][k][edge])*1000)/1000
                    sites = np.array([face]) if limits[axis] <= face <= limits[axis+2] else np.array([])
                axes.append(sites)
            xs, ys = axes
            if not xs.size or not ys.size:
                continue
            # A compact pin neighbourhood is preferred, but free sites outside
            # it remain available when the parent perimeter is saturated.
            links = [(off[k], np.array(nets[p.net]), weights[p.net])
                     for p, off in pads[i] if nets[p.net]]
            links.extend((off[k] + (dx, dy), np.array(nets[p.net]), weights[p.net])
                         for c, (dx, dy, _) in rigid.items() for p, off in pads[c] if nets[p.net])
            if links:
                target = np.average([points.mean(axis=0)-off for off, points, w in links],
                                    weights=[w for off, points, w in links], axis=0)
            else:
                target = center
            bypass = pair and pair.target_endpoint.comp_id in seed
            if bypass:
                parent = pair.target_endpoint.comp_id
                target = seed[parent] + endpoint(pair.target_endpoint, turns[parent]) - endpoint(pair.cap_endpoint, k)
            halo = max(halos[i], bypass_room.get(i, 0.), .35 if len(pads[i]) <= 2 else 1.)
            # Anchor neighbourhoods may already be fully allocated. Reserve
            # escape space for later free parts without displacing the anchors.
            for gap in ((0.,) if hint else (halo, 0.)):
                valid = _mask(xs, ys, rect, placed, layers[i], i, gap)
                valid &= _mask(xs, ys, body, avoid, layers[i], i, gap)
                for c, (dx, dy, turn) in relatives.items():
                    xx, yy = xs+dx, ys+dy
                    mobility = scorer.mobility.get(c)
                    if mobility and mobility.allowed_translation_region:
                        l, b, r, t = mobility.allowed_translation_region.bounds
                        valid &= (xx >= l) & (xx <= r) & ((yy >= b) & (yy <= t))[:, None]
                    if mobility and mobility.max_drift_mm is not None:
                        valid &= ((xx-original[c].x_mm)**2 + (yy[:, None]-original[c].y_mm)**2
                                  <= mobility.max_drift_mm**2)
                    if c in shell:
                        side = EDGES.index(scorer.mating[c].edge)
                        facing = opening_edge(components[c], (original[c].angle_deg+90*turn)%360, layers[c])
                        if (facing is None and turn) or (facing is not None and facing != side):
                            valid[:] = False
                        coord = xx if side%2 == 0 else yy[:, None]
                        valid &= np.abs(coord + shell[c][turn][side] - outline.bounds[side]) <= .001
                    outline_rect = body_variants[c][turn]
                    lands = edge_bounds[c][turn] if c in edge_bounds else outline_rect
                    valid &= (xx >= x0-min(lands[0], outline_rect[0])) & (xx <= x1-max(lands[2], outline_rect[2]))
                    valid &= ((yy >= y0-min(lands[1], outline_rect[1])) &
                              (yy <= y1-max(lands[3], outline_rect[3])))[:, None]
                    valid &= _mask(xx, yy, variants[c][turn], placed, layers[c], c, 0.)
                    valid &= _mask(xx, yy, outline_rect, avoid, layers[c], c, 0.)
                    if gap and guards and reservations:
                        valid &= _mask(xx, yy, variants[c][turn], foreign_guards(i), layers[c], c, 0.)
                if gap and reservations:
                    obstacles = foreign_guards(parent) if bypass else reservations.values()
                    if obstacles:
                        valid &= _mask(xs, ys, rect, obstacles, layers[i], i, 0.)
                if policy and policy.max_drift_mm is not None:
                    valid &= ((xs-original[i].x_mm)**2 + (ys[:, None]-original[i].y_mm)**2
                              <= policy.max_drift_mm**2)
                row, col = np.nonzero(valid)
                if not row.size:
                    continue
                x, y = xs[col], ys[row]
                dist = np.hypot(x-target[0], y-target[1])
                if hint:
                    displacement = np.hypot(x-hint.x_mm, y-hint.y_mm)
                    cost = displacement + (.5 if mismatch else 0.)
                    if hint.angle_deg is None or not hint.lock_rotation:
                        # Keep the anchor dominant while comparing real pad exits.
                        scale = (.75 if hint.angle_deg is None else .1) / max(1., sum(w for _, _, w in links))
                        for off, points, weight in links:
                            tx, ty = points.mean(axis=0) - off
                            cost += scale * weight * np.hypot(x-tx, y-ty)
                    if bypass:
                        cost += .2*dist + 8*np.maximum(0, dist-pair.max_dist_mm)
                    # Rank disk overflow lexicographically, so even a very
                    # distant parent cannot pull an anchor out of a free disk.
                    overflow = np.maximum(0, displacement-hint.radius_mm)
                    cost[overflow > overflow.min()] = np.inf
                elif bypass:
                    cost = 8*dist + 100*np.maximum(0, dist-pair.max_dist_mm)
                else:
                    cost = .35*dist + .15*np.hypot(x-center[0], y-center[1])
                if not hint:
                    # Incremental pin HPWL against the already installed net box.
                    for off, points, weight in links:
                        low, high = points.min(axis=0)-off, points.max(axis=0)-off
                        cost += weight*(np.abs(x-np.clip(x, low[0], high[0])) +
                                        np.abs(y-np.clip(y, low[1], high[1])))
                for c, (dx, dy, turn) in members.items():
                    if guide:
                        cost += guide.cost(c, turn, x+dx, y+dy)
                    if c in rigid and c in hints:
                        h = hints[c]
                        cost += np.hypot(x+dx-h.x_mm, y+dy-h.y_mm)
                    for zone in zones.get(c, ()):
                        cost += 100 * zone_overflow(zone, x+dx, y+dy, center)
                        if zone.preferred_zone == "CENTER":
                            cost += np.hypot(x+dx-center[0], y+dy-center[1])
                    for other, separation in gaps.get(c, {}).items():
                        if other not in seed:
                            continue
                        ox, oy = seed[other]
                        l, b, r, t = body_variants[other][turns[other]]
                        a, d, u, v = body_variants[c][turn]
                        distance = np.maximum(np.maximum(x+dx+a-ox-r, ox+l-x-dx-u),
                                              np.maximum(y+dy+d-oy-t, oy+b-y-dy-v))
                        cost += 100 * np.maximum(0, separation-distance)
                idx = cost.argmin()
                if not np.isfinite(cost[idx]):
                    continue
                candidate = (float(overflow[idx]) if hint else 0., float(cost[idx]), k, float(x[idx]), float(y[idx]))
                if best is None or candidate < best:
                    best = candidate
                    best_relatives = relatives
                if not bypass or dist[idx] <= pair.max_dist_mm:
                    break
        if best is None:
            if bank:
                # A tight board may require a non-compact arrangement. Retry this
                # parent alone and let the regular single-capacitor policy run.
                banks.pop(i)
                pending[i] = block
                continue
            return {}, {}
        install(i, *best[2:])
        for c, (dx, dy, turn) in best_relatives.items():
            if c not in block.offsets:
                pending.pop(c)
            install(c, turn, seed[i][0]+dx, seed[i][1]+dy)

    # Revisit early macros now that even late neighbours have physical pin sites.
    # Recompute only affected net boxes, including every pad on a shared net.
    by_net = defaultdict(list)
    for i, pins in pads.items():
        for pad, offsets in pins:
            by_net[pad.net].append((i, offsets))
    by_part = defaultdict(list)
    for pair in contract.decoupling:
        if pair.cap_endpoint and pair.target_endpoint:
            for end in (pair.cap_endpoint, pair.target_endpoint):
                by_part[end.comp_id].append(pair)

    def pin_cost(i, k):
        def site(j, offsets):
            return offsets[k if j == i else turns[j]] + seed[j]

        hpwl = 0.
        for net in sorted({p.net for p, _ in pads[i]}):
            xs, ys = zip(*(site(j, off) for j, off in by_net[net]))
            hpwl += max(xs)-min(xs) + max(ys)-min(ys)
        excess = 0.
        for pair in by_part[i]:
            a, b = (seed[e.comp_id] + endpoint(e, k if e.comp_id == i else turns[e.comp_id])
                    for e in (pair.cap_endpoint, pair.target_endpoint))
            excess += max(0., hypot(*(a-b)) - pair.max_dist_mm)
        return round(excess, 8), round(hpwl, 8)

    for block in blocks:
        i = block.anchor
        hint = hints.get(i)
        if (block.fixed or len(block.offsets) > 1 or not block.rotate or i in shell or i in protected
                or len(components[i].pads) < 4
                or hint and hint.lock_rotation and hint.angle_deg is not None):
            continue
        others = []
        for j, site in seed.items():
            if i != j and layers[i] == layers[j]:
                rect = tuple(v+site[d%2] for d, v in enumerate(variants[j][turns[j]]))
                others.append((rect, layers[j], None, .005))
        x, y = seed[i]
        best_cost = pin_cost(i, turns[i])
        for k, rect in enumerate(variants[i]):
            if k == turns[i]:
                continue
            body = body_variants[i][k]
            copper = edge_bounds[i][k] if i in edge_bounds else body
            if (x+min(body[0], copper[0]) < x0 or y+min(body[1], copper[1]) < y0
                    or x+max(body[2], copper[2]) > x1 or y+max(body[3], copper[3]) > y1):
                continue
            if not _mask(np.array([x]), np.array([y]), body, avoid, layers[i], i, 0.)[0, 0]:
                continue
            if not _mask(np.array([x]), np.array([y]), rect, others, layers[i], i, 0.)[0, 0]:
                continue
            cost = pin_cost(i, k)
            if cost < best_cost:
                best_cost, turns[i] = cost, k
    return seed, turns
