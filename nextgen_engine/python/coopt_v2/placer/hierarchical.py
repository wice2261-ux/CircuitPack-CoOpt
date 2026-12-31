"""Deterministic pin-driven macro packing and local legalization."""

from collections import Counter, defaultdict
from math import ceil, floor, hypot

import numpy as np

from cpco.pack.clustering import is_ground_net, is_power_net
from ..planner.mating import EDGES, opening_edge
from .halo import compute_routing_halos_mm
from .objective import _pad_offsets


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
    for (x, y, u, v), layer, ref, margin in obstacles:
        if (layer and side != layer) or (ref and cid != ref):
            continue
        gap = margin + halo
        a, c = xs.searchsorted((x-r-gap, u-l+gap))
        d, e = ys.searchsorted((y-t-gap, v-b+gap))
        valid[d:e, a:c] = False
    return valid


def hierarchical_seed(scorer, blocks, components, original, layers, outline, avoid,
                      variants, edge_bounds, shell, hints):
    """Return absolute sites and quarter-turns. Leave rigid templates to the joint solver."""
    board, contract = scorer.board, scorer.contract
    if any(len(b.offsets) != 1 for b in blocks):
        return {}, {}
    x0, y0, x1, y1 = outline.bounds
    center = ((x0+x1)/2, (y0+y1)/2)
    pitch = max(.2, ceil(max(x1-x0, y1-y0)/30)/10)
    halos = compute_routing_halos_mm(board, contract)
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
    placed = list(avoid)
    reservations = []
    seed, turns = {}, {}

    def install(i, k, x, y):
        seed[i], turns[i] = (x, y), k
        rect = tuple(v+(x, y)[j%2] for j, v in enumerate(variants[i][k]))
        placed.append((rect, layers[i], None, .005))
        if halos[i] >= 1.5:
            reservations.append((rect, layers[i], None, halos[i]))
        for p, offsets in pads[i]:
            nets[p.net].append(offsets[k] + (x, y))

    def endpoint(e, k):
        return next(offsets[k] for p, offsets in pads[e.comp_id] if p.pad_number == e.pad_number
                    and p.net == e.net and (not e.pad_id or p.pad_id == e.pad_id))

    pending = {}
    for block in blocks:
        i = block.anchor
        if block.fixed:
            install(i, 0, original[i].x_mm, original[i].y_mm)
        else:
            pending[i] = block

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
        strength = sum(weights[p.net] for p, _ in pads[i] if nets[p.net])
        return rank, hint.radius_mm if hint else pair.max_dist_mm if ready else 0, -(
            len(pads[i]) + area**.5 + 2*strength), i

    while pending:
        i = min(pending, key=priority)
        block = pending.pop(i)
        hint, pair = hints.get(i), pairs.get(i)
        policy = scorer.mobility.get(i)
        edge = EDGES.index(scorer.mating[i].edge) if i in shell else None
        best = None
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
            copper = edge_bounds[i][k] if i in edge_bounds else rect
            limits = []
            for j, boundary in enumerate(outline.bounds):
                sign = 1 if j < 2 else -1
                limit = sign*boundary - min(sign*rect[j], sign*copper[j])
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
                if gap and reservations and not bypass:
                    valid &= _mask(xs, ys, rect, reservations, layers[i], i, 0.)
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
                idx = cost.argmin()
                candidate = (float(overflow[idx]) if hint else 0., float(cost[idx]), k, float(x[idx]), float(y[idx]))
                if best is None or candidate < best:
                    best = candidate
                if not bypass or dist[idx] <= pair.max_dist_mm:
                    break
        if best is None:
            return {}, {}
        install(i, *best[2:])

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
        if (block.fixed or not block.rotate or i in shell or len(components[i].pads) < 4
                or hint and hint.lock_rotation and hint.angle_deg is not None):
            continue
        others = list(avoid)
        for j, site in seed.items():
            if i != j and layers[i] == layers[j]:
                rect = tuple(v+site[d%2] for d, v in enumerate(variants[j][turns[j]]))
                others.append((rect, layers[j], None, .005))
        x, y = seed[i]
        best_cost = pin_cost(i, turns[i])
        for k, rect in enumerate(variants[i]):
            if k == turns[i]:
                continue
            copper = edge_bounds[i][k] if i in edge_bounds else rect
            if (x+min(rect[0], copper[0]) < x0 or y+min(rect[1], copper[1]) < y0
                    or x+max(rect[2], copper[2]) > x1 or y+max(rect[3], copper[3]) > y1):
                continue
            if not _mask(np.array([x]), np.array([y]), rect, others, layers[i], i, 0.)[0, 0]:
                continue
            cost = pin_cost(i, k)
            if cost < best_cost:
                best_cost, turns[i] = cost, k
    return seed, turns
