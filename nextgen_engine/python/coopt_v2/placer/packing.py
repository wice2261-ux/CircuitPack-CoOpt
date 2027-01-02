"""Conservative rectangle covers and a deterministic connected-block packing seed."""

from collections import defaultdict
from math import ceil, floor
from typing import NamedTuple

import numpy as np
from shapely.geometry import Polygon, box

from .._geometry import pad_center_world
from ..protocol import ComponentPoseV2
from ..planner.urban import derive_urban_zone_hints


def rectangles(shape):
    """Exact for orthogonal polygons, outward stair steps for sloped edges."""
    if shape.is_empty or not shape.area:
        return
    if shape.geom_type != "Polygon":
        for part in shape.geoms:
            yield from rectangles(part)
        return
    if shape.equals(shape.envelope):
        yield shape.bounds
        return
    xs = set()
    for ring in (shape.exterior, *shape.interiors):
        for (x, y), (u, v) in zip(ring.coords, list(ring.coords)[1:]):
            xs.add(x)
            if x != u and y != v:
                steps = ceil(min(abs(x-u), abs(y-v)) / .1)
                xs.update(x + (u-x)*i/steps for i in range(1, steps))
    _, low, _, high = shape.bounds
    edges = sorted(xs)
    for a, b in zip(edges, edges[1:]):
        strip = shape.intersection(box(a, low, b, high))
        for part in getattr(strip, "geoms", [strip]):
            if part.area:
                yield part.bounds


def preserved_via_bounds(board):
    """Conservative reservations shared by solver, fallback and local moves."""
    for via in board.vias:
        if not via.net or via.mutation_policy == "preserve":
            radius = max(via.diameter_mm, via.drill_mm)/2 + board.default_clearance_mm
            yield (via.x_mm-radius, via.y_mm-radius, via.x_mm+radius, via.y_mm+radius)


class Obstacle(NamedTuple):
    bounds: tuple[float, float, float, float]
    layer: str | None
    target_ids: frozenset[str]
    margin: float
    except_ids: frozenset[str] = frozenset()

    def applies_to(self, cid, layer):
        return ((not self.layer or self.layer == layer)
                and (not self.target_ids or cid in self.target_ids) and cid not in self.except_ids)


def _ids(names, refs):
    return frozenset(refs.get(name, name) for name in names if name)


def _layers(region):
    for side, layer in (("TOP", 1), ("BOTTOM", 2)):
        if 12 in region.layer_ids or layer in region.layer_ids:
            yield side


def _shape(region):
    return Polygon(region.polygon_mm) if region.polygon_mm else box(*region.bbox.bounds)


def keepins(contract, refs, cid, layer):
    """Board keepins are modeled by their envelope and audited as exact polygons."""
    for region in contract.region_constraints:
        if (region.scope == "board" and region.mode == "keepin" and layer in _layers(region)
                and "COMPONENT" in map(str.upper, region.prohibit_types)
                and (not region.target_refs or cid in _ids(region.target_refs, refs))
                and cid not in _ids(region.except_refs, refs)):
            yield region, _shape(region).bounds


def component_gaps(contract, refs, layers):
    """Movable exclusions follow their owner regardless of insertion order."""
    gaps = defaultdict(dict)
    bound = [r for r in contract.region_constraints if r.scope == "component_bound" and r.mode == "keepout"]
    for rule in [*contract.component_keepouts, *bound]:
        if "COMPONENT" not in map(str.upper, rule.prohibit_types):
            continue
        owner = refs.get(getattr(rule, "comp_ref", None) or rule.owner_ref)
        if owner not in layers:
            continue
        targets = _ids(getattr(rule, "target_refs", ()), refs) or layers.keys()
        # Boundary contact counts as an intersection in the exact audit.
        # Quantize before adding the extra micron to avoid rounding it twice.
        gap = (ceil(rule.margin_mm*1000-1e-9)+1)/1000
        for cid in sorted(targets - _ids(rule.except_refs, refs) - {owner}):
            if layers.get(cid) in _layers(rule):
                gaps[owner][cid] = gaps[cid][owner] = max(gap, gaps[owner].get(cid, 0.))
    return gaps


def region_obstacles(board, contract, outline, cutouts, refs, *, edge_margin=0):
    for rect in preserved_via_bounds(board):
        yield Obstacle(rect, None, frozenset(), .001)
    for shape, margin in ((outline.envelope.difference(outline), edge_margin), (cutouts, max(.001, edge_margin))):
        for rect in rectangles(shape):
            yield Obstacle(rect, None, frozenset(), margin)
    for region in board.geometry_regions:
        if region.kind != "keepout" or (region.prohibit_types and
                                        "COMPONENT" not in map(str.upper, region.prohibit_types)):
            continue
        exempt = _ids([region.bound_comp_id, *region.except_comp_ids], refs)
        for side, layer in (("TOP", 1), ("BOTTOM", 2)):
            if region.applies_to([layer]):
                for rect in rectangles(region.polygon):
                    yield Obstacle(rect, side, frozenset(), .001, exempt)
    for region in contract.region_constraints:
        if (region.scope != "board" or region.mode != "keepout"
                or "COMPONENT" not in map(str.upper, region.prohibit_types)):
            continue
        targets, exempt = _ids(region.target_refs, refs), _ids(region.except_refs, refs)
        for rect in rectangles(_shape(region)):
            for side in _layers(region):
                yield Obstacle(rect, side, targets, .001, exempt)
    for lock in contract.spatial_locks:
        if lock.lock_type == "forbid_zone" and lock.zone_bbox:
            yield Obstacle(lock.zone_bbox.bounds, None, _ids([lock.comp_ref], refs), .001)


def obstacles(board, contract, outline, cutouts, refs, *, edge_margin=0):
    """Legacy four-tuples. Expand only the obstacles needing per-component scope."""
    for item in region_obstacles(board, contract, outline, cutouts, refs, edge_margin=edge_margin):
        if not item.target_ids and not item.except_ids:
            yield item.bounds, item.layer, None, item.margin
        else:
            for cid in sorted((item.target_ids or set(refs.values())) - item.except_ids):
                yield item.bounds, item.layer, cid, item.margin


def pack_seed(request, blocks, components, layers, outline, obstacles, bounds, refs, *, body_bounds=None):
    """Relax net springs towards placed neighbours, then project onto free anchor sites."""
    x0, y0, x1, y1 = outline.bounds
    center = np.array([(x0+x1)/2, (y0+y1)/2])
    zones = {}
    for hint in derive_urban_zone_hints(request.board, request.contract):
        if hint.zone_bbox:
            a, b, c, d = hint.zone_bbox.bounds
            target = np.array([(a+c)/2, (b+d)/2])
        elif hint.preferred_zone:
            target = center.copy()
            for key, axis, value in (("LEFT", 0, x0), ("WEST", 0, x0), ("RIGHT", 0, x1),
                                     ("EAST", 0, x1), ("TOP", 1, y1), ("NORTH", 1, y1),
                                     ("BOTTOM", 1, y0), ("SOUTH", 1, y0)):
                if hint.preferred_zone.endswith(key):
                    target[axis] = value
        else:
            continue
        for ref in hint.targets:
            zones.setdefault(refs.get(ref, ref), target)
    nets = defaultdict(list)
    placed = []
    seed = {}
    positions = {}
    capacitors = {p.cap_endpoint.comp_id: p for p in request.contract.decoupling
                  if p.cap_endpoint and p.target_endpoint}

    def offset(endpoint):
        c = components[endpoint.comp_id]
        pad = next(p for p in c.pads if p.pad_number == endpoint.pad_number and p.net == endpoint.net
                   and (not endpoint.pad_id or p.pad_id == endpoint.pad_id))
        pose = ComponentPoseV2.from_component(c)
        pose.layer = layers[c.id]
        pose.x_mm = pose.y_mm = 0
        return np.array(pad_center_world(pad, pose).coords[0])

    def install(i, x, y, rect):
        positions[i] = np.array([x, y])
        placed.append((rect, layers[i], None, 0))
        for net in sorted({p.net for p in components[i].pads if p.net}):
            nets[net].append(np.array([x, y]))

    for block in blocks:
        if block.fixed:
            for i in block.offsets:
                p = components[i]
                install(i, p.x_mm, p.y_mm, tuple(v + (p.x_mm, p.y_mm)[k%2]
                                                 for k, v in enumerate(bounds[i])))
    # Limit the candidate lattice size even on large panels.
    pitch = max(.2, ceil(max(x1-x0, y1-y0)/25)/10)
    xx, yy = np.meshgrid(np.arange(ceil(x0/pitch), floor(x1/pitch)+1)*pitch,
                         np.arange(ceil(y0/pitch), floor(y1/pitch)+1)*pitch)
    xx, yy = xx.ravel(), yy.ravel()
    sizes = {i: (c-a)*(d-b) for i, (a,b,c,d) in bounds.items()}
    pending = [b for b in blocks if not b.fixed]

    def priority(block):
        pair = capacitors.get(block.anchor)
        ready = pair and pair.target_endpoint.comp_id in positions
        return (0 if ready else 2 if pair else 1,
                pair.max_dist_mm if ready else -sum(sizes[i] for i in block.offsets))

    while pending:
        block = min(pending, key=priority)
        pending.remove(block)
        target = center.copy()
        forces = [center]
        boxes = {}
        for i, (dx, dy) in block.offsets.items():
            for net in sorted({p.net for p in components[i].pads if p.net}):
                if nets[net]:
                    forces.append(np.mean(nets[net], axis=0) - [dx, dy])
            if i in zones:
                forces.extend([zones[i] - [dx, dy]] * 6)
            boxes[i] = tuple(v + (dx, dy)[k%2] for k, v in enumerate(bounds[i]))
        if block.pack_id in zones:
            forces.extend([zones[block.pack_id]] * 6)
        for _ in range(6):
            target += .6 * np.mean(forces - target, axis=0)
        pair = capacitors.get(block.anchor)
        if pair and pair.target_endpoint.comp_id in positions:
            target = positions[pair.target_endpoint.comp_id] + offset(pair.target_endpoint) - offset(pair.cap_endpoint)
        valid = np.ones(xx.shape, dtype=bool)
        for i, rect in boxes.items():
            shift = block.offsets[i]
            l, b, r, t = (v + shift[k%2] for k, v in enumerate((body_bounds or bounds)[i]))
            valid &= (xx >= x0-l) & (xx <= x1-r) & (yy >= y0-b) & (yy <= y1-t)
            for exclusions, (l, b, r, t) in ((obstacles, (l, b, r, t)), (placed, rect)):
                for item in exclusions:
                    if isinstance(item, Obstacle):
                        if not item.applies_to(i, layers[i]):
                            continue
                        item = item.bounds, item.layer, None, item.margin
                    (a, e, c, d), side, ref, margin = item
                    if (side and layers[i] != side) or (ref and ref != i):
                        continue
                    gap = margin + .05
                    valid &= (xx <= a-r-gap) | (xx >= c-l+gap) | (yy <= e-t-gap) | (yy >= d-b+gap)
        if not valid.any():
            continue  # Leave the remaining decisions to the joint solver.
        cost = (xx-target[0])**2 + (yy-target[1])**2
        index = np.argmin(np.where(valid, cost, np.inf))
        x, y = float(xx[index]), float(yy[index])
        seed[block.anchor] = x, y
        for i, (dx, dy) in block.offsets.items():
            install(i, x+dx, y+dy, tuple(v+(x,y)[k%2] for k,v in enumerate(boxes[i])))
    return seed
