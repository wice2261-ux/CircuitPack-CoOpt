"""Sweep search for staged pairs with checked fanouts and paired transitions."""

from heapq import heappop, heappush
from itertools import count, pairwise, product
from math import dist, hypot, sqrt

from ._clearance import MARGIN, path_shape
from ._search import DIRECTIONS, Path, octile, octilinear_options, restore, smooth


def midpoint(a, b):
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


def _scale(p, multiplier):
    return p[0] * multiplier, p[1] * multiplier


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


class PairSearch:
    def __init__(self, search, pair, max_vias):
        self.search = search
        self.nets = pair.positive_net, pair.negative_net
        self.width = pair.width_mm
        self.clearance = max(search.index.clearance(net) for net in self.nets)
        self.minimum_spacing = self.width + max(pair.gap_mm, self.clearance)
        # At a 45-degree miter the opposing segment projects onto the outside of
        # the bend. Compensate for the reduced swept distance at this transition.
        self.spacing = (self.minimum_spacing + 4 * MARGIN) * 2 / (1 + 1 / sqrt(2))
        self.max_vias = max_vias
        self.diameters = tuple(search.index.rule(net)[3] for net in self.nets)
        self.normals = tuple((-y / hypot(x, y), x / hypot(x, y)) for x, y in DIRECTIONS)
        self.templates = {}

    def find(self, start, end, chain_stage):
        source = midpoint(start[0][0], start[1][0])
        target = midpoint(end[0][0], end[1][0])
        # Wide pass-through pads can have two direct, physically separated escape
        # lanes without a manufacturable narrow sweep inside the footprint.
        if chain_stage % 2:
            direct = self._direct_template(start, end)
            if direct is not None:
                return direct
        for margin in (2.5, 7.0, 14.0):
            grid = self.search.grid((source, target), margin)
            result = self._find(grid, start, end, chain_stage)
            if result is not None or self.search.timed_out:
                return result
        return None

    def _direct_template(self, start, end):
        shared_layers = set(start[0][1]) & set(start[1][1]) & set(end[0][1]) & set(end[1][1])
        options = [list(octilinear_options(a[0], b[0])) for a, b in zip(start, end)]
        candidates = []
        for layer, paths in product(sorted(shared_layers), product(*options)):
            if self._legal_spans(paths, layer):
                lengths = sum(sum(dist(a, b) for a, b in pairwise(path)) for path in paths)
                candidates.append((lengths, layer, paths))
        if not candidates:
            return None
        _, layer, paths = min(candidates)
        return tuple(Path([(layer, smooth(path))], []) for path in paths)

    def _offsets(self, heading, side, distance):
        vector = _scale(self.normals[heading], side * distance)
        return vector, _scale(vector, -1)

    def _path_templates(self, grid, old_heading, heading, side):
        key = old_heading, heading, side
        if key not in self.templates:
            u, v = DIRECTIONS[old_heading], DIRECTIONS[heading]
            old = self._offsets(old_heading, side, self.spacing / 2)
            new = self._offsets(heading, side, self.spacing / 2)
            templates = []
            for a, b in zip(old, new):
                endpoint = _add(b, _scale(v, grid.pitch))
                if u == v:
                    templates.append((a, endpoint))
                else:
                    t = _cross((b[0] - a[0], b[1] - a[1]), v) / _cross(u, v)
                    templates.append((a, _add(a, _scale(u, t)), endpoint))
            # Verify the whole pair sweep at this bend, including the inside miter.
            paths = tuple(templates)
            self.templates[key] = paths if path_shape(paths[0]).distance(path_shape(paths[1])) >= (
                self.minimum_spacing + MARGIN) else None
        return self.templates[key]

    def _find(self, grid, start, end, stage):
        src_layers = set(start[0][1]) & set(start[1][1])
        dst_layers = set(end[0][1]) & set(end[1][1])
        if not src_layers or not dst_layers or not (self.max_vias or src_layers & dst_layers):
            return None
        layers = tuple(layer for layer in self.search.layers(self.nets[0], src_layers | dst_layers)
                       if layer in self.search.layers(self.nets[1], src_layers | dst_layers))
        domains = {layer: tuple(self.search.index.domain(net, self.width / 2, (layer,), "TRACK", grid.bounds)
                                for net in self.nets) for layer in layers}
        masks = {}

        def position_mask(layer, heading, side):
            key = layer, heading, side
            if key not in masks:
                a, b = self._offsets(heading, side, self.spacing / 2)
                p, n = domains[layer]
                masks[key] = grid.raster(p, *a) & grid.raster(n, *b)
            return masks[key]

        def escapes(terminals, terminal_layers, entering):
            a, b = terminals[0][0], terminals[1][0]
            center = midpoint(a, b)
            result = {}
            candidates = grid.nearby(center, 8)
            for layer in sorted(terminal_layers):
                for heading, vector in enumerate(DIRECTIONS):
                    for side in (-1, 1):
                        shifts = self._offsets(heading, side, self.spacing / 2)
                        mask = position_mask(layer, heading, side)
                        legal = 0
                        for x, y in candidates:
                            if not mask[x, y]:
                                continue
                            base = grid.point(x, y)
                            # The external pad approaches the start and departs the goal.
                            projection = (base[0] - center[0]) * vector[0] + (base[1] - center[1]) * vector[1]
                            if (1 if entering else -1) * projection < 0.05:
                                continue
                            p_end, n_end = (_add(base, shift) for shift in shifts)
                            p, n = (a, p_end), (b, n_end)
                            if self._legal_spans((p, n), layer, strict_gap=False):
                                result[x, y, layer, heading, side] = p, n
                                legal += 1
                                if legal == 6:
                                    break
            return result

        starts = escapes(start, src_layers, True)
        ends = escapes(end, dst_layers, False)
        if not starts or not ends:
            return None
        via_masks = {}
        swept_masks = {}
        forbidden = set()
        for _ in range(3):
            aim = midpoint(end[0][0], end[1][0])
            states = self._astar(grid, starts, ends, stage, aim, layers, dst_layers, position_mask,
                                 domains, via_masks, swept_masks, forbidden)
            if states is None:
                return None
            solution, bad_moves = self._assemble(grid, states, starts, ends)
            if solution is not None:
                return solution
            if not bad_moves:
                break
            forbidden.update(bad_moves)
        return None

    def _legal_spans(self, paths, layer, *, strict_gap=True):
        minimum = (self.minimum_spacing if strict_gap else self.width + self.clearance) + MARGIN
        return (path_shape(paths[0]).distance(path_shape(paths[1])) >= minimum and
                all(self.search.track_ok(net, path, layer, self.width)
                    for net, path in zip(self.nets, paths)))

    def _via_offsets(self, heading, side):
        radius = max(self.diameters) / 2
        spread = max((sum(self.diameters) / 2 + self.clearance) / 2,
                     radius + self.width / 2 + self.clearance - self.spacing / 2) + 4 * MARGIN
        return self._offsets(heading, side, spread)

    def _astar(self, grid, starts, ends, stage, aim, layers, dst_layers, position_mask, domains,
               via_masks, swept_masks, forbidden):
        ordinal = count()
        queue, parents, distances = [], {}, {}
        via_domains = (tuple(self.search.index.domain(net, diameter / 2, self.search.index.active, "VIA",
                                                      grid.bounds) for net, diameter in zip(self.nets, self.diameters))
                       if self.max_vias and len(layers) > 1 else ())

        def visit(state, parent, cost):
            if cost + 1e-10 >= distances.get(state, float("inf")):
                return
            parents[state] = parent
            distances[state] = cost
            h = octile(grid.point(*state[:2]), aim) + (4 if state[2] not in dst_layers else 0)
            heappush(queue, (cost + 1.2 * h, next(ordinal), cost, state))

        for position, paths in starts.items():
            visit((*position, stage, 0), None, sum(dist(*path) for path in paths) / 2)
        popped = 0
        while queue:
            _, _, cost, state = heappop(queue)
            if distances[state] != cost:
                continue
            x, y, layer, heading, side, stage, vias = state
            if state[:5] in ends:
                return restore(parents, state)
            popped += 1
            if popped % 128 == 0 and (popped > 9_000 or self.search.timed_out):
                return None
            for turn in (0, -1, 1):
                bearing = (heading + turn) % len(DIRECTIONS)
                dx, dy = DIRECTIONS[bearing]
                nx, ny = x + dx, y + dy
                dest = nx, ny, layer, bearing, side, stage, vias
                if not grid.contains(nx, ny) or (state[:5], dest[:5]) in forbidden:
                    continue
                mask_key = layer, heading, bearing, side
                if mask_key not in swept_masks:
                    templates = self._path_templates(grid, heading, bearing, side)
                    if templates is None:
                        swept_masks[mask_key] = None
                    else:
                        mask = position_mask(layer, heading, side).copy()
                        for domain, path in zip(domains[layer], templates):
                            for a, b in pairwise(path):
                                mask &= grid.raster(domain, *midpoint(a, b))
                                mask &= grid.raster(domain, *b)
                        swept_masks[mask_key] = mask
                mask = swept_masks[mask_key]
                if mask is not None and mask[x, y]:
                    point = grid.point(nx, ny)
                    penalty = self.search.cost(self.nets[0], layer, point)
                    visit(dest, state, cost + hypot(dx, dy) * grid.pitch * (1 + penalty) + abs(turn) * 0.04)
            if via_domains and vias < self.max_vias:
                key = heading, side
                if key not in via_masks:
                    p, n = self._via_offsets(heading, side)
                    via_masks[key] = grid.raster(via_domains[0], *p) & grid.raster(via_domains[1], *n)
                if via_masks[key][x, y]:
                    for other in layers:
                        dest = x, y, other, heading, side, stage, vias + 1
                        if other != layer and (state[:5], dest[:5]) not in forbidden and (
                            position_mask(other, heading, side)[x, y]
                        ):
                            visit(dest, state, cost + 4)
        return None

    def _assemble(self, grid, states, starts, ends):
        spans = [[], []]
        vias = [[], []]
        points = [list(path) for path in starts[states[0][:5]]]
        bad_moves = set()
        for a, b in pairwise(states):
            x, y, layer, heading, side, _, _ = a
            center = grid.point(x, y)
            if layer == b[2]:
                shape = tuple(tuple(_add(center, p) for p in template)
                              for template in self._path_templates(grid, heading, b[3], side))
                if not self._legal_spans(shape, layer):
                    bad_moves.add((a[:5], b[:5]))
                for i, path in enumerate(shape):
                    points[i].extend(path[1:])
                continue
            via_points = [_add(center, d) for d in self._via_offsets(heading, side)]
            stub = tuple((current[-1], via) for current, via in zip(points, via_points))
            if not all(self.search.via_ok(net, point, diameter)
                       for net, point, diameter in zip(self.nets, via_points, self.diameters)) or not all(
                           self._legal_spans(stub, each, strict_gap=False) for each in (layer, b[2])):
                bad_moves.add((a[:5], b[:5]))
            for i, point in enumerate(via_points):
                spans[i].append((layer, smooth([*points[i], point])))
                vias[i].append(point)
                points[i] = [point, points[i][-1]]
        for i, path in enumerate(ends[states[-1][:5]]):
            spans[i].append((states[-1][2], smooth([*points[i], path[0]])))
        if bad_moves:
            return None, bad_moves
        for layer in {layer for net_spans in spans for layer, _ in net_spans}:
            p, n = [[path_shape(path) for candidate_layer, path in net_spans if layer == candidate_layer]
                    for net_spans in spans]
            if any(a.distance(b) < self.width + self.clearance + MARGIN for a in p for b in n):
                # Block one move near a possible return loop and look for a different sweep.
                if len(states) > 1:
                    j = len(states) // 2
                    bad_moves.add((states[j - 1][:5], states[j][:5]))
                return None, bad_moves
        for i in range(2):
            for via in vias[i]:
                for _, path in spans[1 - i]:
                    if path_shape(path).distance(path_shape((via,))) < (
                        self.diameters[i] / 2 + self.width / 2 + self.clearance + MARGIN
                    ):
                        j = next(j for j, (a, b) in enumerate(pairwise(states)) if a[2] != b[2])
                        return None, {(states[j][:5], states[j + 1][:5])}
        for a, b in product(*vias):
            if dist(a, b) < sum(self.diameters) / 2 + self.clearance + MARGIN:
                j = next(j for j, (a, b) in enumerate(pairwise(states)) if a[2] != b[2])
                return None, {(states[j][:5], states[j + 1][:5])}
        return tuple(Path(net_spans, net_vias) for net_spans, net_vias in zip(spans, vias)), set()
