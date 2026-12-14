"""Octilinear search with exact off-grid escapes and through-via transitions."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count, pairwise, product
from math import ceil, dist, floor, hypot, sqrt
from time import monotonic

import numpy as np
from shapely import contains_xy

from ..protocol.rules import layer_allows_tracks, layer_cost_multiplier, routable_layers
from ._clearance import path_shape


DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
SQRT2 = sqrt(2)


def octile(a, b):
    x, y = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(x, y) + (SQRT2 - 1) * min(x, y)


def octilinear_options(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    if min(abs(dx), abs(dy)) < 1e-9 or abs(abs(dx) - abs(dy)) < 1e-9:
        yield (a, b)
        return
    x = (min(abs(dx), abs(dy)) if dx > 0 else -min(abs(dx), abs(dy)))
    y = abs(x) if dy > 0 else -abs(x)
    yield a, (a[0] + x, a[1] + y), b
    yield a, (b[0] - x, b[1] - y), b
    yield a, (b[0], a[1]), b
    yield a, (a[0], b[1]), b


def smooth(points):
    result = [points[0]]
    for b in points[1:]:
        a = result[-1]
        if a == b:
            continue
        if len(result) >= 2:
            c = result[-2]
            dx, dy = a[0] - c[0], a[1] - c[1]
            ex, ey = b[0] - a[0], b[1] - a[1]
            if abs(dx * ey - dy * ex) < 1e-10 and dx * ex + dy * ey > 0:
                result.pop()
        result.append(b)
    return tuple(result)


@dataclass
class Path:
    spans: list[tuple[int, tuple]]
    vias: list[tuple]

    @property
    def length(self):
        return sum(dist(a, b) for _, points in self.spans for a, b in pairwise(points))

    def vertices(self, active_layers):
        yield from ((p, (layer,)) for layer, points in self.spans for p in points)
        yield from ((p, active_layers) for p in self.vias)


class Grid:
    def __init__(self, bounds, pitch):
        x0, y0, x1, y1 = bounds
        self.pitch = pitch
        self.origin = floor(x0 / pitch) * pitch, floor(y0 / pitch) * pitch
        self.shape = (ceil((x1 - self.origin[0]) / pitch) + 1,
                      ceil((y1 - self.origin[1]) / pitch) + 1)
        self.index_x, self.index_y = np.ogrid[:self.shape[0], :self.shape[1]]
        self.x = self.origin[0] + self.index_x * pitch
        self.y = self.origin[1] + self.index_y * pitch
        self.bounds = bounds

    def point(self, x, y):
        return self.origin[0] + x * self.pitch, self.origin[1] + y * self.pitch

    def contains(self, x, y):
        return 0 <= x < self.shape[0] and 0 <= y < self.shape[1]

    def nearby(self, point, radius):
        gx, gy = (round((coord - offset) / self.pitch) for coord, offset in zip(point, self.origin))
        points = [(x, y) for x in range(gx - radius, gx + radius + 1)
                  for y in range(gy - radius, gy + radius + 1) if self.contains(x, y)]
        return sorted(points, key=lambda v: (dist(self.point(*v), point), v))

    def raster(self, domain, dx=0, dy=0):
        return contains_xy(domain, self.x + dx, self.y + dy)


class Search:
    def __init__(self, index, board, request, pitch, deadline):
        self.index = index
        self.pitch = pitch
        self.deadline = deadline
        self.hints = request.layer_hints
        self.price_areas = []
        load_layers = {load.edge_id: frozenset(load.layer_ids) for load in request.channel_loads}
        load_layers.update({key: frozenset([layer]) for key, layer in request.channel_region_layers.items()})
        for edge_id, price in request.channel_prices.items():
            bounds = request.channel_regions.get(edge_id)
            if price > 0 and bounds:
                self.price_areas.append((bounds.bounds, load_layers.get(edge_id, frozenset()), price))
        self.regional_cost = {}
        if index.outline is not None and not index.outline.is_empty:
            self.bounds = index.outline.bounds
        elif board.components:
            x = [component.x_mm for component in board.components]
            y = [component.y_mm for component in board.components]
            self.bounds = min(x) - 3, min(y) - 3, max(x) + 3, max(y) + 3
        else:
            self.bounds = (0, 0, 1, 1)
        self.board = board
        self.contract = request.contract

    @property
    def timed_out(self):
        return monotonic() >= self.deadline

    def layers(self, net, terminal_layers=()):
        return routable_layers(self.board, self.contract, net)

    def cost(self, net, layer, point):
        penalty = layer_cost_multiplier(self.board, self.contract, layer, net) - 1
        return penalty + self._area_cost(layer, point) + (0.12 if self.hints.get(net, layer) != layer else 0)

    def _area_cost(self, layer, point):
        if not self.price_areas:
            return 0
        key = layer, point
        if key not in self.regional_cost:
            x, y = point
            self.regional_cost[key] = sum(price for (x0, y0, x1, y1), layers, price in self.price_areas
                                          if (not layers or layer in layers) and x0 <= x <= x1 and y0 <= y <= y1)
        return self.regional_cost[key]

    def _touches_priced_area(self, path):
        for layer, points in path.spans:
            for a, b in pairwise(points):
                xlo, xhi = sorted((a[0], b[0]))
                ylo, yhi = sorted((a[1], b[1]))
                if any((not layers or layer in layers) and xlo <= xhi_area and ylo <= yhi_area
                       and xhi >= xlo_area and yhi >= ylo_area
                       for (xlo_area, ylo_area, xhi_area, yhi_area), layers, _ in self.price_areas):
                    return True
        return False

    def grid(self, points, margin, *, pitch=None):
        x0, y0, x1, y1 = self.bounds
        xs, ys = zip(*points)
        return Grid((max(x0, min(xs) - margin), max(y0, min(ys) - margin),
                     min(x1, max(xs) + margin), min(y1, max(ys) + margin)), pitch or self.pitch)

    def track_ok(self, net, points, layer, width):
        if not layer_allows_tracks(self.board, self.contract, layer, net):
            return False
        return self.index.permits(net, points, width / 2, (layer,), "TRACK")

    def via_ok(self, net, point, diameter):
        return self.index.permits(net, (point,), diameter / 2, self.index.active, "VIA")

    def wire(self, net, start, end, *, width=None, max_vias=3, direct_only=False):
        a, a_layers = start
        b, b_layers = end
        width = width if width is not None else self.index.rule(net)[0]
        shared = set(a_layers) & set(b_layers)
        direct_options = []
        for layer in sorted(shared, key=lambda value: (self.hints.get(net, value) != value, value)):
            for path in octilinear_options(a, b):
                if self.track_ok(net, path, layer, width):
                    midpoint = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                    cost = sum(dist(p, q) for p, q in pairwise(path)) * (1 + self.cost(net, layer, midpoint))
                    direct_options.append((cost, layer, path))
        direct = None
        if direct_options:
            _, layer, points = min(direct_options)
            direct = Path([(layer, smooth(points))], [])
            if direct_only or not self._touches_priced_area(direct):
                return direct
        if direct_only or self.timed_out:
            return direct
        for attempt, margin in enumerate((2.0, 6.0, 14.0)):
            grid = self.grid((a, b), margin)
            route = self._find_wire(net, start, end, width, max_vias, grid)
            if route is not None:
                if direct is None:
                    return route
                def priced_length(path):
                    return sum(dist(p, q) * (1 + self.cost(net, layer, ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)))
                               for layer, points in path.spans for p, q in pairwise(points)) + 4 * len(path.vias)
                return min((route, direct), key=priced_length)
            if self.timed_out:
                break
            if attempt == 0 and max_vias and direct is None:
                layer_escape = self._via_escape_wire(net, start, end, width, max_vias)
                if layer_escape is not None:
                    return layer_escape
        return direct

    def _via_escape_wire(self, net, start, end, width, max_vias):
        """Try short exact off-grid fanouts joined by a direct wire on another layer."""
        if len(self.layers(net)) < 2:
            return None
        diameter = self.index.rule(net)[3]
        cache = {}

        def escapes(terminal):
            if terminal in cache:
                return cache[terminal]
            point, layers = terminal
            grid = self.grid((point,), 1.6)
            candidates = [point, *(grid.point(*node) for node in grid.nearby(point, 6))]
            vias = []
            for target in candidates:
                legal_layer = next((layer for layer in layers
                                    if self.track_ok(net, (point, target), layer, width)), None)
                if legal_layer is not None and self.via_ok(net, target, diameter):
                    vias.append((target, legal_layer))
                    if len(vias) == 5:
                        break
            cache[terminal] = vias
            return vias

        candidates = []
        a, a_layers = start
        b, b_layers = end
        for layer in self.layers(net, (*a_layers, *b_layers)):
            if layer in a_layers and layer in b_layers:
                continue
            left = [(a, layer)] if layer in a_layers else escapes(start)
            right = [(b, layer)] if layer in b_layers else escapes(end)
            for (x, xl), (y, yl) in product(left, right):
                vias = ([x] if xl != layer else []) + ([y] if yl != layer else [])
                if len(vias) > max_vias:
                    continue
                for points in octilinear_options(x, y):
                    if self.track_ok(net, points, layer, width):
                        v = Path([(xl, (a, x)), (layer, smooth(points)), (yl, (y, b))], vias)
                        candidates.append((v.length + 4 * len(vias), v))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None

    def _find_wire(self, net, start, end, width, max_vias, grid):
        a, a_layers = start
        b, b_layers = end
        layers = self.layers(net, (*a_layers, *b_layers))
        radius = width / 2
        domains = {layer: self.index.domain(net, radius, (layer,), "TRACK", grid.bounds) for layer in layers}
        masks = {layer: grid.raster(domain) for layer, domain in domains.items()}
        _, _, _, via_diameter = self.index.rule(net)
        via_mask = (grid.raster(self.index.domain(net, via_diameter / 2, self.index.active, "VIA", grid.bounds))
                    if max_vias > 0 and len(layers) > 1 else None)

        def esc(point, terminal_layers):
            result = {}
            for layer in terminal_layers:
                legal = 0
                for x, y in grid.nearby(point, 4):
                    if not masks[layer][x, y]:
                        continue
                    target = grid.point(x, y)
                    # The first exact segment may be off-grid.
                    if self.track_ok(net, (point, target), layer, width):
                        result[x, y, layer] = (point, target)
                        legal += 1
                        if legal == 12:
                            break
            return result

        starts, ends = esc(a, a_layers), esc(b, b_layers)
        if not starts or not ends:
            return None
        midpoint_masks = {}
        forbidden = set()
        for _ in range(3):
            states = self._wire_astar(net, grid, starts, ends, b, layers, masks, via_mask,
                                      domains, midpoint_masks, forbidden, max_vias)
            if states is None:
                return None
            vias = []
            spans = []
            first, last = states[0], states[-1]
            points = list(starts[first[:3]])
            for source, target in pairwise(states):
                v = grid.point(*target[:2])
                if source[2] != target[2]:
                    spans.append((source[2], smooth(points)))
                    vias.append(v)
                    if not self.via_ok(net, v, via_diameter):
                        forbidden.add((source[:3], target[:3]))
                    points = [v]
                else:
                    if not self.track_ok(net, (points[-1], v), source[2], width):
                        forbidden.add((source[:3], target[:3]))
                    points.append(v)
            points.extend(reversed(ends[last[:3]][:-1]))
            spans.append((last[2], smooth(points)))
            if not any((a[:3], b[:3]) in forbidden for a, b in pairwise(states)):
                return Path(spans, vias)
        return None

    def _wire_astar(self, net, grid, starts, ends, end, layers, masks, via_mask, domains, midpoint_masks,
                    forbidden, max_vias):
        ordinal = count()
        queue, distances, parents = [], {}, {}
        end_layers = {key[2] for key in ends}

        def visit(state, parent, cost):
            if cost + 1e-10 < distances.get(state, float("inf")):
                parents[state] = parent
                distances[state] = cost
                point = grid.point(*state[:2])
                h = octile(point, end) + (4 if state[2] not in end_layers else 0)
                heappush(queue, (cost + 1.2 * h, next(ordinal), cost, state))

        for position, points in starts.items():
            visit((*position, 0), None, dist(*points))
        popped = 0
        while queue:
            _, _, cost, state = heappop(queue)
            if cost != distances[state]:
                continue
            x, y, layer, count_vias = state
            if state[:3] in ends:
                return restore(parents, state)
            popped += 1
            if popped % 128 == 0 and (popped > 10_000 or self.timed_out):
                return None
            mask = masks[layer]
            for dx, dy in DIRECTIONS:
                nx, ny = x + dx, y + dy
                dest = nx, ny, layer
                if not grid.contains(nx, ny) or not mask[nx, ny] or (state[:3], dest) in forbidden:
                    continue
                mid_key = layer, dx, dy
                if mid_key not in midpoint_masks:
                    midpoint_masks[mid_key] = grid.raster(domains[layer], dx * grid.pitch / 2, dy * grid.pitch / 2)
                if not midpoint_masks[mid_key][x, y]:
                    continue
                length = hypot(dx, dy) * grid.pitch
                point = grid.point(nx, ny)
                visit((*dest, count_vias), state, cost + length * (1 + self.cost(net, layer, point)))
            if via_mask is not None and count_vias < max_vias and via_mask[x, y]:
                for other in layers:
                    dest = x, y, other
                    if other != layer and masks[other][x, y] and (state[:3], dest) not in forbidden:
                        visit((*dest, count_vias + 1), state, cost + 4)
        return None


def restore(parents, state):
    path = []
    while state is not None:
        path.append(state)
        state = parents[state]
    return list(reversed(path))
