"""Geometry domains and an exact, independent check of proposed copper."""

from collections import defaultdict

from shapely import STRtree, prepare
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

from ..eval.auditor import _outline
from ..eval.copper import Copper, copper_primitives
from ..protocol import RoutingResultV2

MARGIN = 0.00005


def path_shape(points):
    return LineString(points) if len(set(points)) > 1 else Point(points[0])


class ClearanceIndex:
    def __init__(self, board, contract, poses, tracks, vias, local_window):
        self.board = board
        self.active = tuple(board.active_copper_layers)
        self.rules = defaultdict(list)
        for rule in contract.net_classes:
            for net in rule.nets:
                self.rules[net].append(rule)
        self.outline, self.cutouts = _outline(board)
        if local_window:
            window = box(*local_window.bounds)
            self.outline = self.outline.intersection(window) if self.outline is not None else window
        self.constraints = defaultdict(list)
        self.keepins = defaultdict(list)
        for region in board.geometry_regions:
            for layer in self.active:
                if not region.applies_to([layer]):
                    continue
                if region.kind == "route_keepin":
                    self.keepins[layer].append(region.polygon)
                elif region.kind == "keepout":
                    prohibited = {p.upper() for p in region.prohibit_types}
                    for kind in ("TRACK", "VIA"):
                        if not prohibited or kind in prohibited or "COPPER" in prohibited:
                            self.constraints[kind, layer].append(region.polygon)
        self.keepins = {layer: unary_union(areas) for layer, areas in self.keepins.items()}
        routing = RoutingResultV2(tracks=tracks, vias=vias)
        self.vip_allowed = {(c.id, p.pad_number, p.pad_id, p.net)
                            for c in board.components for p in c.pads if p.allow_via_in_pad}
        self.items = defaultdict(list)
        for item in copper_primitives(board, poses, routing):
            for layer in item.layers:
                self.items[layer].append(item)
        self._reset_index()

    def _reset_index(self):
        self.trees = {layer: STRtree([item.geometry for item in self.items[layer]]) for layer in self.active}
        self.domains = {}
        self.limits = {}
        self.max_clearance = max([self.board.default_clearance_mm] +
                                 [rule.clearance_mm for rules in self.rules.values() for rule in rules])

    def rule(self, net):
        rules = self.rules.get(net, ())
        if rules:
            rule = rules[0]
            return rule.width_mm, self.clearance(net), rule.via_drill_mm, rule.via_diameter_mm
        return (self.board.default_track_width_mm, self.board.default_clearance_mm,
                self.board.default_via_drill_mm, self.board.default_via_diameter_mm)

    def clearance(self, net):
        return max((rule.clearance_mm for rule in self.rules.get(net, ())),
                   default=self.board.default_clearance_mm)

    def _limit(self, layer, radius):
        key = layer, radius
        if key not in self.limits:
            limit = self.outline
            if layer in self.keepins:
                keepin = self.keepins[layer]
                limit = limit.intersection(keepin) if limit is not None else keepin
            if limit is not None:
                limit = limit.buffer(-radius - MARGIN, quad_segs=16)
                prepare(limit)
            self.limits[key] = limit
        return self.limits[key]

    def domain(self, net, radius, layers, kind, bounds):
        """Approximate centerline domain for search. Exact checks gate emission."""
        key = net, radius, layers, kind, bounds
        if key not in self.domains:
            area = box(*bounds)
            own = self.clearance(net)
            for layer in layers:
                limit = self._limit(layer, radius)
                if limit is not None:
                    area = area.intersection(limit)
                if area.is_empty:
                    break
                forbidden = [shape.buffer(radius + MARGIN, quad_segs=12)
                             for shape in self.constraints[kind, layer]]
                if not self.cutouts.is_empty:
                    forbidden.append(self.cutouts.buffer(radius + MARGIN, quad_segs=12))
                x0, y0, x1, y1 = area.bounds
                reach = radius + self.max_clearance
                for i in self.trees[layer].query(box(x0 - reach, y0 - reach, x1 + reach, y1 + reach)):
                    item = self.items[layer][i]
                    if kind == "VIA" and item.kind == "PAD" and item.endpoint not in self.vip_allowed:
                        forbidden.append(item.geometry.buffer(self.rule(net)[2] / 2 + MARGIN))
                    if item.net != net:
                        forbidden.append(item.geometry.buffer(radius + max(own, self.clearance(item.net)) +
                                                              MARGIN, quad_segs=12))
                if forbidden:
                    area = area.difference(unary_union(forbidden))
            prepare(area)
            self.domains[key] = area
        return self.domains[key]

    def permits(self, net, points, radius, layers, kind):
        shape = path_shape(points)
        own = self.clearance(net)
        for layer in layers:
            limit = self._limit(layer, radius)
            if limit is not None and not limit.covers(shape):
                return False
            if not self.cutouts.is_empty and shape.distance(self.cutouts) <= radius + MARGIN:
                return False
            if any(shape.distance(keepout) <= radius + MARGIN for keepout in self.constraints[kind, layer]):
                return False
            for index in self.trees[layer].query(shape, predicate="dwithin",
                                                 distance=radius + self.max_clearance + MARGIN):
                item = self.items[layer][index]
                if (kind == "VIA" and item.kind == "PAD" and item.endpoint not in self.vip_allowed
                        and shape.distance(item.geometry) <= self.rule(net)[2] / 2 + MARGIN):
                    return False
                minimum = radius + max(own, self.clearance(item.net)) + MARGIN
                if item.net != net and shape.distance(item.geometry) < minimum:
                    return False
        return True

    def add(self, tracks, vias):
        for track in tracks:
            points = [(track.start_x_mm, track.start_y_mm), (track.end_x_mm, track.end_y_mm)]
            core = path_shape(points)
            self.items[track.layer_id].append(Copper(
                track.id, "TRACK", track.net, (track.layer_id,), core.buffer(track.width_mm / 2, quad_segs=32),
                centerline=core))
        for via in vias:
            center = Point(via.x_mm, via.y_mm)
            item = Copper(via.id, "VIA", via.net, self.active, center.buffer(via.diameter_mm / 2, quad_segs=32),
                          center)
            for layer in self.active:
                self.items[layer].append(item)
        if tracks or vias:
            self._reset_index()
