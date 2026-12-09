#!/usr/bin/env python3
"""Route CPCO's RoutingRequest JSON and emit RoutingOutput JSON with the standard library."""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations, count, pairwise
from pathlib import Path

XY = tuple[float, float]
Segment = tuple[int, XY, XY]
Box = tuple[float, float, float, float]
Node = tuple[int, XY]
_ALL_LAYERS = 12
_EPS = 1e-8


@dataclass(frozen=True)
class Terminal:
    ref: str
    component_id: str
    pin: str
    net: str
    point: XY
    layers: tuple[int, ...]
    bounds: Box

    @property
    def nodes(self) -> tuple[Node, ...]:
        return tuple((layer, self.point) for layer in self.layers)

    def matches(self, ref: str) -> bool:
        return ref in (self.ref, self.component_id)


def _distance(a: XY, b: XY) -> float:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _box(data: dict) -> Box:
    return data["min_x_mm"], data["min_y_mm"], data["max_x_mm"], data["max_y_mm"]


def _bounds(a: XY, b: XY, padding: float = 0.0) -> Box:
    return min(a[0], b[0]) - padding, min(a[1], b[1]) - padding, max(a[0], b[0]) + padding, max(a[1], b[1]) + padding


def _inside(point: XY, box: Box, margin: float = 0.0) -> bool:
    return box[0] - margin <= point[0] <= box[2] + margin and box[1] - margin <= point[1] <= box[3] + margin


def _intersects(start: XY, end: XY, box: Box, margin: float) -> bool:
    """Clip a line against the expanded rectangle, including its boundary."""
    low, high = 0.0, 1.0
    for axis in range(2):
        origin, step = start[axis], end[axis] - start[axis]
        lower, upper = box[axis] - margin, box[axis + 2] + margin
        if abs(step) < _EPS:
            if not lower <= origin <= upper:
                return False
        else:
            entry, exit = sorted(((lower - origin) / step, (upper - origin) / step))
            low, high = max(low, entry), min(high, exit)
            if low > high:
                return False
    return True


def _terminals(board: dict, plan: dict, layers: tuple[int, ...]):
    poses = {pose["comp_id"]: pose for pose in plan["poses"]}
    placed = [(part, poses.get(part["id"], part)) for part in board.get("components", [])]
    nets = defaultdict(list)
    pads = []
    for part, pose in placed:
        angle = math.radians(pose["angle_deg"])
        cosine, sine = math.cos(angle), math.sin(angle)
        for pad in part.get("pads", []):
            x, y = pad["rel_x_mm"], pad["rel_y_mm"]
            point = (round(pose["x_mm"] + cosine * x - sine * y, 10),
                     round(pose["y_mm"] + sine * x + cosine * y, 10))
            layer = pad["layer_id"]
            if layer in (1, 2) and part["layer"] != pose["layer"]:
                layer = 3 - layer
            accessible = layers if layer == _ALL_LAYERS else (layer,) if layer in layers else ()
            wx, wy = pad["width_mm"] / 2, pad["height_mm"] / 2
            dx, dy = abs(cosine) * wx + abs(sine) * wy, abs(sine) * wx + abs(cosine) * wy
            bounds = point[0] - dx, point[1] - dy, point[0] + dx, point[1] + dy
            terminal = Terminal(part["designator"], part["id"], pad["pad_number"], pad["net"], point, accessible, bounds)
            pads.append(terminal)
            if terminal.net:
                nets[terminal.net].append(terminal)
    return placed, pads, {net: terminals for net, terminals in nets.items() if len(terminals) > 1}


def _segment(track: dict) -> Segment:
    return (track["layer_id"], (track["start_x_mm"], track["start_y_mm"]),
            (track["end_x_mm"], track["end_y_mm"]))


def _offset_waypoints(a: XY, b: XY, keepouts: list[Box], margin: float):
    """Try both bend orders, then bend around the bounds of known obstacles."""
    x, y = a
    u, v = b
    yield a, (u, y), b
    yield a, (x, v), b
    clearance = margin + 0.1
    x_turns = {x - 1, x + 1, u - 1, u + 1, (x + u) / 2}
    y_turns = {y - 1, y + 1, v - 1, v + 1, (y + v) / 2}
    for left, bottom, right, top in keepouts:
        x_turns.update((left - clearance, right + clearance))
        y_turns.update((bottom - clearance, top + clearance))
    for turn in sorted(x_turns):
        yield a, (turn, y), (turn, v), b
    for turn in sorted(y_turns):
        yield a, (x, turn), (u, turn), b


def _candidates(a: Terminal, b: Terminal, outer: tuple[int, ...], keepouts: list[Box], margin: float):
    horizontal, vertical = outer[0], outer[-1]
    if not a.layers or not b.layers:
        return
    for points in _offset_waypoints(a.point, b.point, keepouts, margin):
        segments = tuple((horizontal if start[1] == end[1] else vertical, start, end)
                         for start, end in pairwise(points) if start != end)
        if not segments:
            vias = () if set(a.layers) & set(b.layers) else (a.point,)
        else:
            vias = tuple(dict.fromkeys(
                ([a.point] if segments[0][0] not in a.layers else [])
                + [previous[2] for previous, following in pairwise(segments) if previous[0] != following[0]]
                + ([b.point] if segments[-1][0] not in b.layers else [])
            ))
        yield sum(_distance(start, end) for _, start, end in segments), segments, vias


class Copper:
    """Keepout and clearance checks for the candidate traces and through-vias."""

    def __init__(self, board: dict, pads: list[Terminal], layers: tuple[int, ...]):
        self.outline = _box(board["board_outline_bbox"]) if board.get("board_outline_bbox") else None
        self.layers = layers
        self.track_zones = defaultdict(list)
        self.via_zones = []
        for zone in board.get("keepouts", []):
            if not zone.get("bbox") or zone["layer_id"] not in (*layers, _ALL_LAYERS):
                continue
            area = _box(zone["bbox"])
            zone_layers = layers if zone["layer_id"] == _ALL_LAYERS else (zone["layer_id"],)
            prohibitions = {kind.upper() for kind in zone["prohibit_types"]}
            if not prohibitions or "TRACK" in prohibitions:
                for layer in zone_layers:
                    self.track_zones[layer].append(area)
            if not prohibitions or "VIA" in prohibitions:
                self.via_zones.append(area)
        self.obstacles = defaultdict(list)
        for pad in pads:
            for layer in pad.layers:
                self.obstacles[layer].append((pad.net, pad.bounds, 0.0))

    def add_track(self, track: dict, clearance: float = 0.0):
        layer, start, end = _segment(track)
        self.obstacles[layer].append((track["net"], _bounds(start, end, track["width_mm"] / 2), clearance))

    def add_via(self, via: dict, clearance: float = 0.0):
        xy = (via["x_mm"], via["y_mm"])
        for layer in self.layers:
            self.obstacles[layer].append((via["net"], _bounds(xy, xy, via["diameter_mm"] / 2), clearance))

    def obstruction(self, net: str, segments, vias, width: float, diameter: float, clearance: float):
        for layer, start, end in segments:
            if self.outline and not all(_inside(point, self.outline, -width / 2) for point in (start, end)):
                return layer, _bounds(start, end)
            for box in self.track_zones[layer]:
                if _intersects(start, end, box, width / 2):
                    return layer, box
            for other_net, box, other_clearance in self.obstacles[layer]:
                if other_net != net and _intersects(start, end, box, width / 2 + max(clearance, other_clearance)):
                    return layer, box
        for point in vias:
            if len(self.layers) < 2 or self.outline and not _inside(point, self.outline, -diameter / 2):
                return self.layers[0], _bounds(point, point, diameter / 2)
            for box in self.via_zones:
                if _inside(point, box, diameter / 2):
                    return self.layers[0], box
            for layer in self.layers:
                for other_net, box, other_clearance in self.obstacles[layer]:
                    if other_net != net and _inside(point, box, diameter / 2 + max(clearance, other_clearance)):
                        return layer, box
        return None


def _delta(a: XY, b: XY) -> XY:
    return b[0] - a[0], b[1] - a[1]


def _cross(a: XY, b: XY) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _crossing(first: Segment, second: Segment) -> XY | None:
    _, a, b = first
    _, c, d = second
    ab, cd = _delta(a, b), _delta(c, d)
    denominator = _cross(ab, cd)
    if abs(denominator) <= _EPS:
        return None  # Collinear segments are already split at each other's endpoints.
    ac = _delta(a, c)
    t, u = _cross(ac, cd) / denominator, _cross(ac, ab) / denominator
    if 0 <= t <= 1 and 0 <= u <= 1:
        return round(a[0] + t * ab[0], 10), round(a[1] + t * ab[1], 10)
    return None


class Network:
    """Measure connectivity and routed lengths, with via edges joining copper layers."""

    def __init__(self, net: str, terminals: list[Terminal], tracks: list[dict], vias: list[dict], layers):
        self.edges: dict[Node, dict[Node, float]] = defaultdict(dict)
        points = defaultdict(set)
        for terminal in terminals:
            self.join_layers(terminal.point, terminal.layers)
            for layer in terminal.layers:
                points[layer].add(terminal.point)
        for via in vias:
            if via["net"] == net:
                xy = (via["x_mm"], via["y_mm"])
                self.join_layers(xy, layers)
                for layer in layers:
                    points[layer].add(xy)
        segments = [_segment(track) for track in tracks if track["net"] == net]
        for layer, start, end in segments:
            points[layer].update((start, end))
        for first, second in combinations(segments, 2):
            if first[0] == second[0] and (xy := _crossing(first, second)) is not None:
                points[first[0]].add(xy)
        for layer, start, end in segments:
            limit = _bounds(start, end)
            on_segment = sorted(point for point in points[layer]
                                if _inside(point, limit, _EPS)
                                and abs(_cross(_delta(start, point), _delta(start, end))) < _EPS)
            for a, b in pairwise(on_segment):
                self.connect((layer, a), (layer, b), math.dist(a, b))

    def connect(self, a: Node, b: Node, length: float):
        self.edges[a][b] = self.edges[b][a] = length

    def join_layers(self, point: XY, layers: tuple[int, ...]):
        for a, b in pairwise(layers):
            self.connect((a, point), (b, point), 0.0)

    def distances(self, terminal: Terminal) -> dict[Node, float]:
        distances = dict.fromkeys(terminal.nodes, 0.0)
        queue = [(0.0, node) for node in terminal.nodes]
        while queue:
            length, node = heappop(queue)
            if length > distances[node]:
                continue
            for adjacent, edge_length in self.edges[node].items():
                new_length = length + edge_length
                if new_length < distances.get(adjacent, math.inf):
                    distances[adjacent] = new_length
                    heappush(queue, (new_length, adjacent))
        return distances


def _decoupling_links(terminals: list[Terminal], rules: list[dict]):
    for rule in rules:
        choices = (
            (_distance(cap.point, target.point), i, j)
            for i, cap in enumerate(terminals) if cap.matches(rule["cap_ref"])
            for j, target in enumerate(terminals) if i != j and target.matches(rule["target_ic"])
            and (not rule["target_pin"] or rule["target_pin"] == target.pin)
        )
        nearest = min(choices, default=None)
        if nearest:
            yield nearest[1], nearest[2], rule


def _hotspots(blocked: Counter, placed, fixed: set[str]) -> list[dict]:
    hotspots = []
    for (layer, box), overflow in blocked.most_common(5):
        left, bottom, right, top = box
        center = (left + right) / 2, (bottom + top) / 2
        push = {}
        for part, pose in placed:
            point = pose["x_mm"], pose["y_mm"]
            if part.get("locked") or fixed.intersection((part["id"], part["designator"])) or not _inside(point, box, 2):
                continue
            dx, dy = _delta(center, point)
            distance = math.hypot(dx, dy)
            push[part["designator"]] = (dx / distance, dy / distance) if distance else (1.0, 0.0)
        hotspots.append({
            "bbox": dict(zip(("min_x_mm", "min_y_mm", "max_x_mm", "max_y_mm"), box)),
            "layer": {1: "TOP", 2: "BOTTOM"}.get(layer, f"INNER_{layer}"),
            "overflow": overflow, "blocking_components": list(push), "push_vectors_mm": push,
        })
    return hotspots


def route(request: dict) -> dict:
    board, contract = request["board"], request["contract"]
    iteration = request.get("iteration", 0)
    layers = (1,)
    if board.get("copper_layer_count", 2) >= 2:
        inner = sorted(layer["layer_id"] for layer in board.get("layers", [])
                       if layer["is_copper"] and layer["layer_id"] not in (1, 2, _ALL_LAYERS))
        layers = (1, 2, *inner[:board["copper_layer_count"] - 2])
    outer = layers[:2]
    placed, pads, nets = _terminals(board, request["placement"], layers)
    copper = Copper(board, pads, layers)
    rules = {net: rule for rule in contract.get("net_classes", []) for net in rule["nets"]}
    pairs = {pair["name"]: pair for pair in board.get("diff_pairs", [])}
    pairs.update((pair["name"], pair) for pair in contract.get("diff_pairs", []))
    diff_widths = {pair[key]: pair.get("width_mm", 0.15)
                   for pair in pairs.values() for key in ("positive_net", "negative_net")}
    tracks = [track for track in board.get("tracks", []) if track.get("locked")]
    vias = [via for via in board.get("vias", []) if via.get("locked")]
    for track in tracks:
        copper.add_track(track, rules.get(track["net"], {}).get("clearance_mm", 0.0))
    for via in vias:
        copper.add_via(via, rules.get(via["net"], {}).get("clearance_mm", 0.0))
    used_ids = {primitive["id"] for kind in ("tracks", "vias") for primitive in board.get(kind, [])}
    serial = count()

    def new_id():
        identifier = f"example_hv_{iteration}_{next(serial)}"
        while identifier in used_ids:
            identifier = f"example_hv_{iteration}_{next(serial)}"
        return identifier

    unrouted, detours = [], []
    blocked = Counter()
    keepouts = list(dict.fromkeys(box for boxes in copper.track_zones.values() for box in boxes))
    keepouts.extend(box for box in copper.via_zones if box not in keepouts)
    decoupling = contract.get("decoupling", [])
    for net, terminals in sorted(nets.items(), key=lambda item: (
        not any(rule["power_net"] == item[0] for rule in decoupling), item[0] not in diff_widths, item[0],
    )):
        net_class = rules.get(net, {})
        width = diff_widths.get(net, net_class.get("width_mm", 0.2))
        diameter, drill = net_class.get("via_diameter_mm", 0.6), net_class.get("via_drill_mm", 0.3)
        clearance = net_class.get("clearance_mm", 0.0)
        preferred = list(_decoupling_links(terminals, [
            rule for rule in decoupling if rule["power_net"] in ("", net)
        ]))
        link_order = list(dict.fromkeys(
            [tuple(sorted((i, j))) for i, j, _ in preferred]
            + sorted(combinations(range(len(terminals)), 2),
                     key=lambda link: _distance(terminals[link[0]].point, terminals[link[1]].point))
        ))
        network = Network(net, terminals, tracks, vias, layers)
        via_points = {(via["x_mm"], via["y_mm"]) for via in vias if via["net"] == net}
        segment_keys = {
            (layer, *sorted((a, b))) for layer, a, b in map(_segment, (t for t in tracks if t["net"] == net))
        }
        failures = Counter()
        for i, j in link_order:
            a, b = terminals[i], terminals[j]
            if set(b.nodes) & network.distances(a).keys():
                continue
            candidates = sorted(_candidates(a, b, outer, keepouts, max(width, diameter) / 2),
                                key=lambda path: (path[0], len(path[2])))
            failure = None
            for _, segments, transitions in candidates:
                new_vias = tuple(point for point in transitions if point not in via_points)
                obstruction = copper.obstruction(net, segments, new_vias, width, diameter, clearance)
                if obstruction:
                    failure = failure or obstruction
                    continue
                for layer, start, end in segments:
                    network.connect((layer, start), (layer, end), _distance(start, end))
                    key = (layer, *sorted((start, end)))
                    if key in segment_keys:
                        continue
                    track = {
                        "id": new_id(), "net": net, "layer_id": layer, "width_mm": width,
                        "start_x_mm": start[0], "start_y_mm": start[1],
                        "end_x_mm": end[0], "end_y_mm": end[1],
                    }
                    tracks.append(track)
                    copper.add_track(track, clearance)
                    segment_keys.add(key)
                for point in new_vias:
                    network.join_layers(point, layers)
                    via = {
                        "id": new_id(), "net": net, "x_mm": point[0], "y_mm": point[1],
                        "diameter_mm": diameter, "drill_mm": drill,
                    }
                    vias.append(via)
                    copper.add_via(via, clearance)
                    via_points.add(point)
                break
            else:
                if failure is not None:
                    failures[failure] += 1

        network = Network(net, terminals, tracks, vias, layers)
        connected = network.distances(terminals[0]).keys()
        if any(not set(terminal.nodes) & connected for terminal in terminals[1:]):
            unrouted.append(net)
            blocked.update(failures)
        for i, j, rule in preferred:
            distances = network.distances(terminals[i])
            length = min((distances[node] for node in terminals[j].nodes if node in distances), default=None)
            if length is not None and length > rule["max_dist_mm"]:
                detours.append({
                    "cap_ref": rule["cap_ref"], "target": rule["target_ic"],
                    "routed_len_mm": length, "limit_mm": rule["max_dist_mm"],
                })

    via_counts = Counter(via["net"] for via in vias)
    violations = [{
        "pair_name": pair["name"], "issue": "via_limit_exceeded",
        "components": pair.get("flow_chain", []), "suggested_action": "reduce_vias",
    } for pair in pairs.values() if any(
        via_counts[pair[key]] > pair.get("max_vias", 2) for key in ("positive_net", "negative_net")
    )]
    fixed = {lock["comp_ref"] for lock in contract.get("spatial_locks", []) if lock["lock_type"] == "fixed"}
    ratio = 1 - len(unrouted) / len(nets) if nets else 1.0
    return {
        "result": {
            "engine_name": "example-hv-cli-router", "tracks": tracks, "vias": vias,
            "metrics": {
                "routed_ratio": ratio, "unrouted_net_count": len(unrouted), "via_count": len(vias),
                "total_track_length_mm": sum(math.dist(start, end) for _, start, end in map(_segment, tracks)),
            },
        },
        "feedback": {
            "iteration": iteration, "converged": not (unrouted or detours or violations),
            "routed_ratio": ratio, "unrouted_nets": sorted(unrouted),
            "congestion_hotspots": _hotspots(blocked, placed, fixed),
            "diff_pair_violations": violations, "decoupling_detours": detours,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Read a RoutingRequest file. Defaults to stdin.")
    parser.add_argument("--output", type=Path, help="Write a RoutingOutput file. Defaults to stdout.")
    args = parser.parse_args()
    request = json.loads(args.input.read_bytes() if args.input else sys.stdin.buffer.read())
    result = json.dumps(route(request), allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(result)


if __name__ == "__main__":
    main()
