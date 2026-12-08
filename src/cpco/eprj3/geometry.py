"""Bounding boxes for PCB paths. Source coordinates are in mil."""

import math
from collections.abc import Iterable, Iterator
from typing import Any

from cpco.ir import BBox2D, mil_to_mm

XY = tuple[float, float]


def bbox_from_points(points: Iterable[XY]) -> BBox2D | None:
    points = list(points)
    if not points:
        return None
    xs, ys = zip(*points)
    return BBox2D(
        min_x_mm=mil_to_mm(min(xs)), min_y_mm=mil_to_mm(min(ys)),
        max_x_mm=mil_to_mm(max(xs)), max_y_mm=mil_to_mm(max(ys)),
    )


def rotate(x: float, y: float, angle: float) -> XY:
    radians = math.radians(angle)
    c, s = math.cos(radians), math.sin(radians)
    return x * c - y * s, x * s + y * c


def _numeric(values: list[Any], size: int) -> bool:
    return len(values) == size and all(type(value) in (int, float) for value in values)


def _arc_extrema(start: XY, end: XY, angle: float) -> Iterator[XY]:
    sweep = math.radians(angle)
    if start == end or not 0 < abs(sweep) < math.tau:
        return
    dx, dy = end[0] - start[0], end[1] - start[1]
    offset = 0.5 / math.tan(sweep / 2)
    cx = (start[0] + end[0]) / 2 - dy * offset
    cy = (start[1] + end[1]) / 2 + dx * offset
    radius = math.hypot(start[0] - cx, start[1] - cy)
    initial = math.atan2(start[1] - cy, start[0] - cx)
    for quadrant in range(4):
        heading = quadrant * math.pi / 2
        delta = heading - initial if sweep > 0 else initial - heading
        if delta % math.tau <= abs(sweep):
            yield cx + radius * math.cos(heading), cy + radius * math.sin(heading)


def path_points(path: list[Any]) -> Iterator[XY]:
    """Yield boundary points for PCB rectangles, circles and segmented paths."""
    if not path:
        return
    if isinstance(path[0], list):
        for ring in path:
            if isinstance(ring, list):
                yield from path_points(ring)
        return
    current = None
    if _numeric(path[:2], 2):
        current = path[0], path[1]
        yield current
    index = 0
    while index < len(path):
        command = path[index]
        if not isinstance(command, str):
            index += 1
            continue
        end = index + 1
        while end < len(path) and not isinstance(path[end], str):
            end += 1
        values = path[index + 1:end]
        if command == "R" and _numeric(values[:4], 4):
            x, y, width, height = values[:4]
            angle = values[4] if len(values) >= 5 else 0
            for dx, dy in ((0, 0), (width, 0), (width, -height), (0, -height)):
                rx, ry = rotate(dx, dy, angle)
                yield x + rx, y + ry
        elif command == "CIRCLE" and _numeric(values, 3):
            x, y, radius = values
            yield x - radius, y - radius
            yield x + radius, y + radius
        elif command in {"ARC", "CARC"} and _numeric(values, 3):
            endpoint = values[1], values[2]
            if command == "ARC" and current is not None:
                yield from _arc_extrema(current, endpoint, values[0])
            current = endpoint
            yield current
        elif command in {"L", "M", "C"}:
            for offset in range(0, len(values), 2):
                pair = values[offset:offset + 2]
                if _numeric(pair, 2):
                    current = pair[0], pair[1]
                    yield current
        index = end
