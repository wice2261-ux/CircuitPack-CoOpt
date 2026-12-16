"""Convert EasyEDA Pro PCB contours from mil to millimeters."""

import math
from dataclasses import dataclass
from numbers import Real

from shapely import make_valid
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from cpco.ir import mil_to_mm

from .._geometry import arc_points, circular_points
from ..protocol.board import Ring, XY


@dataclass(frozen=True)
class PathPolygon:
    polygon: Polygon
    exact: bool
    approximation_tol_mm: float


def _xy(x: float, y: float) -> XY:
    return mil_to_mm(x), mil_to_mm(y)


def _pairs(values) -> Ring:
    if len(values) % 2:
        raise ValueError(f"Expected x/y coordinate pairs, got {values!r}")
    points = [_xy(x, y) for x, y in zip(values[::2], values[1::2])]
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
        raise ValueError("Non-finite PCB contour")
    return points


def _rect(values, tolerance: float) -> tuple[Ring, bool]:
    if not 4 <= len(values) <= 7:
        raise ValueError(f"Invalid R rectangle parameters: {values!r}")
    x, y, width, height = map(mil_to_mm, values[:4])
    angle = math.radians(values[4] if len(values) >= 5 else 0)
    # Folder exports use the last value for radius. Other versions insert a winding flag.
    radius = min(abs(width) / 2, abs(height) / 2, mil_to_mm(values[-1])) if len(values) >= 6 else 0
    w, h = abs(width), abs(height)
    if radius > 0:
        corners = [((radius, -radius), math.pi / 2), ((radius, -h + radius), math.pi),
                   ((w - radius, -h + radius), 3 * math.pi / 2), ((w - radius, -radius), 0)]
        points = [point for center, heading in corners
                  for point in circular_points(center, radius, heading, math.pi / 2, tolerance)]
    else:
        points = [(0, 0), (w, 0), (w, -h), (0, -h)]
    sx, sy = math.copysign(1, width), math.copysign(1, height)
    c, s = math.cos(angle), math.sin(angle)
    return [(x + u * sx * c - v * sy * s, y + u * sx * s + v * sy * c) for u, v in points], radius <= 0


def _bezier(start: XY, a: XY, b: XY, end: XY, tolerance: float) -> Ring:
    chord = LineString([start, end])
    if max(chord.distance(Point(a)), chord.distance(Point(b))) <= tolerance:
        return [end]
    ab, bc, cd = [(0.5 * (x + u), 0.5 * (y + v)) for (x, y), (u, v) in
                  ((start, a), (a, b), (b, end))]
    left = ((ab[0] + bc[0]) / 2, (ab[1] + bc[1]) / 2)
    right = ((bc[0] + cd[0]) / 2, (bc[1] + cd[1]) / 2)
    middle = ((left[0] + right[0]) / 2, (left[1] + right[1]) / 2)
    return _bezier(start, ab, left, middle, tolerance) + _bezier(middle, right, cd, end, tolerance)


def path_contours_mm(path, tolerance: float) -> list[tuple[Ring, bool]]:
    """Parse the path without closing it, for both contours and stroked copper."""
    if not path:
        return []
    if isinstance(path[0], (list, tuple)):
        return [contour for subpath in path for contour in path_contours_mm(subpath, tolerance)]
    commands = []
    for token in path:
        if isinstance(token, str):
            commands.append((token.upper(), []))
        elif isinstance(token, Real) and not isinstance(token, bool) and math.isfinite(token):
            if not commands:
                commands.append(("M", []))
            commands[-1][1].append(token)
        elif isinstance(token, bool) and commands and commands[-1][0] in {"R", "CIRCLE"}:
            commands[-1][1].append(int(token))
        else:
            raise ValueError(f"Unexpected PCB path token {token!r}")
    contours = []
    points: Ring = []
    exact = True
    for command, values in commands:
        if command in {"M", "R", "CIRCLE"} and points:
            contours.append((points, exact))
            points, exact = [], True
        if command in {"M", "L"}:
            points.extend(_pairs(values))
        elif command == "R":
            ring, sharp = _rect(values, tolerance)
            contours.append((ring + ring[:1], sharp))
        elif command == "CIRCLE" and len(values) in {3, 4}:
            ring = circular_points(_xy(*values[:2]), mil_to_mm(values[2]), 0, math.tau, tolerance)
            contours.append((ring[:-1] + ring[:1], False))
        elif command in {"ARC", "CARC"} and points and len(values) % 3 == 0:
            for angle, x, y in zip(values[::3], values[1::3], values[2::3]):
                points.extend(arc_points(points[-1], _xy(x, y), angle, tolerance)[1:])
                exact = exact and not angle
        elif command == "C" and points and len(values) % 6 == 0:
            pairs = _pairs(values)
            for a, b, end in zip(pairs[::3], pairs[1::3], pairs[2::3]):
                points.extend(_bezier(points[-1], a, b, end, tolerance))
                exact = False
        elif command in {"Z", "CLOSE"} and points and not values:
            points.append(points[0])
        else:
            raise ValueError(f"Invalid or unsupported PCB path command {command!r}: {values!r}")
    if points:
        contours.append((points, exact))
    return contours


def polygon_parts(geometry):
    if geometry.geom_type == "Polygon" and not geometry.is_empty:
        yield orient(geometry)
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygon_parts(part)


def contours_to_polygons(contours, tolerance: float) -> list[PathPolygon]:
    """Build shells, holes and nested islands from geometric containment."""
    rings = []
    for points, exact in contours:
        if len(set(points)) < 3:
            continue
        raw = Polygon(points)
        for polygon in polygon_parts(raw if raw.is_valid else make_valid(raw)):
            if polygon.area > 0:
                rings.append((polygon, exact and raw.is_valid))
    rings.sort(key=lambda item: -item[0].area)
    parents: list[int | None] = []
    depths = []
    for index, (polygon, _) in enumerate(rings):
        parent = next((j for j in range(index - 1, -1, -1)
                       if rings[j][0].area > polygon.area and rings[j][0].covers(polygon)), None)
        parents.append(parent)
        depths.append(0 if parent is None else depths[parent] + 1)
    output = []
    for index, (shell, exact) in enumerate(rings):
        if depths[index] % 2:
            continue
        holes = [item for j, item in enumerate(rings) if parents[j] == index]
        result = Polygon(shell.exterior, [*shell.interiors, *(p.exterior for p, _ in holes)])
        for polygon in polygon_parts(result if result.is_valid else make_valid(result)):
            output.append(PathPolygon(polygon, exact and all(flag for _, flag in holes) and result.is_valid,
                                      tolerance))
    return output


def path_to_polygons_mm(path, approximation_tol_mm: float = 0.02) -> list[PathPolygon]:
    """Return closed CCW Shapely polygons, including holes, with approximation metadata."""
    if not 0 < approximation_tol_mm <= 0.02:
        raise ValueError("PCB curve tolerance must be positive and at most 0.02 mm")
    contours = path_contours_mm(path, approximation_tol_mm)
    return contours_to_polygons(contours, approximation_tol_mm)
