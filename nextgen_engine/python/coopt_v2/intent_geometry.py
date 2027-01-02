"""Canonical placement conventions shared by seed, solver and geometry audit."""
from math import ceil, cos, radians, sin

from cpco.pack.clustering import mating_axis


def slots(array):
    """Row-major template, centered on the actual members, even for partial rows."""
    n = len(array.members)
    raw = array.layout_slots
    if raw is None:
        cols = array.cols or ceil(n / array.rows)
        if array.pattern == "linear" and array.axis == "Y":
            cols = 1
        elif array.pattern == "mirror" and array.rows == 1 and array.axis == "X":
            cols = ceil(n / 2)
        elif array.pattern == "common_centroid" and array.rows == 1:
            cols = ceil(n ** .5)
        raw = [(i % cols, i // cols) for i in range(n)]
        if array.pattern == "common_centroid":
            # Consecutive matched elements occupy diametrically opposed sites.
            raw = [raw[i // 2 if i % 2 == 0 else n - 1 - i // 2] for i in range(n)]
    sx, sy = map(sum, zip(*raw))
    return [((x*n-sx)/n, (y*n-sy)/n) for x, y in raw]


def reflected(array, slot):
    """Half-turn on the positive half across the specified mirror axis."""
    return array.orientation_mode == "mirrored" and slot[1 if array.axis == "X" else 0] > 0


def _rotate(point, angle_deg, layer):
    x, y = point
    if layer == "BOTTOM":
        x = -x
    a = radians(angle_deg)
    return x*cos(a)-y*sin(a), x*sin(a)+y*cos(a)


def sensitive_offset(array, ref, angle_deg, layer):
    return _rotate(array.sensitive_offsets_mm.get(ref, (0, 0)), angle_deg, layer)


def direction(axis):
    """X denotes the X coordinate (align X means equal X), positive by default."""
    return (int(axis in {"Y", "+Y", "-Y", "NORTH", "TOP", "SOUTH", "BOTTOM"}),
            -1 if axis in {"-X", "-Y", "LEFT", "WEST", "BOTTOM", "SOUTH"} else 1)


def facing_vector(comp, angle_deg, layer):
    axis = mating_axis(comp)
    if axis is None:
        x = sum(p.rel_x_mm + p.copper_offset_x_mm for p in comp.pads)
        y = sum(p.rel_y_mm + p.copper_offset_y_mm for p in comp.pads)
        axis = (x, y) if abs(x)+abs(y) > 1e-8 else (1, 0)
    x, y = _rotate(axis, angle_deg, layer)
    if abs(x) >= abs(y):
        return (1 if x > 0 else -1), 0
    return 0, (1 if y > 0 else -1)


def pitch_bounds(array, board, outline, index):
    axis = "xy"[index]
    fixed = getattr(array, f"pitch_{axis}_mm")
    if fixed is not None:
        return fixed, fixed
    lo = getattr(array, f"min_pitch_{axis}_mm")
    hi = getattr(array, f"max_pitch_{axis}_mm")
    if lo is None:
        members = set(array.members)
        boxes = [c.courtyard_bbox.bounds for c in board.components
                 if c.id in members or c.designator in members]
        lo = max(b[index+2]-b[index] for b in boxes) + .2
    if hi is None:
        hi = outline.bounds[index+2]-outline.bounds[index] if outline is not None else float("inf")
    return lo, hi
