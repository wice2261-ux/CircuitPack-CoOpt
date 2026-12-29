"""Compile lateral plug access from the footprint's local contact row."""

from math import cos, radians, sin

from shapely.geometry import box

from cpco.pack.clustering import mating_axis

from .._geometry import courtyard_world
from ..protocol import ComponentPoseV2

EDGES = ("LEFT", "BOTTOM", "RIGHT", "TOP")
NORMALS = ((-1, 0), (0, -1), (1, 0), (0, 1))


def opening_edge(component, angle, layer):
    axis = mating_axis(component)
    if axis is None:
        return None
    x, y = axis
    if layer == "BOTTOM":
        x = -x
    a = radians(angle)
    dx, dy = x*cos(a) - y*sin(a), x*sin(a) + y*cos(a)
    return next((j for j, (u, v) in enumerate(NORMALS) if u*dx + v*dy > 1 - 1e-8), None)


def resolve_edge_locks(board, locks, outline=None):
    """Translate absolute flush placement to the legacy source-relative lock contract.

    The independent auditor treats overhang as preserving a source exception at
    an immutable pose. Only retain that exception for a real overhanging face.
    """
    if outline is None:
        outline = board.board_outline_bbox
    if outline is None:
        return locks
    parts = {ref: c for c in board.components for ref in (c.designator, c.id)}
    result = []
    for lock in locks:
        c = parts.get(lock.comp_ref)
        if c and lock.lock_type == "board_edge" and lock.facing == "OUTWARD":
            bounds = courtyard_world(c, ComponentPoseV2.from_component(c)).bounds
            gaps = [(a-b) * (1 if j < 2 else -1) for j, (a, b) in enumerate(zip(bounds, outline.bounds))]
            j = EDGES.index(lock.edge) if lock.edge in EDGES else min(range(4), key=lambda j: abs(gaps[j]))
            axis = mating_axis(c)
            # A symmetric footprint has no inferred side-entry corridor. Keep
            # its source pose unless the contract explicitly requests access.
            if axis or lock.mating_clearance_mm:
                depth = lock.mating_clearance_mm or (
                    c.courtyard_bbox.max_x_mm - c.courtyard_bbox.min_x_mm if axis[0] else
                    c.courtyard_bbox.max_y_mm - c.courtyard_bbox.min_y_mm)
                preserve = (lock.allow_courtyard_overhang and gaps[j] < 0 and
                            (axis is None or opening_edge(c, c.angle_deg, c.layer) == j))
                lock = lock.model_copy(update={
                    "edge": EDGES[j], "mating_clearance_mm": depth,
                    "allow_courtyard_overhang": preserve,
                    "edge_tolerance_mm": (lock.edge_tolerance_mm if preserve else
                                          max(lock.edge_tolerance_mm, abs(gaps[j]) + .02)),
                })
        result.append(lock)
    return result


def plug_access_clear(component, pose, lock, courtyards, poses, outline, *, max_inset=.02):
    """Check the full swept mouth up to the edge and through the requested depth."""
    j = EDGES.index(lock.edge)
    if mating_axis(component) and opening_edge(component, pose.angle_deg, pose.layer) != j:
        return False
    face = list(courtyards[component.id].bounds)
    sign = 1 if j < 2 else -1
    gap = sign * (face[j] - outline.bounds[j])
    if gap > max_inset + 1e-8 or (gap < -1e-8 and not lock.allow_courtyard_overhang):
        return False
    face[(j+2) % 4] = face[j]
    face[j] -= sign * max(gap, lock.mating_clearance_mm)
    zone = box(*face)
    return not any(i != component.id and poses[i].layer == pose.layer and zone.intersection(poly).area > 1e-9
                   for i, poly in courtyards.items())
