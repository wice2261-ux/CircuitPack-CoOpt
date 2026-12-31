"""Geometric transforms shared by the adapter and independent auditor."""

import hashlib
import json
import math

from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.strtree import STRtree
from shapely.ops import unary_union

from .protocol import ComponentPoseV2, ComponentV2, PadV2
from .protocol.board import XY


def circular_points(center: XY, radius: float, start: float, sweep: float, tolerance: float) -> list[XY]:
    """Sample a signed arc with the given maximum chord error, including axis extrema."""
    if radius <= 0:
        return [center]
    step = min(math.pi / 2, 4 * math.asin(math.sqrt(min(tolerance / (2 * radius), 0.5))))
    count = max(1, math.ceil(abs(sweep) / step))
    offsets = {abs(sweep) * i / count for i in range(count + 1)}
    direction = 1 if sweep >= 0 else -1
    for quadrant in range(4):
        offset = (direction * (quadrant * math.pi / 2 - start)) % math.tau
        if 1e-12 < offset < abs(sweep) - 1e-12:
            offsets.add(offset)
    cx, cy = center
    return [(cx + radius * math.cos(start + direction * value),
             cy + radius * math.sin(start + direction * value)) for value in sorted(offsets)]


def arc_points(start: XY, end: XY, angle_deg: float, tolerance: float) -> list[XY]:
    """Resolve an EasyEDA signed endpoint-and-sweep arc."""
    if start == end or not angle_deg:
        return [start, end]
    if abs(angle_deg) >= 360:
        raise ValueError(f"An endpoint arc requires a sweep smaller than 360 degrees, got {angle_deg}")
    x0, y0 = start
    x1, y1 = end
    sweep = math.radians(angle_deg)
    offset = 0.5 / math.tan(sweep / 2)
    center = ((x0 + x1) / 2 - (y1 - y0) * offset, (y0 + y1) / 2 + (x1 - x0) * offset)
    heading = math.atan2(y0 - center[1], x0 - center[0])
    points = circular_points(center, math.dist(center, start), heading, sweep, tolerance)
    return [start, *points[1:-1], end]


def footprint_to_world(geometry, pose: ComponentPoseV2):
    if pose.layer == "BOTTOM":
        geometry = affinity.scale(geometry, xfact=-1, origin=(0, 0))
    geometry = affinity.rotate(geometry, pose.angle_deg, origin=(0, 0))
    return affinity.translate(geometry, pose.x_mm, pose.y_mm)


def courtyard_world(comp: ComponentV2, pose: ComponentPoseV2):
    geometry = (
        unary_union([Polygon(outer, holes) for outer, holes in comp.courtyard_parts_mm])
        if comp.courtyard_parts_mm else Polygon(comp.courtyard_polygon_mm)
    )
    return footprint_to_world(geometry, pose)


def silkscreen_world(comp: ComponentV2, pose: ComponentPoseV2):
    if comp.silkscreen_bbox is None:
        return None
    return footprint_to_world(box(*comp.silkscreen_bbox.bounds), pose)


def packing_footprint_world(comp: ComponentV2, pose: ComponentPoseV2, *, include_silkscreen: bool = True):
    body = courtyard_world(comp, pose)
    silk = silkscreen_world(comp, pose) if include_silkscreen else None
    return unary_union([body, silk]) if silk is not None else body


def silkscreen_overlaps(components, poses, moved=None):
    """Check exact boxes after reconstructing sub-micron rigid offsets."""
    ids = [i for i, c in components.items() if c.silkscreen_bbox is not None]
    if len(ids) < 2:
        return set()
    boxes = [silkscreen_world(components[i], poses[i]) for i in ids]
    tree = STRtree(boxes)
    return {(ids[i], ids[j]) for i, shape in enumerate(boxes) for j in tree.query(shape)
            if i < j and poses[ids[i]].layer == poses[ids[j]].layer
            and (moved is None or ids[i] in moved or ids[j] in moved)
            and shape.intersection(boxes[j]).area > 1e-9}


def pad_center_world(pad: PadV2, pose: ComponentPoseV2) -> Point:
    return footprint_to_world(Point(pad.rel_x_mm + pad.copper_offset_x_mm,
                                    pad.rel_y_mm + pad.copper_offset_y_mm), pose)


def pose_digest(poses, refs=None) -> str:
    values = poses.values() if isinstance(poses, dict) else poses
    selected = None if refs is None else set(refs)
    rows = sorted((p.comp_id, round(p.x_mm, 6), round(p.y_mm, 6), round(p.angle_deg % 360, 6), p.layer)
                  for p in values if selected is None or p.comp_id in selected or p.designator in selected)
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()
