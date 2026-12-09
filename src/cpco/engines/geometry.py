"""Millimeter geometry shared by the baseline engines and evaluator."""

from collections.abc import Iterator

from cpco.eprj3.geometry import rotate
from cpco.ir import (
    BBox2D, BoardIR, ComponentInstance, ConstraintContract, DecouplingConstraint, KeepoutZone, PadInstance,
)
from cpco.spi.models import ComponentPose

XY = tuple[float, float]


def component_local_bbox(comp: ComponentInstance) -> BBox2D:
    if comp.courtyard_bbox is not None:
        return comp.courtyard_bbox
    if comp.pads:
        return BBox2D(
            min_x_mm=min(p.rel_x_mm - p.width_mm / 2 for p in comp.pads) - 0.3,
            min_y_mm=min(p.rel_y_mm - p.height_mm / 2 for p in comp.pads) - 0.3,
            max_x_mm=max(p.rel_x_mm + p.width_mm / 2 for p in comp.pads) + 0.3,
            max_y_mm=max(p.rel_y_mm + p.height_mm / 2 for p in comp.pads) + 0.3,
        )
    return BBox2D(min_x_mm=-0.9, min_y_mm=-0.6, max_x_mm=0.9, max_y_mm=0.6)


def component_world_bbox(comp: ComponentInstance, pose: ComponentPose) -> BBox2D:
    bounds = component_local_bbox(comp)
    xs, ys = zip(*(
        rotate(x, y, pose.angle_deg)
        for x in (bounds.min_x_mm, bounds.max_x_mm)
        for y in (bounds.min_y_mm, bounds.max_y_mm)
    ))
    return BBox2D(
        min_x_mm=pose.x_mm + min(xs), min_y_mm=pose.y_mm + min(ys),
        max_x_mm=pose.x_mm + max(xs), max_y_mm=pose.y_mm + max(ys),
    )


def pad_world_xy(pad: PadInstance, pose: ComponentPose) -> XY:
    x, y = rotate(pad.rel_x_mm, pad.rel_y_mm, pose.angle_deg)
    return x + pose.x_mm, y + pose.y_mm


def bbox_intersects(a: BBox2D, b: BBox2D, margin_mm: float = 0.0) -> bool:
    return (
        a.min_x_mm < b.max_x_mm + margin_mm and a.max_x_mm > b.min_x_mm - margin_mm
        and a.min_y_mm < b.max_y_mm + margin_mm and a.max_y_mm > b.min_y_mm - margin_mm
    )


def bbox_contains(outer: BBox2D, inner: BBox2D, eps: float = 1e-6) -> bool:
    return (
        outer.min_x_mm - eps <= inner.min_x_mm and inner.max_x_mm <= outer.max_x_mm + eps
        and outer.min_y_mm - eps <= inner.min_y_mm and inner.max_y_mm <= outer.max_y_mm + eps
    )


def clamp_pose_to_board(
    comp: ComponentInstance, pose: ComponentPose, board_bbox: BBox2D, margin_mm: float = 0.5,
) -> XY:
    box = component_world_bbox(comp, pose)
    min_dx = board_bbox.min_x_mm + margin_mm - box.min_x_mm
    max_dx = board_bbox.max_x_mm - margin_mm - box.max_x_mm
    min_dy = board_bbox.min_y_mm + margin_mm - box.min_y_mm
    max_dy = board_bbox.max_y_mm - margin_mm - box.max_y_mm
    return pose.x_mm + _clamp_delta(0, min_dx, max_dx), pose.y_mm + _clamp_delta(0, min_dy, max_dy)


def _clamp_delta(value: float, lower: float, upper: float) -> float:
    if lower > upper:
        return (lower + upper) / 2
    return max(lower, min(value, upper))


def bbox_escape_vectors(comp_bbox: BBox2D, forbid_bbox: BBox2D, margin_mm: float) -> tuple[XY, ...]:
    return (
        (forbid_bbox.min_x_mm - comp_bbox.max_x_mm - margin_mm, 0.0),
        (forbid_bbox.max_x_mm - comp_bbox.min_x_mm + margin_mm, 0.0),
        (0.0, forbid_bbox.min_y_mm - comp_bbox.max_y_mm - margin_mm),
        (0.0, forbid_bbox.max_y_mm - comp_bbox.min_y_mm + margin_mm),
    )


def escape_forbidden_bbox(comp_bbox: BBox2D, forbid_bbox: BBox2D, margin_mm: float = 0.4) -> XY:
    if not bbox_intersects(comp_bbox, forbid_bbox, margin_mm):
        return 0.0, 0.0
    return min(bbox_escape_vectors(comp_bbox, forbid_bbox, margin_mm), key=lambda v: abs(v[0]) + abs(v[1]))


def component_forbidden_bboxes(
    board: BoardIR, contract: ConstraintContract, comp: ComponentInstance, pose: ComponentPose,
) -> Iterator[BBox2D]:
    layer = 1 if pose.layer == "TOP" else 2
    for zone in board.keepouts:
        if zone.bbox is not None and zone.layer_id in (layer, 12) and (
            not zone.prohibit_types or any(kind.upper() == "COMPONENT" for kind in zone.prohibit_types)
        ):
            yield zone.bbox
    for lock in contract.spatial_locks:
        if lock.lock_type == "forbid_zone" and lock.zone_bbox is not None and (
            not lock.comp_ref or lock.comp_ref in (comp.designator, comp.id)
        ):
            yield lock.zone_bbox


def segment_intersects_bbox(start: XY, end: XY, box: BBox2D, margin_mm: float = 0.0) -> bool:
    """Clip the segment against a possibly expanded rectangular keepout."""
    low, high = 0.0, 1.0
    for origin, dest, lower, upper in zip(
        start, end, (box.min_x_mm, box.min_y_mm), (box.max_x_mm, box.max_y_mm),
    ):
        lower -= margin_mm
        upper += margin_mm
        delta = dest - origin
        if delta == 0:
            if not lower <= origin <= upper:
                return False
            continue
        entry, exit = sorted(((lower - origin) / delta, (upper - origin) / delta))
        low, high = max(low, entry), min(high, exit)
        if low > high:
            return False
    return True


def track_keepouts(keepouts: list[KeepoutZone], layer_id: int) -> list[BBox2D]:
    return [
        zone.bbox for zone in keepouts if zone.bbox is not None and zone.layer_id in (layer_id, 12)
        and (not zone.prohibit_types or "TRACK" in {kind.upper() for kind in zone.prohibit_types})
    ]


def decoupling_distance_mm(
    constraint: DecouplingConstraint, components: list[ComponentInstance], poses: dict[str, ComponentPose],
) -> float | None:
    """Return the closest Manhattan distance between the named power pads."""
    offset = decoupling_pad_offset_mm(constraint, components, poses)
    return abs(offset[0]) + abs(offset[1]) if offset is not None else None


def decoupling_pad_offset_mm(
    constraint: DecouplingConstraint, components: list[ComponentInstance], poses: dict[str, ComponentPose],
) -> XY | None:
    """Return the displacement from the closest matching capacitor pad to the target pad."""
    cap = next((part for part in components if constraint.cap_ref in (part.designator, part.id)), None)
    target = next((part for part in components if constraint.target_ic in (part.designator, part.id)), None)
    if cap is None or target is None or cap.id not in poses or target.id not in poses:
        return None
    net, pin = constraint.power_net, constraint.target_pin
    cap_pose, target_pose = poses[cap.id], poses[target.id]
    targets = [pad for pad in target.pads if (not pin or pad.pad_number == pin) and (not net or pad.net == net)]
    target_nets = {pad.net for pad in targets if pad.net}
    if not net and not pin:
        if target_nets.intersection(pad.net for pad in cap.pads):
            targets = [pad for pad in targets if pad.net]
        else:
            return target_pose.x_mm - cap_pose.x_mm, target_pose.y_mm - cap_pose.y_mm
    offsets = []
    for target_pad in targets:
        x, y = pad_world_xy(target_pad, target_pose)
        for cap_pad in cap.pads:
            if cap_pad.net and cap_pad.net == target_pad.net:
                cap_x, cap_y = pad_world_xy(cap_pad, cap_pose)
                offsets.append((x - cap_x, y - cap_y))
    return min(offsets, key=lambda shift: abs(shift[0]) + abs(shift[1]), default=None)
