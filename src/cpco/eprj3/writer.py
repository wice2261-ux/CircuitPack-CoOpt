"""Apply an engine result to the PCB section of an EasyEDA stream."""

from collections import Counter
from math import isclose, isfinite
from pathlib import Path

from cpco.ir import mil_to_mm, mm_to_mil
from cpco.spi import PlacementPlan, RoutingResult

from .geometry import rotate
from .reader import _child_attrs, _is_copper_layer, _layers
from .stream import RecordStream, StreamRecord

_SIDE_LAYERS = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9}


def _pcb(source: str | Path | RecordStream) -> tuple[RecordStream, int, list[StreamRecord]]:
    stream = source if isinstance(source, RecordStream) else RecordStream.load(source)
    heads = list(stream.sections("PCB"))
    if len(heads) != 1:
        raise ValueError(f"Expected one PCB document, found {len(heads)}")
    index = heads[0].doc_index
    return stream, index, stream.active_records(index)


def _check_ids(ids: list[str]) -> None:
    duplicates = [ref for ref, count in Counter(ids).items() if count > 1]
    if "" in ids or duplicates:
        raise ValueError(f"Result IDs must be nonempty and unique. Duplicate IDs: {duplicates}")


def _check_geometry(values: list[float]) -> None:
    if any(not isfinite(value) for value in values):
        raise ValueError("PCB coordinates, angles, and dimensions must be finite")


def _mil(value: float) -> float:
    return round(mm_to_mil(value), 9)


def apply_placement_to_epcb2(
    source: str | Path | RecordStream, placement: PlacementPlan,
    output_path: str | Path | None = None,
) -> RecordStream:
    """Apply component poses and move absolute child text with their parent.

    A path is updated in place unless output_path is given. A RecordStream is
    updated in memory and can optionally be saved to output_path.
    """
    stream, _, records = _pcb(source)
    components = {r.id: r for r in records if r.kind == "COMPONENT"}
    children = _child_attrs(records)
    ids = [pose.comp_id for pose in placement.poses]
    _check_ids(ids)
    unknown = set(ids) - components.keys()
    if unknown:
        raise ValueError(f"Unknown PCB component IDs: {', '.join(sorted(unknown))}")
    for pose in placement.poses:
        _check_geometry([pose.x_mm, pose.y_mm, pose.angle_deg])

    for pose in placement.poses:
        component = components[pose.comp_id]
        old = component.payload
        old_x, old_y = old.get("x") or 0, old.get("y") or 0
        angle_delta = pose.angle_deg - (old.get("angle") or 0)
        layer_id = 1 if pose.layer == "TOP" else 2
        flipped = layer_id != old.get("layerId", 1)
        new_x = old_x if isclose(pose.x_mm, mil_to_mm(old_x), rel_tol=0, abs_tol=1e-12) else _mil(pose.x_mm)
        new_y = old_y if isclose(pose.y_mm, mil_to_mm(old_y), rel_tol=0, abs_tol=1e-12) else _mil(pose.y_mm)
        moved = (old_x, old_y) != (new_x, new_y)
        if not (moved or angle_delta or flipped):
            continue
        component.update_payload(x=new_x, y=new_y, angle=pose.angle_deg, layerId=layer_id)
        for record in children.get(pose.comp_id, []):
            label = record.payload
            fields = {}
            if label.get("x") is not None and label.get("y") is not None:
                if moved or angle_delta:
                    dx, dy = rotate(label["x"] - old_x, label["y"] - old_y, angle_delta)
                    fields.update(x=round(new_x + dx, 9), y=round(new_y + dy, 9))
                if angle_delta and label.get("angle") is not None:
                    fields["angle"] = label["angle"] + angle_delta
            if flipped and label.get("layerId") in _SIDE_LAYERS:
                fields["layerId"] = _SIDE_LAYERS[label["layerId"]]
                if "mirror" in label:
                    fields["mirror"] = not label["mirror"]
            record.update_payload(**fields)
    _save(stream, source, output_path)
    return stream


def apply_routing_to_epcb2(
    source: str | Path | RecordStream, routing: RoutingResult,
    output_path: str | Path | None = None, *, replace_unlocked: bool = False,
) -> RecordStream:
    """Insert or update routes, optionally pruning unlisted unlocked copper."""
    stream, index, records = _pcb(source)
    layers, outlines, active_copper = _layers(records)
    copper = {layer.layer_id: layer.is_copper for layer in layers}
    by_id = {r.id: r for r in records if r.id}
    _check_ids([r.id for r in [*routing.tracks, *routing.vias]])
    routes = []
    for track in routing.tracks:
        _check_geometry([track.start_x_mm, track.start_y_mm, track.end_x_mm, track.end_y_mm, track.width_mm])
        layer = track.layer_id
        if (layer in outlines or not _is_copper_layer(layer, copper)
                or ((layers or active_copper) and layer not in active_copper)):
            raise ValueError(f"Track {track.id!r} must use an active copper layer")
        kind = "LINE"
        if track.arc_angle_deg:
            kind = "CARC" if track.id in by_id and by_id[track.id].kind == "CARC" else "ARC"
        routes.append((kind, track.id, {
            **({"arcType": "DOT"} if kind == "ARC" else {}),
            **({"angle": track.arc_angle_deg} if track.arc_angle_deg else {}),
            "netName": track.net, "layerId": track.layer_id, "locked": track.locked,
            "startX": _mil(track.start_x_mm), "startY": _mil(track.start_y_mm),
            "endX": _mil(track.end_x_mm), "endY": _mil(track.end_y_mm), "width": _mil(track.width_mm),
        }))
    for via in routing.vias:
        _check_geometry([via.x_mm, via.y_mm, via.drill_mm, via.diameter_mm])
        routes.append(("VIA", via.id, {
            "netName": via.net, "centerX": _mil(via.x_mm), "centerY": _mil(via.y_mm),
            "holeDiameter": _mil(via.drill_mm), "viaDiameter": _mil(via.diameter_mm),
            "viaType": via.via_type, "locked": via.locked,
        }))
    for kind, ref, _ in routes:
        current = by_id.get(ref)
        if current is None:
            continue
        layer = int(current.payload.get("layerId") or 1)
        if current.kind != kind or (kind != "VIA" and (
            layer in outlines or not _is_copper_layer(layer, copper)
        )):
            raise ValueError(f"Route ID {ref!r} is already used by a nonmatching PCB primitive")

    ticket = max((r.header.get("ticket", 0) for r in stream.records if r.doc_index == index), default=0)
    if replace_unlocked:
        updated_ids = {ref for _, ref, _ in routes}
        removed = set()
        for record in records:
            if record.id in updated_ids or record.payload.get("locked"):
                continue
            if record.kind == "VIA":
                removed.add((record.kind, record.id))
            elif record.kind in {"LINE", "ARC", "CARC"}:
                layer = int(record.payload.get("layerId") or 1)
                if layer not in outlines and _is_copper_layer(layer, copper):
                    removed.add((record.kind, record.id))
        removed_ids = {ref for _, ref in removed}
        removed.update(
            (record.kind, record.id) for record in records
            if record.kind == "TEARDROP"
            and removed_ids.intersection(record.payload.get("refs") or [])
        )
        # Remove every revision of a deleted primitive so an older one cannot resurface.
        stream.records[:] = [
            record for record in stream.records
            if record.doc_index != index or (record.kind, record.id) not in removed
        ]
    new = []
    for kind, ref, fields in routes:
        if ref in by_id:
            if not (replace_unlocked and by_id[ref].payload.get("locked")):
                by_id[ref].update_payload(**fields)
            continue
        ticket += 1
        defaults = {"partitionId": "", "groupId": 0}
        if kind != "VIA":
            defaults["zIndex"] = -1
        else:
            defaults.update(ruleName="", topSolderExpansion=None, bottomSolderExpansion=None, unusedInnerLayers=[])
        new.append(({"type": kind, "ticket": ticket, "id": ref}, defaults | fields))
    stream.insert_records(index, new)
    _save(stream, source, output_path)
    return stream


def _save(stream: RecordStream, source: str | Path | RecordStream, output: str | Path | None) -> None:
    if output is not None:
        stream.save(output)
    elif not isinstance(source, RecordStream):
        stream.save(source)
