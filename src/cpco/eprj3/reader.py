"""Extract the PCB and schematic data used by the M0 interchange model."""

import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from typing import Any

from cpco.ir import (
    BoardIR, ComponentInstance, DiffPairDef, KeepoutZone, LayerDef, NetInfo,
    PadInstance, SchematicSummary, TrackSegment, ViaInstance, mil_to_mm,
)

from .geometry import bbox_from_points, path_points
from .stream import RecordStream, StreamRecord

_COPPER_TYPES = {"TOP", "BOTTOM", "SIGNAL", "PLANE", "COPPER", "POWER"}
_OUTLINE_TYPES = {"OUTLINE", "BOARD_OUTLINE"}
_STANDARD_COPPER_IDS = {1, 2, *range(15, 47)}
_SheetPositions = dict[str, tuple[str, float, float]]


def _object(value: Any) -> dict:
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def _text(*values: Any) -> str:
    for value in values:
        if isinstance(value, str) and value:
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
    return ""


def _attrs(data: Any) -> dict[str, Any]:
    attrs = {}
    for key, value in _object(data).items():
        decoded = _object(value)
        if decoded:
            for name, item in decoded.items():
                attrs.setdefault(name, item)
            attrs[key] = decoded.get(key, decoded.get("value", decoded))
        else:
            attrs[key] = value
    return attrs


def _owner(payload: dict) -> str:
    return _text(payload.get("parentId"), payload.get("componentId"), payload.get("ownerId"), payload.get("compId"))


def _child_attrs(records: list[StreamRecord]) -> dict[str, list[StreamRecord]]:
    by_parent = defaultdict(list)
    for record in records:
        if record.kind == "ATTR":
            owner = _owner(record.payload)
            if owner:
                by_parent[owner].append(record)
    return by_parent


def _component_attrs(component: StreamRecord, children: list[StreamRecord]) -> dict:
    attrs = _attrs(component.payload.get("attrs"))
    for record in children:
        payload = record.payload
        key = _text(payload.get("key"), payload.get("name"))
        value = payload.get("value")
        if value is None:
            value = payload.get("val")
        if key and value is not None:
            attrs.update(_attrs({key: value}))
    return attrs


def _mm(payload: dict, field: str) -> float:
    value = payload.get(field)
    return mil_to_mm(float(value)) if value is not None else 0.0


def _line_points(payload: dict) -> list[tuple[float, float]]:
    return [(float(payload[x]), float(payload[y])) for x, y in (
        ("startX", "startY"), ("endX", "endY"),
    ) if payload.get(x) is not None and payload.get(y) is not None]


def _layer_id(record: StreamRecord) -> int | None:
    parts = record.keyed_id
    value = record.payload.get("layerId", parts[1] if len(parts) >= 2 else None)
    return int(value) if value is not None else None


def _is_copper_layer(layer_id: int, defined: dict[int, bool]) -> bool:
    return defined.get(layer_id, layer_id in _STANDARD_COPPER_IDS)


def _layers(records: list[StreamRecord]) -> tuple[list[LayerDef], set[int], set[int]]:
    physical = {layer_id for record in records if record.kind == "LAYER_PHYS"
                if (layer_id := _layer_id(record)) is not None}
    layers = []
    outlines = set()
    active_copper = set()
    for record in records:
        if record.kind != "LAYER" or (layer_id := _layer_id(record)) is None:
            continue
        payload = record.payload
        kind = _text(payload.get("layerType")) or "SIGNAL"
        name = _text(payload.get("layerName"), payload.get("name"))
        if kind.upper() in _OUTLINE_TYPES or "board outline" in name.lower():
            outlines.add(layer_id)
        is_copper = kind.upper() in _COPPER_TYPES
        active = payload.get("use")
        if active is None:
            active = not physical or layer_id in physical or layer_id in {1, 2}
        if is_copper and active:
            active_copper.add(layer_id)
        layers.append(LayerDef(layer_id=layer_id, name=name, layer_type=kind,
                               is_copper=is_copper, is_active=bool(active)))
    if not outlines and all(layer.layer_id != 11 for layer in layers):
        outlines.add(11)
    if layers or physical:
        declared = {layer.layer_id for layer in layers}
        active_copper.update(((physical & _STANDARD_COPPER_IDS) | {1, 2}) - declared)
    return layers, outlines, active_copper


def _library(stream: RecordStream, kind: str) -> dict[str, tuple[dict, list[StreamRecord]]]:
    library = {}
    for head in stream.sections(kind):
        uuid = head.payload.get("uuid")
        if uuid:
            records = stream.active_records(head.doc_index)
            meta = next((r.payload for r in records if r.kind == "META"), {})
            library[uuid] = (meta, records)
    return library


def _reference(value: Any) -> str:
    if isinstance(value, dict):
        return _text(value.get("uuid"), value.get("id"), value.get("name"))
    return _text(value)


def _pad_connections(records: list[StreamRecord]) -> dict[str, list[tuple[str, str, str]]]:
    connections = defaultdict(list)
    for record in records:
        if record.kind == "PAD_NET" and len(parts := record.keyed_id) >= 4:
            _, component_id, number, pad_id = parts[:4]
            connections[str(component_id)].append(
                (str(number), str(pad_id), _text(record.payload.get("padNet")))
            )
    return connections


def _component_pads(
    footprint: list[StreamRecord], connections: list[tuple[str, str, str]], layer_id: int,
) -> list[PadInstance]:
    pad_records = {r.id: r.payload for r in footprint if r.kind == "PAD"}
    pads = []
    for number, pad_id, net in connections:
        data = pad_records.get(pad_id)
        if data is None:
            # Some exports reference a different pad element ID. Match by pin only if unique.
            matches = [p for p in pad_records.values() if _text(p.get("num")) == number]
            data = matches[0] if len(matches) == 1 else {}
        pads.append(_pad(number, pad_id, net, data, layer_id))
    connected_ids = {pad.pad_id for pad in pads}
    connected_numbers = {pad.pad_number for pad in pads if pad.pad_id not in pad_records}
    for pad_id, data in pad_records.items():
        number = _text(data.get("num"), data.get("padNumber"))
        if pad_id not in connected_ids and number not in connected_numbers:
            pads.append(_pad(number, pad_id, "", data, layer_id))
    return pads


def _pad(number: str, pad_id: str, net: str, data: dict, component_layer: int) -> PadInstance:
    shape = _object(data.get("defaultPad")) or data
    footprint_layer = data.get("layerId")
    if footprint_layer in (1, 2) and component_layer == 2:
        footprint_layer = 3 - footprint_layer
    return PadInstance(
        pad_number=number, pad_id=pad_id, net=net,
        rel_x_mm=_mm(data, "centerX" if "centerX" in data else "x"),
        rel_y_mm=_mm(data, "centerY" if "centerY" in data else "y"),
        width_mm=_mm(shape, "width"), height_mm=_mm(shape, "height"),
        layer_id=footprint_layer if footprint_layer is not None else component_layer,
        shape=_text(shape.get("padType"), shape.get("shape")) or "RECT",
    )


def _components(stream: RecordStream, records: list[StreamRecord]) -> list[ComponentInstance]:
    children = _child_attrs(records)
    footprints = _library(stream, "FOOTPRINT")
    devices = _library(stream, "DEVICE")
    connections = _pad_connections(records)
    components = []
    for record in records:
        if record.kind != "COMPONENT":
            continue
        payload = record.payload
        attrs = _component_attrs(record, children[record.id])
        device_ref = _object(attrs.get("DeviceName"))
        device_id = _reference(attrs.get("Device")) or _reference(device_ref)
        device, _ = devices.get(device_id, ({}, []))
        device_attrs = _attrs(device.get("attributes"))
        footprint_id = _reference(attrs.get("Footprint") or payload.get("footprintId")
                                  or device_attrs.get("Footprint"))
        footprint, shapes = footprints.get(footprint_id, ({}, []))
        body = []
        for shape in shapes:
            if shape.payload.get("layerId") == 48 or shape.payload.get("polyType") == "COURTYARD":
                if shape.kind == "LINE":
                    body.extend(_line_points(shape.payload))
                body.extend(path_points(shape.payload.get("path") or []))
        layer = int(payload.get("layerId", 1))
        components.append(ComponentInstance(
            id=record.id, designator=_text(attrs.get("Designator"), payload.get("designator")) or record.id,
            package=_text(footprint.get("title"), attrs.get("Package"), payload.get("package"), footprint_id),
            value=_text(attrs.get("Value"), payload.get("value"), device_attrs.get("Value"),
                        attrs.get("Name"), device_attrs.get("Manufacturer Part")),
            device_title=_text(device.get("title"), device_ref.get("name"), attrs.get("DeviceName")),
            layer_id=layer, layer="BOTTOM" if layer == 2 else "TOP", x_mm=_mm(payload, "x"),
            y_mm=_mm(payload, "y"), angle_deg=payload.get("angle") or 0.0,
            locked=bool(payload.get("locked")), group_id=_text(payload.get("groupId") or ""),
            courtyard_bbox=bbox_from_points(body),
            pads=_component_pads(shapes, connections[record.id], layer),
        ))
    return components


def _explicit_pairs(records: list[StreamRecord]) -> dict[str, DiffPairDef]:
    pairs = {}
    for record in records:
        if record.kind != "DIFFERENTIAL_PAIR":
            continue
        parts = record.keyed_id
        data = record.payload
        name = _text(parts[1] if len(parts) > 1 else None, data.get("name"), record.id)
        pos, neg = _text(data.get("positiveNet")), _text(data.get("negativeNet"))
        if name and pos and neg and pos != neg:
            pairs[name] = DiffPairDef(
                name=name, positive_net=pos, negative_net=neg,
                group_name=_text(parts[2] if len(parts) > 2 else None, data.get("groupName"),
                                 data.get("parentName")) or None,
            )
    return pairs


_PAIR_SUFFIXES = {"_DP": "_DM", "_DM": "_DP", "_P": "_N", "_N": "_P"}


def _infer_pairs(nets: dict[str, NetInfo], pairs: dict[str, DiffPairDef]) -> None:
    by_pair = defaultdict(list)
    for net in nets.values():
        if net.diff_pair_name:
            by_pair[net.diff_pair_name].append(net)
    nets_by_upper_name = {net.name.upper(): net for net in nets.values()}
    for name, members in by_pair.items():
        if name in pairs:
            continue
        if len(members) == 1:
            upper_name = members[0].name.upper()
            for suffix, other_suffix in _PAIR_SUFFIXES.items():
                if upper_name.endswith(suffix):
                    other = nets_by_upper_name.get(upper_name[:-len(suffix)] + other_suffix)
                    if other and not other.diff_pair_name:
                        members.append(other)
                    break
        if len(members) != 2:
            continue
        first, second = members
        polarities = [
            net for net in members if net.diff_pair_name == name and net.is_positive_net is not None
        ]
        if {net.is_positive_net for net in polarities} == {True, False}:
            positive, negative = (first, second) if first.is_positive_net else (second, first)
        elif len(polarities) == 1:
            annotated = polarities[0]
            other = second if annotated is first else first
            positive, negative = (annotated, other) if annotated.is_positive_net else (other, annotated)
        else:
            positive = next((n for n in members if n.name.upper().endswith(("_DP", "_P"))), None)
            negative = next((n for n in members if n.name.upper().endswith(("_DM", "_N"))), None)
            if positive is None or negative is None:
                continue
        pairs[name] = DiffPairDef(name=name, positive_net=positive.name, negative_net=negative.name)
    for pair in pairs.values():
        for name, polarity in ((pair.positive_net, True), (pair.negative_net, False)):
            net = nets.setdefault(name, NetInfo(name=name))
            net.diff_pair_name = pair.name
            net.is_positive_net = polarity


def _extract(
    stream: RecordStream, pcb: Path, project_name: str, project_path: Path,
    schematic: SchematicSummary, pairs: dict[str, DiffPairDef], positions: _SheetPositions,
) -> BoardIR:
    heads = list(stream.sections("PCB"))
    if len(heads) != 1:
        raise ValueError(f"{pcb}: expected one PCB document, found {len(heads)}")
    records = stream.active_records(heads[0].doc_index)
    layers, outline_layers, active_copper = _layers(records)
    copper = {layer.layer_id: layer.is_copper for layer in layers}
    board = BoardIR(
        project_name=project_name, project_path=str(project_path),
        layers=layers, copper_layer_count=len(active_copper) or 2, components=_components(stream, records),
        schematic=schematic,
    )
    nets: dict[str, NetInfo] = {}
    outline = []
    for record in records:
        data = record.payload
        layer = int(data.get("layerId") or 1)
        kind = record.kind
        if kind == "NET":
            parts = record.keyed_id
            name = _text(parts[1] if len(parts) > 1 else None, data.get("netName"))
            if name:
                nets[name] = NetInfo(
                    name=name, diff_pair_name=data.get("differentialName") or None,
                    is_positive_net=data.get("isPositiveNet"),
                    equal_length_group=data.get("equalLengthGroupName") or None,
                    net_type=_text(data.get("netType")) or None,
                )
        elif kind == "LINE" and layer in outline_layers:
            outline.extend(_line_points(data))
        elif kind in {"POLY", "BOARD", "POLYLINE"} and (
            kind == "BOARD" or layer in outline_layers or data.get("polyType") == "BOARD_OUTLINE"
        ):
            outline.extend(path_points(data.get("path") or []))
        elif kind in {"LINE", "ARC", "CARC"} and _is_copper_layer(layer, copper):
            board.tracks.append(TrackSegment(
                id=record.id, net=_text(data.get("netName")), layer_id=layer,
                start_x_mm=_mm(data, "startX"), start_y_mm=_mm(data, "startY"),
                end_x_mm=_mm(data, "endX"), end_y_mm=_mm(data, "endY"), width_mm=_mm(data, "width"),
                arc_angle_deg=data.get("angle") if kind != "LINE" else None,
                locked=bool(data.get("locked")),
            ))
        elif kind == "VIA":
            board.vias.append(ViaInstance(
                id=record.id, net=_text(data.get("netName")), x_mm=_mm(data, "centerX"),
                y_mm=_mm(data, "centerY"), drill_mm=_mm(data, "holeDiameter"),
                diameter_mm=_mm(data, "viaDiameter"), via_type=_text(data.get("viaType")) or "NORMAL",
                locked=bool(data.get("locked")),
            ))
        elif kind == "REGION" and (data.get("prohibitType") or data.get("regionType") == "PROHIBIT"):
            prohibit = data.get("prohibitType") or []
            path = data.get("path") or []
            board.keepouts.append(KeepoutZone(
                id=record.id, name=_text(data.get("name")), layer_id=data.get("layerId", 12),
                prohibit_types=[prohibit] if isinstance(prohibit, str) else prohibit,
                bbox=bbox_from_points(path_points(path)), raw_path=path,
            ))
    for component in board.components:
        if component.designator in positions:
            component.sch_sheet, component.sch_x, component.sch_y = positions[component.designator]
        for pad in component.pads:
            if pad.net:
                refs = nets.setdefault(pad.net, NetInfo(name=pad.net)).pad_refs
                ref = f"{component.designator}.{pad.pad_number}"
                if ref not in refs:
                    refs.append(ref)
    for route in [*board.tracks, *board.vias]:
        if route.net:
            nets.setdefault(route.net, NetInfo(name=route.net))
    pairs.update(_explicit_pairs(records))
    _infer_pairs(nets, pairs)
    board.board_outline_bbox = bbox_from_points(outline)
    board.nets = list(nets.values())
    board.diff_pairs = list(pairs.values())
    return board


def _schematic_data(
    sheets: list[Path], configs: list[Path],
) -> tuple[SchematicSummary, dict[str, DiffPairDef], _SheetPositions]:
    summary = SchematicSummary()
    positions: _SheetPositions = {}
    pairs: dict[str, DiffPairDef] = {}
    for path in sorted(set(sheets)):
        stream = RecordStream.load(path)
        for head in stream.sections("SCH_PAGE"):
            sheet = _text(head.payload.get("uuid")) or f"{path.parent.name}/{path.name}#{head.doc_index}"
            summary.sheet_count += 1
            records = stream.active_records(head.doc_index)
            children = _child_attrs(records)
            for record in records:
                if record.kind == "COMPONENT":
                    summary.component_count += 1
                    attrs = _component_attrs(record, children[record.id])
                    if designator := _text(attrs.get("Designator"), record.payload.get("designator")):
                        summary.designators.append(designator)
                        try:
                            x, y = float(record.payload["x"]), float(record.payload["y"])
                        except (KeyError, TypeError, ValueError, OverflowError):
                            continue
                        if isfinite(x) and isfinite(y):
                            positions.setdefault(designator, (sheet, x, y))
                elif record.kind == "WIRE":
                    summary.wire_count += 1
            pairs.update(_explicit_pairs(records))
    for path in sorted(set(configs)):
        stream = RecordStream.load(path)
        for index in {record.doc_index for record in stream.records}:
            pairs.update(_explicit_pairs(stream.active_records(index)))
    return summary, pairs, positions


def resolve_project_files(project_path: str | Path) -> dict[str, Any]:
    """Resolve the primary board and its sheets from a folder project index."""
    path = Path(project_path)
    if path.suffix.lower() != ".eprj3":
        raise ValueError(f"Expected an .eprj3 folder project: {path}")
    index = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(index, dict) or index.get("format", "folder") != "folder":
        raise ValueError(f"{path}: expected a folder-format .eprj3 index")
    profile = index.get("profile") or {}
    root = path.parent
    pcbs = list(profile.get("pcbs", {}).values())
    entry = next((p for p in pcbs if p.get("title") and not p.get("parent_uuid")), None)
    if entry is None:
        entry = next((p for p in pcbs if p.get("title")), {})
    if title := entry.get("title"):
        pcb = root / "pcb" / f"{title}.epcb2"
    else:
        pcb = next(iter(sorted((root / "pcb").glob("*.epcb2"))), None)
    if pcb is None:
        raise ValueError(f"{path}: no PCB found")
    schematics = profile.get("schematics") or {}
    sheet_entries = profile.get("sheets") or {}
    board_id = entry.get("board")
    names = {
        key: sch.get("name") or sch.get("title") for key, sch in schematics.items()
        if not board_id or sch.get("board") in (None, "", board_id)
    }
    if names:
        sheets = [
            root / "sch" / names[sch_id] / f"{sheet['title']}.esch2"
            for sheet in sorted(sheet_entries.values(), key=lambda item: item.get("zIndex") or 0)
            if (sch_id := sheet.get("schematic_uuid")) in names and names[sch_id] and sheet.get("title")
        ]
        if not sheet_entries:
            sheets = sorted(sheet for name in names.values() if name
                            for sheet in (root / "sch" / name).glob("*.esch2"))
        configs = [config for name in names.values() if name
                   for config in (root / "sch" / name).glob("*.ecfg")]
    elif not schematics:
        sheets = sorted((root / "sch").rglob("*.esch2"))
        configs = list((root / "sch").rglob("*.ecfg"))
    else:
        sheets, configs = [], []
    return {"project_name": _text(index.get("name")) or path.stem, "root": root, "index_path": path,
            "pcb_path": pcb, "sheet_paths": list(dict.fromkeys(sheets)), "config_paths": sorted(set(configs))}


def load_board(path: str | Path) -> BoardIR:
    """Read a standalone PCB, or the first PCB and its schematics in a folder project."""
    path = Path(path)
    if path.suffix.lower() == ".epcb2":
        return _extract(RecordStream.load(path), path, path.stem, path, SchematicSummary(), {}, {})
    if path.suffix.lower() != ".eprj3":
        raise ValueError(f"Expected an .eprj3 project or .epcb2 board: {path}")
    files = resolve_project_files(path)
    summary, pairs, positions = _schematic_data(files["sheet_paths"], files["config_paths"])
    pcb = files["pcb_path"]
    return _extract(RecordStream.load(pcb), pcb, files["project_name"], path, summary, pairs, positions)
