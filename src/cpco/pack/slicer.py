"""Extract a standalone schematic and a relative PCB layout for a module."""

import json
from collections import defaultdict, deque
from collections.abc import Iterator
from math import hypot
from typing import Any
from uuid import uuid4

from cpco.eprj3 import RecordStream, StreamRecord
from cpco.eprj3.geometry import XY, rotate
from cpco.eprj3.reader import _child_attrs, _component_attrs, _library, _reference, _text
from cpco.ir import BoardIR

from .clustering import relative_pose
from .models import LayoutComponentTemplate, LayoutPadTemplate, LayoutTemplate, ModuleCandidate

LIBRARY_TYPES = {"SYMBOL", "FOOTPRINT", "DEVICE", "BLOB", "FONT"}
NET_ATTRS = {"NET", "Global Net Name"}
_TOLERANCE = 1.0
Segment = tuple[XY, XY]


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
        if value.startswith("data:"):
            return
        if "|" in value:
            yield from value.split("|")
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _library_sections(streams: list[RecordStream], records: list[StreamRecord],
                      extra_refs: list[str]) -> list[list[StreamRecord]]:
    """Follow document UUIDs and asset IDs from page primitives into their libraries."""
    sections = {}
    by_ref = defaultdict(set)
    for stream in streams:
        for head in stream.records:
            if head.kind != "DOCHEAD" or head.doc_type not in LIBRARY_TYPES:
                continue
            uuid = head.payload.get("uuid")
            if not uuid or (key := (head.doc_type, uuid)) in sections:
                continue
            sections[key] = stream.section_records(head.doc_index)
            by_ref[uuid].add(key)
            if head.doc_type in {"BLOB", "FONT"}:
                for record in sections[key][1:]:
                    if record.id:
                        by_ref[record.id].add(key)
                    if isinstance(record.payload, dict):
                        for field in ("name", "fontFamily", "filename"):
                            if value := record.payload.get(field):
                                by_ref[value].add(key)
    selected = set()
    queue = deque([extra_refs, *(record.payload for record in records)])
    while queue:
        for ref in _strings(queue.popleft()):
            for key in by_ref.get(ref, ()):
                if key not in selected:
                    selected.add(key)
                    queue.extend(record.payload for record in sections[key][1:])
    return [section for key, section in sections.items() if key in selected]


def schematic_pins(component: StreamRecord, symbol_records: list[StreamRecord]) -> list[tuple[str, XY]]:
    """Return (pin number, sheet connection point) in EasyEDA's upward Y axis."""
    pose = component.payload
    ox, oy = pose.get("x", 0), pose.get("y", 0)
    if ox is None or oy is None:
        return []
    attrs = _child_attrs(symbol_records)
    pins = []
    for pin in symbol_records:
        data = pin.payload
        if pin.kind != "PIN" or (data.get("partId") and pose.get("partId")
                                 and data["partId"] != pose["partId"]):
            continue
        x, y = data["x"], data["y"]
        if pose.get("isMirror"):
            x = -x
        dx, dy = rotate(x, y, pose.get("rotation") or 0)
        number = _text(data.get("num"), data.get("pinNumber"), next((
            r.payload.get("value") for r in attrs[pin.id] if r.payload.get("key") == "Pin Number"
        ), None))
        pins.append((number, (round(ox + dx, 9), round(oy + dy, 9))))
    return pins


def _touches(point: XY, segment: Segment) -> bool:
    (x, y), (ex, ey) = segment
    dx, dy = ex - x, ey - y
    px, py = point[0] - x, point[1] - y
    length_sq = dx * dx + dy * dy
    t = max(0.0, min(1.0, (px * dx + py * dy) / length_sq)) if length_sq else 0.0
    return hypot(px - t * dx, py - t * dy) <= _TOLERANCE


def _line_segment(record: StreamRecord) -> Segment | None:
    p = record.payload
    if all(p.get(key) is not None for key in ("startX", "startY", "endX", "endY")):
        return ((p["startX"], p["startY"]), (p["endX"], p["endY"]))
    return None


def _page_slice(records, symbols, devices, members, include_power_symbols, pin_nets):
    children = _child_attrs(records)
    kept_components = set()
    member_pins = []
    blocked = []
    flags = {}
    wires = {r.id for r in records if r.kind == "WIRE"}
    segments = defaultdict(list)
    for record in records:
        if record.kind == "LINE" and record.payload.get("lineGroup") in wires:
            if segment := _line_segment(record):
                segments[record.payload["lineGroup"]].append(segment)
        if record.kind != "COMPONENT":
            continue
        attrs = _component_attrs(record, children[record.id])
        ref = _text(attrs.get("Designator"), record.payload.get("designator"))
        device = devices.get(_reference(attrs.get("Device")), ({}, []))[0]
        symbol = _reference(attrs.get("Symbol") or (device.get("attributes") or {}).get("Symbol"))
        meta, primitives = symbols.get(symbol, ({}, []))
        pins = schematic_pins(record, primitives)
        if ref in members:
            kept_components.add(record.id)
            member_pins.extend((point, pin_nets.get((ref, number), "")) for number, point in pins)
        elif ref and "?" not in ref:
            blocked.extend(point for _, point in pins)
        elif (include_power_symbols and not meta.get("title", "").startswith("Drawing-Symbol")
              and (attrs.get("Global Net Name") or meta.get("docType") in {17, 18})):
            flags[record.id] = [point for _, point in pins]

    # A schematic junction needs at least one segment endpoint. A crossing alone is not a connection.
    neighbors = defaultdict(set)
    net_names = {}
    for wire, lines in segments.items():
        net_names[wire] = {r.payload["value"] for r in children[wire]
                           if r.payload.get("key") == "NET" and r.payload.get("value")}
    wire_ids = list(segments)
    for i, wire in enumerate(wire_ids):
        for other in wire_ids[i + 1:]:
            if net_names[wire] and net_names[other] and net_names[wire] != net_names[other]:
                continue
            if any(_touches(point, line) and not any(
                hypot(point[0] - pin[0], point[1] - pin[1]) <= _TOLERANCE for pin in blocked
            ) for a in segments[wire] for b in segments[other]
                  for ends, line in ((a, b), (b, a)) for point in ends):
                neighbors[wire].add(other)
                neighbors[other].add(wire)

    touching = {wire: {net for point, net in member_pins if any(_touches(point, s) for s in lines)}
                for wire, lines in segments.items()}
    kept_wires = {wire for wire, nets in touching.items() if nets}
    queue = deque(kept_wires)
    while queue:
        for wire in neighbors[queue.popleft()] - kept_wires:
            kept_wires.add(wire)
            queue.append(wire)

    for comp_id, pins in flags.items():
        if any(_touches(pin, line) for pin in pins for wire in kept_wires for line in segments[wire]) or any(
            hypot(pin[0] - point[0], pin[1] - point[1]) <= _TOLERANCE
            for pin in pins for point, _ in member_pins
        ):
            kept_components.add(comp_id)

    # Label anonymous wire groups using the source pad nets so installation can scope them.
    added = []
    visited = set()
    for wire in wire_ids:
        if wire not in kept_wires or wire in visited:
            continue
        group = {wire}
        queue = deque([wire])
        while queue:
            for other in (neighbors[queue.popleft()] & kept_wires) - group:
                group.add(other)
                queue.append(other)
        visited.update(group)
        nets = set().union(*(touching[item] for item in group)) - {""}
        if len(nets) != 1 or any(net_names[item] for item in group) or any(
            _touches(pin, line) for comp_id in flags.keys() & kept_components for pin in flags[comp_id]
            for item in group for line in segments[item]
        ):
            continue
        x, y = segments[wire][0][0]
        added.append(("ATTR", uuid4().hex[:16], {
            "parentId": wire, "key": "NET", "value": nets.pop(), "x": x, "y": y,
            "rotation": 0, "keyVisible": False, "valueVisible": True, "yAxisDirection": "up",
        }))

    kept = []
    for record in records:
        p = record.payload
        parent = p.get("parentId") or ""
        if ((record.kind == "COMPONENT" and record.id in kept_components)
                or (record.kind == "WIRE" and record.id in kept_wires)
                or (record.kind == "LINE" and p.get("lineGroup") in kept_wires)
                or (record.kind == "ATTR" and (parent in kept_components | kept_wires
                    or (p.get("key") == "NO_CONNECT" and parent.split("-", 1)[0] in kept_components)))):
            kept.append(record)
    return kept, added


def shift_schematic(payload: dict, dx: float, dy: float) -> dict:
    shifted = payload.copy()
    for key, delta in (("x", dx), ("y", dy), ("startX", dx), ("startY", dy), ("endX", dx), ("endY", dy)):
        if shifted.get(key) is not None:
            shifted[key] += delta
    return shifted


def remap_schematic_links(payload: dict, ids: dict[str, str]) -> dict:
    for field in ("parentId", "lineGroup"):
        if ref := payload.get(field):
            if ref in ids:
                payload[field] = ids[ref]
            elif field == "parentId" and payload.get("key") == "NO_CONNECT":
                parent, separator, suffix = ref.partition("-")
                if parent in ids:
                    payload[field] = ids[parent] + separator + suffix
    return payload


def _frame(header: dict, payload: dict) -> str:
    return f"{json.dumps(header, separators=(',', ':'))}||{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}|\n"


def build_schematic_slice(
    sch_streams: list[RecordStream], members: set[str], pack_title: str, *,
    include_power_symbols: bool = True, _pcb_stream: RecordStream | None = None,
    _pin_nets: dict[tuple[str, str], str] | None = None,
    _pcb_library_refs: list[str] | None = None,
) -> RecordStream:
    """Keep member symbols, connected wire geometry, and required library documents."""
    streams = [*sch_streams, *([_pcb_stream] if _pcb_stream is not None else [])]
    symbols = {}
    devices = {}
    for stream in reversed(streams):
        symbols.update(_library(stream, "SYMBOL"))
        devices.update(_library(stream, "DEVICE"))
    pages = []
    for stream in sch_streams:
        for head in stream.sections("SCH_PAGE"):
            records = stream.active_records(head.doc_index)
            kept, added = _page_slice(records, symbols, devices, members, include_power_symbols, _pin_nets or {})
            if kept:
                pages.append((kept, added))

    references = [record for kept, _ in pages for record in kept]
    library = _library_sections(streams, references, _pcb_library_refs or [])
    chunks = []
    for section in library:
        for record in section:
            line = record.serialize()
            if not record.line_ending:
                line += ("|" if record.kind and not line.rstrip().endswith("|") else "") + "\n"
            chunks.append(line)
    chunks.extend([
        _frame({"type": "DOCHEAD", "ticket": 1}, {"docType": "SCH_PAGE", "uuid": uuid4().hex[:16]}),
        _frame({"type": "META", "id": "META", "ticket": 2}, {"title": pack_title, "source": "", "zIndex": 1}),
    ])
    ticket = 2
    used_ids = set()
    right = None
    for kept, added in pages:
        xs = [r.payload[k] for r in kept for k in ("x", "startX", "endX") if r.payload.get(k) is not None]
        dx = 0 if right is None or not xs else right + 120 - min(xs)
        if xs:
            right = max(xs) + dx
        ids = {}
        all_records = [(r.kind, r.id, r.payload) for r in kept] + added
        for _, ref, _ in all_records:
            ids[ref] = uuid4().hex[:16] if ref in used_ids else ref
            used_ids.add(ids[ref])
        for kind, ref, payload in all_records:
            ticket += 1
            payload = remap_schematic_links(shift_schematic(payload, dx, 0), ids)
            chunks.append(_frame({"type": kind, "ticket": ticket, "id": ids[ref]}, payload))
    return RecordStream.parse("".join(chunks))


def build_layout_template(board: BoardIR, pcb_stream: RecordStream, candidate: ModuleCandidate) -> LayoutTemplate:
    by_ref = {component.designator: component for component in board.components}
    anchor = by_ref[(candidate.core_members or candidate.members)[0]]
    pcb = next(pcb_stream.sections("PCB"))
    records = pcb_stream.active_records(pcb.doc_index)
    source_components = {r.id: r for r in records if r.kind == "COMPONENT"}
    children = _child_attrs(records)
    devices = _library(pcb_stream, "DEVICE")
    components = []
    for ref in candidate.members:
        comp = by_ref[ref]
        source = source_components[comp.id]
        attrs = _component_attrs(source, children[comp.id])
        device = _reference(attrs.get("Device") or attrs.get("DeviceName"))
        device_attrs = devices.get(device, ({}, []))[0].get("attributes") or {}
        footprint = _reference(attrs.get("Footprint") or source.payload.get("footprintId")
                               or device_attrs.get("Footprint"))
        label = next((r.payload for r in children[comp.id] if r.payload.get("key") == "Designator"), {})
        offset = None
        if label.get("x") is not None and label.get("y") is not None:
            offset = label["x"] - source.payload.get("x", 0), label["y"] - source.payload.get("y", 0)
        dx, dy, angle = relative_pose(comp, anchor)
        components.append(LayoutComponentTemplate(
            designator=ref, package=comp.package, value=comp.value, device_title=comp.device_title,
            footprint_uuid=footprint, device_uuid=device, dx_mm=dx, dy_mm=dy, d_angle_deg=angle,
            layer=comp.layer, courtyard_bbox=comp.courtyard_bbox, designator_offset_mil=offset,
            pads=[LayoutPadTemplate(pad_number=p.pad_number, pad_id=p.pad_id, net=p.net) for p in comp.pads],
        ))
    return LayoutTemplate(pack_id=candidate.pack_id, anchor_ref=anchor.designator, anchor_angle_deg=anchor.angle_deg,
                          bbox_mm=candidate.bbox_mm, components=components)
