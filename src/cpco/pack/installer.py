"""Install a hardware pack with consistent schematic and PCB identities."""

import json
import math
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from cpco.eprj3 import RecordStream, load_board, resolve_project_files
from cpco.eprj3.geometry import rotate
from cpco.eprj3.reader import _attrs, _child_attrs, _component_attrs, _text
from cpco.eprj3.writer import _mil, _pcb
from cpco.ir import BoardIR, ConstraintContract

from .models import InstallReport, LayoutTemplate, PackManifest, PackMode
from .slicer import LIBRARY_TYPES, NET_ATTRS, remap_schematic_links, shift_schematic


def _designators(refs: list[str], used: set[str]) -> dict[str, str]:
    used = {ref.upper() for ref in used}
    mapping = {ref: ref for ref in refs if ref.upper() not in used}
    used.update(ref.upper() for ref in mapping)
    for ref in refs:
        if ref in mapping:
            continue
        match = re.fullmatch(r"([A-Za-z_]+)(\d+)", ref)
        prefix = match[1] if match else f"{ref}_"
        number = int(match[2]) + 1 if match else 1
        while f"{prefix}{number}".upper() in used:
            number += 1
        mapping[ref] = f"{prefix}{number}"
        used.add(mapping[ref].upper())
    return mapping


def _fresh(used: set[str], prefix: str = "", length: int = 16, suffixes: tuple[str, ...] = ("",)) -> str:
    while True:
        value = prefix + uuid4().hex[:length]
        names = {value + suffix for suffix in suffixes}
        if not names & used:
            used.update(names)
            return value


def _component_refs(records):
    children = _child_attrs(records)
    return {r.id: _text(_component_attrs(r, children[r.id]).get("Designator"), r.payload.get("designator"))
            for r in records if r.kind == "COMPONENT"}


def _contents(streams):
    for stream in streams:
        for record in stream.records:
            if record.doc_type in {"SCH_PAGE", "PCB"} and isinstance(record.payload, dict):
                yield record


def _unique_ids(records) -> set[str]:
    return {str(value) for r in records for value in (
        _attrs(r.payload.get("attrs")).get("Unique ID"),
        r.payload.get("value") if r.kind == "ATTR" and r.payload.get("key") == "Unique ID" else None,
    ) if value}


def _known_nets(records) -> set[str]:
    return {str(value) for r in records for value in (
        r.payload.get("padNet"), r.payload.get("netName"),
        r.payload.get("value") if r.kind == "ATTR" and r.payload.get("key") in NET_ATTRS else None,
        r.keyed_id[1] if r.kind == "NET" and len(r.keyed_id) > 1 else None,
    ) if value}


def _net_mapping(manifest, layout, slice_records, overrides, target_nets, instance_tag):
    ports = {port.net for port in manifest.ports}
    internal = set(manifest.internal_nets)
    source = _known_nets(slice_records) | {pad.net for comp in layout.components for pad in comp.pads if pad.net}
    # Auto names are sheet-local even when an edited manifest omits them.
    internal.update(net for net in source - ports if net.startswith("$"))
    known = source | ports | internal
    if unknown := overrides.keys() - known:
        raise ValueError(f"Unknown pack nets: {', '.join(sorted(unknown))}")
    if any(not net.strip() for net in overrides.values()):
        raise ValueError("Mapped nets must have nonempty names")
    mapping = {net: overrides.get(net, net) for net in sorted(known) if net not in internal or net in overrides}
    used = {net.upper() for net in target_nets | set(mapping.values())}
    for name in sorted(internal - overrides.keys()):
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "net"
        base = f"$CPCO_{instance_tag}_{safe}"
        mapped, number = base, 1
        while mapped.upper() in used:
            number += 1
            mapped = f"{base}_{number}"
        mapping[name] = mapped
        used.add(mapped.upper())
    return mapping


def _add_libraries(target, index, source, types):
    known = target.section_doc_keys(types)
    count = 0
    for head in source.records:
        if head.kind != "DOCHEAD" or head.doc_type not in types:
            continue
        key = head.doc_type, head.payload.get("uuid")
        if key in known:
            # BLOB and FONT may use a shared section UUID containing distinct assets.
            if head.doc_type in {"BLOB", "FONT"}:
                dest = next(r for r in target.sections(head.doc_type) if r.payload.get("uuid") == key[1])
                present = {r.id for r in target.section_records(dest.doc_index) if r.id}
                add = [(r.header.copy(), r.payload) for r in source.active_records(head.doc_index)
                       if r.kind not in {"DOCHEAD", "META"} and r.id and r.id not in present]
                _insert(target, dest.doc_index, add)
            continue
        target.insert_section_before(index + count, source.section_records(head.doc_index))
        known.add(key)
        count += 1
    return count


def _insert(stream, index, items):
    ticket = max((record.header.get("ticket", 0) for record in stream.section_records(index)), default=0)
    stream.insert_records(index, [(header | {"ticket": ticket + i}, payload)
                                  for i, (header, payload) in enumerate(items, 1)])


def _sch_positions(records):
    children = _child_attrs(records)
    for record in records:
        p = record.payload
        if record.kind == "COMPONENT":
            attrs = _component_attrs(record, children[record.id])
            if "@Page Name" in attrs or "Page Size" in attrs or p.get("zIndex", 0) is None:
                continue
            for item in (record, *children[record.id]):
                if item.payload.get("x") is not None:
                    yield item.payload["x"], item.payload.get("y") or 0
        elif record.kind == "LINE" and p.get("lineGroup"):
            for x, y in (("startX", "startY"), ("endX", "endY")):
                if p.get(x) is not None:
                    yield p[x], p.get(y) or 0
        elif record.kind == "TEXT" and p.get("x") is not None:
            yield p["x"], p.get("y") or 0


def _sch_merge(target, head, source, records, ids_used, refs, uids, nets):
    existing = list(_sch_positions(target.active_records(head.doc_index)))
    incoming = list(_sch_positions(records))
    dx = dy = 0
    if existing and incoming:
        dx = math.ceil((max(x for x, _ in existing) + 120 - min(x for x, _ in incoming)) / 5) * 5
        dy = math.ceil((min(y for _, y in existing) - min(y for _, y in incoming)) / 5) * 5
    comps = _component_refs(records)
    children = _child_attrs(records)
    power_names = {r.payload.get("parentId"): r.payload.get("value") for r in records
                   if r.kind == "ATTR" and r.payload.get("key") == "Global Net Name"}
    ids = {r.id: _fresh(ids_used) for r in records if r.id}
    inserted = []
    for r in records:
        payload = remap_schematic_links(shift_schematic(r.payload, dx, dy), ids)
        child_records = []
        if r.kind == "COMPONENT":
            ref = comps[r.id]
            attrs = _attrs(payload.get("attrs"))
            if ref in refs:
                for key, value in (("Designator", refs[ref]), ("Unique ID", uids[ref])):
                    if key in attrs:
                        attrs[key] = value
                    elif not any(a.payload.get("key") == key for a in children[r.id]):
                        child_records.append(({"type": "ATTR", "id": _fresh(ids_used)}, {
                            "parentId": ids[r.id], "key": key, "value": value, "x": None, "y": None,
                            "keyVisible": False, "valueVisible": False, "yAxisDirection": "up",
                        }))
                if "designator" in payload:
                    payload["designator"] = refs[ref]
            elif (net := attrs.get("Global Net Name")) in nets:
                attrs["Global Net Name"] = nets[net]
                if attrs.get("Name") == net:
                    attrs["Name"] = nets[net]
            if attrs or "attrs" in payload:
                payload["attrs"] = attrs
        if r.kind == "ATTR":
            key, value = payload.get("key"), payload.get("value")
            parent = r.payload.get("parentId")
            ref = comps.get(parent)
            if ref in refs and key in {"Designator", "Unique ID"}:
                payload["value"] = refs[ref] if key == "Designator" else uids[ref]
            elif isinstance(value, str) and value in nets and (key in NET_ATTRS or (
                key == "Name" and value == power_names.get(parent)
            )):
                payload["value"] = nets[value]
        inserted.append(({"type": r.kind, "id": ids.get(r.id) or _fresh(ids_used)}, payload))
        inserted.extend(child_records)
    count = _add_libraries(target, head.doc_index, source, LIBRARY_TYPES)
    _insert(target, head.doc_index, inserted)
    return count, sum(ref in refs for ref in comps.values())


def _pcb_pose_bounds(board: BoardIR):
    xs = []
    ys = []
    if box := board.board_outline_bbox:
        xs.extend([box.min_x_mm, box.max_x_mm])
        ys.extend([box.min_y_mm, box.max_y_mm])
    for comp in board.components:
        if box := comp.courtyard_bbox:
            for dx in (box.min_x_mm, box.max_x_mm):
                for dy in (box.min_y_mm, box.max_y_mm):
                    rx, ry = rotate(-dx if comp.layer == "BOTTOM" else dx, dy, comp.angle_deg)
                    xs.append(comp.x_mm + rx)
                    ys.append(comp.y_mm + ry)
        else:
            xs.append(comp.x_mm)
            ys.append(comp.y_mm)
    return max(xs, default=0), min(ys, default=0)


def _default_anchor(board, layout):
    right, bottom = _pcb_pose_bounds(board)
    xs, ys = [], []
    for comp in layout.components:
        xs.append(comp.dx_mm)
        ys.append(comp.dy_mm)
        if box := comp.courtyard_bbox:
            for dx in (box.min_x_mm, box.max_x_mm):
                for dy in (box.min_y_mm, box.max_y_mm):
                    rx, ry = rotate(-dx if comp.layer == "BOTTOM" else dx, dy,
                                    layout.anchor_angle_deg + comp.d_angle_deg)
                    xs.append(comp.dx_mm + rx)
                    ys.append(comp.dy_mm + ry)
    return right + 5 - min(xs, default=0), bottom - min(ys, default=0)


def _keyed_id(*parts):
    return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))


def _pcb_merge(target, index, active, source, layout, anchor, refs, uids, nets, pairs, ids_used):
    inserted = []
    existing_nets = {r.keyed_id[1]: r for r in active if r.kind == "NET" and len(r.keyed_id) > 1}
    introduced = {nets.get(pad.net, pad.net) for comp in layout.components for pad in comp.pads if pad.net}
    annotations = {}
    for pair in pairs:
        annotations[pair.positive_net] = (pair.name, True)
        annotations[pair.negative_net] = (pair.name, False)
    for name in sorted(introduced | annotations.keys()):
        pair, positive = annotations.get(name, (None, False))
        if current := existing_nets.get(name):
            if pair and not current.payload.get("differentialName"):
                current.update_payload(differentialName=pair, isPositiveNet=positive)
            continue
        inserted.append(({"type": "NET", "id": _keyed_id("NET", name)}, {
            "netType": None, "specialColor": None, "retLine": True, "equalLengthGroupName": None,
            "differentialName": pair, "isPositiveNet": positive,
        }))
    for comp in layout.components:
        ref = comp.designator
        element = _fresh(ids_used, suffixes=("", "e17", "e18", "e0"))
        layer = 1 if comp.layer == "TOP" else 2
        x, y = _mil(anchor[0] + comp.dx_mm), _mil(anchor[1] + comp.dy_mm)
        inserted.append(({"type": "COMPONENT", "id": element}, {
            "partitionId": "", "groupId": 0, "layerId": layer, "x": x, "y": y, "locked": False, "zIndex": -1,
            "angle": (layout.anchor_angle_deg + comp.d_angle_deg) % 360,
            "attrs": {"Unique ID": uids[ref], "Reuse Block": "", "Group ID": "", "Channel ID": "",
                      **({"Value": comp.value} if comp.value else {})},
        }))
        dx, dy = comp.designator_offset_mil or (0, 0)
        for key, value, suffix in (("Footprint", comp.footprint_uuid, "e17"),
                                   ("Designator", refs[ref], "e18"), ("Device", comp.device_uuid, "e0")):
            if not value:
                continue
            visible = key == "Designator"
            inserted.append(({"type": "ATTR", "id": element + suffix}, {
                "partitionId": "", "groupID": 0, "parentId": element,
                "layerId": layer + 2 if visible else layer, "x": x + dx if visible else None,
                "y": y + dy if visible else None, "key": key, "value": value,
                "keyVisible": False, "valueVisible": visible, "fontFamily": "default", "fontSize": 45,
                "strokeWidth": 6, "bold": 0, "italic": 0, "origin": "LEFT_BOTTOM", "angle": 0,
                "reverse": False, "expansion": 0, "mirror": layer == 2 and visible, "locked": False,
                "zIndex": -1, "specialColor": None,
            }))
        for pad in comp.pads:
            pad_id = _keyed_id("PAD_NET", element, pad.pad_number, pad.pad_id)
            inserted.append(({"type": "PAD_NET", "id": pad_id}, {
                "partitionId": "", "padNet": nets.get(pad.net, pad.net), "padLen": None, "attrsMap": {},
            }))
    count = _add_libraries(target, index, source, LIBRARY_TYPES)
    _insert(target, index + count, inserted)
    return count


def _instance_name(name, used):
    number = 1
    candidate = name
    while candidate in used:
        number += 1
        candidate = f"{name}#{number}"
    used.add(candidate)
    return candidate


def _merge_contract(contract, pack, pack_id, mode, refs, nets, board):
    remapped = pack.model_copy(deep=True)
    used_groups = {g.pack_id for g in contract.module_groups}
    instance = _instance_name(pack_id, used_groups)
    for group in remapped.module_groups:
        group.pack_id = instance if group.pack_id == pack_id else _instance_name(group.pack_id, used_groups)
        group.mode = mode
        group.members = [refs[r] for r in group.members]
        group.core_locked_members = [refs[r] for r in group.core_locked_members]
        group.template_offsets_mm = {refs[r]: offset for r, offset in group.template_offsets_mm.items()}
    contract.module_groups.extend(remapped.module_groups)

    pairs = {(p.positive_net, p.negative_net): p.name for p in [*board.diff_pairs, *contract.diff_pairs]}
    pair_names = set(pairs.values())
    net_pairs = {net: pair for pair in pairs for net in pair}
    for pair in remapped.diff_pairs:
        pair.positive_net = nets.get(pair.positive_net, pair.positive_net)
        pair.negative_net = nets.get(pair.negative_net, pair.negative_net)
        pair.flow_chain = [refs[r] for r in pair.flow_chain]
        key = pair.positive_net, pair.negative_net
        if key[0] == key[1] or any(net in net_pairs and net_pairs[net] != key for net in key):
            raise ValueError(f"Differential nets conflict with another pair: {key[0]}, {key[1]}")
        if key not in pairs:
            pairs[key] = _instance_name(pair.name, pair_names)
            net_pairs.update(dict.fromkeys(key, key))
        pair.name = pairs[key]
    contract.diff_pairs.extend(remapped.diff_pairs)

    for cap in remapped.decoupling:
        cap.cap_ref, cap.target_ic = refs[cap.cap_ref], refs[cap.target_ic]
        cap.power_net = nets.get(cap.power_net, cap.power_net)
    contract.decoupling.extend(remapped.decoupling)
    contract.layer_policy.locked_layers.update({refs[r]: layer for r, layer in remapped.layer_policy.locked_layers.items()})
    for lock in remapped.spatial_locks:
        lock.comp_ref = refs[lock.comp_ref]
    contract.spatial_locks.extend(remapped.spatial_locks)

    class_names = {rule.name for rule in contract.net_classes}
    for rule in remapped.net_classes:
        rule.nets = list(dict.fromkeys(nets.get(net, net) for net in rule.nets))
        current = next((c for c in contract.net_classes if c.model_dump(exclude={"nets"}) ==
                        rule.model_dump(exclude={"nets"})), None)
        if current is None:
            rule.name = _instance_name(rule.name, class_names)
            contract.net_classes.append(rule)
        else:
            current.nets = list(dict.fromkeys([*current.nets, *rule.nets]))
    contract.notes.extend(note for note in remapped.notes if note not in contract.notes)
    contract.preserve_schematic_pins = True
    return instance, remapped.diff_pairs


def _replace_bytes(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _save_install(streams, constraints_path, contract):
    # Prepare all streams before changing the project, and restore originals on a failed write.
    originals = {path: path.read_bytes() for path, _ in streams}
    for _, stream in streams:
        stream.to_bytes()
    data = (contract.model_dump_json(indent=2) + "\n").encode("utf-8")
    constraints_path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        for path, stream in streams:
            stream.save(path)
            written.append(path)
        _replace_bytes(constraints_path, data)
    except OSError as exc:
        for path in reversed(written):
            try:
                _replace_bytes(path, originals[path])
            except OSError as rollback:
                exc.add_note(f"Could not restore {path}: {rollback}")
        raise


def install_pack(
    project_path: str | Path, pack_dir: str | Path, *, mode: PackMode | None = None,
    net_map: dict[str, str] | None = None, constraints_path: str | Path | None = None,
    sch_only: bool = False, anchor_mm: tuple[float, float] | None = None,
) -> InstallReport:
    files = resolve_project_files(project_path)
    pack_dir = Path(pack_dir)
    manifest = PackManifest.model_validate_json((pack_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    layout = LayoutTemplate.model_validate_json((pack_dir / "layout_template.json").read_text(encoding="utf-8-sig"))
    pack = ConstraintContract.model_validate_json((pack_dir / "constraints.json").read_text(encoding="utf-8-sig"))
    source = RecordStream.load(pack_dir / "slice.esch2")
    mode = mode or manifest.default_mode
    if mode not in {"rigid", "elastic"}:
        raise ValueError(f"Unknown pack installation mode: {mode}")
    if anchor_mm is not None and (len(anchor_mm) != 2 or not all(map(math.isfinite, anchor_mm))):
        raise ValueError("Anchor must contain two finite millimeter coordinates")
    if (not manifest.members or len({ref.upper() for ref in manifest.members}) != len(manifest.members)
            or sorted(manifest.members) != sorted(c.designator for c in layout.components)
            or layout.pack_id != manifest.pack_id):
        raise ValueError("Pack manifest and layout must agree on pack ID and unique members")
    pages = list(source.sections("SCH_PAGE"))
    if len(pages) != 1:
        raise ValueError("Pack slice must have one SCH_PAGE document")
    records = [r for r in source.active_records(pages[0].doc_index)
               if r.kind in {"COMPONENT", "ATTR", "WIRE", "LINE", "TEXT"}]
    if not files["sheet_paths"]:
        raise ValueError("Target project has no schematic sheets")
    pcb_path = files["pcb_path"]
    constraints_path = Path(constraints_path) if constraints_path is not None else files["root"] / "cpco_constraints.json"
    if constraints_path.resolve() in {Path(p).resolve() for p in [files["index_path"], pcb_path, *files["sheet_paths"],
                                                                  *files["config_paths"]]}:
        raise ValueError("Constraint output would overwrite an EasyEDA project file")
    lock = files["root"] / ".cpco-install.lock"
    try:
        handle = lock.open("x")
    except FileExistsError as exc:
        raise ValueError(f"Another pack installation holds {lock}") from exc
    try:
        return _install(files, manifest, layout, pack, mode, net_map or {}, constraints_path,
                        sch_only, anchor_mm, source, records)
    finally:
        handle.close()
        lock.unlink()


def _install(files, manifest, layout, pack, mode, overrides, constraints_path,
             sch_only, anchor_mm, source, records):
    sch_path, pcb_path = files["sheet_paths"][0], files["pcb_path"]
    sheets = [RecordStream.load(path) for path in files["sheet_paths"]]
    target = sheets[0]
    head = next(target.sections("SCH_PAGE"), None)
    if head is None:
        raise ValueError(f"{sch_path}: no SCH_PAGE document")
    pcb, pcb_index, pcb_active = _pcb(pcb_path)
    board = load_board(files["index_path"])
    target_records = list(_contents([*sheets, pcb]))
    uid_used = _unique_ids(target_records)
    ids_used = {r.id for stream in [*sheets, pcb] for r in stream.records if r.id}
    designators = {c.designator for c in board.components} | set(board.schematic.designators)
    refs = _designators(manifest.members, designators)
    uids = {ref: _fresh(uid_used, prefix="cpco_", length=8) for ref in refs}
    nets = _net_mapping(manifest, layout, records, overrides, _known_nets(target_records), uuid4().hex[:8])
    if constraints_path.exists():
        contract = ConstraintContract.model_validate_json(constraints_path.read_text(encoding="utf-8-sig"))
    else:
        contract = ConstraintContract(layer_policy=pack.layer_policy.model_copy(update={"locked_layers": {}}))
        if any(comp.layer == "BOTTOM" for comp in board.components) and contract.layer_policy.policy == "top_only":
            contract.layer_policy.policy = "prefer_top"
    try:
        instance, pairs = _merge_contract(contract, pack, manifest.pack_id, mode, refs, nets, board)
    except KeyError as exc:
        raise ValueError(f"Pack constraints refer to an unknown member: {exc.args[0]}") from exc
    count, sch_count = _sch_merge(target, head, source, records, ids_used, refs, uids, nets)
    warnings = []
    if missing := refs.keys() - set(_component_refs(records).values()):
        warnings.append(f"Pack members without schematic symbols: {', '.join(sorted(missing))}")
    streams = [(sch_path, target)]
    if not sch_only:
        count += _pcb_merge(pcb, pcb_index, pcb_active, source, layout, anchor_mm or _default_anchor(board, layout),
                            refs, uids, nets, pairs, ids_used)
        streams.append((pcb_path, pcb))
    _save_install(streams, constraints_path, contract)
    return InstallReport(pack_id=manifest.pack_id, instance_id=instance, mode=mode, designator_map=refs, net_map=nets,
                         sch_file=str(sch_path), pcb_file=None if sch_only else str(pcb_path),
                         constraints_file=str(constraints_path), inserted_sch_components=sch_count,
                         inserted_pcb_components=0 if sch_only else len(layout.components),
                         added_library_sections=count, warnings=warnings)
