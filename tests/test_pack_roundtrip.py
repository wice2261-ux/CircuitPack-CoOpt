import json
import re
import shutil
from collections import Counter
from pathlib import Path

import pytest

from cpco.eprj3 import LcedaCli, RecordStream, load_board, resolve_project_files
from cpco.eprj3.reader import _child_attrs, _component_attrs, _library
from cpco.ir import ConstraintContract
from cpco.pack import build_selector_payload, decompile_project, discover_modules, export_open_source_bundle, install_pack
from cpco.pack.models import LayoutTemplate, PackManifest, PackSelectionItem, PackSelectionSpec
from cpco.pack.slicer import build_schematic_slice, schematic_pins

from test_eprj3_roundtrip import REFERENCE, record, synthetic_project  # noqa: F401


FILES = {"manifest.json", "slice.esch2", "layout_template.json", "constraints.json", "PACK_README.md"}


def _read_pack(pack):
    assert {p.name for p in pack.iterdir()} == FILES
    manifest = PackManifest.model_validate_json((pack / "manifest.json").read_text(encoding="utf-8"))
    layout = LayoutTemplate.model_validate_json((pack / "layout_template.json").read_text(encoding="utf-8"))
    contract = ConstraintContract.model_validate_json((pack / "constraints.json").read_text(encoding="utf-8"))
    slice_stream = RecordStream.load(pack / "slice.esch2")
    assert pack.name == f"{manifest.pack_id}.hwpack"
    assert set(manifest.files.values()) == FILES
    assert {c.designator for c in layout.components} == set(manifest.members)
    group, = contract.module_groups
    assert group.pack_id == layout.pack_id == manifest.pack_id
    assert group.mode == manifest.default_mode
    assert contract.preserve_schematic_pins
    for comp in layout.components:
        assert group.template_offsets_mm[comp.designator] == (comp.dx_mm, comp.dy_mm, comp.d_angle_deg)
    docs = list(slice_stream.sections("SCH_PAGE"))
    assert len(docs) == 1
    assert docs[0].doc_index == max(r.doc_index for r in slice_stream.records)
    page = slice_stream.active_records(docs[0].doc_index)
    tickets = [r.header["ticket"] for r in page]
    assert tickets == sorted(set(tickets))
    wires = {r.id for r in page if r.kind == "WIRE"}
    assert all(r.payload["lineGroup"] in wires for r in page if r.kind == "LINE")
    assert all(r.line_ending and r.raw_line.rstrip().endswith("|") for r in page)
    readme = (pack / "PACK_README.md").read_text(encoding="utf-8")
    assert all(word in readme for word in ("BOM", "对外电气端口", manifest.pack_id, "--mode rigid"))
    return manifest, layout


def _active(stream, kind):
    return stream.active_records(next(stream.sections(kind)).doc_index)


def _components(records):
    children = _child_attrs(records)
    return {attrs["Designator"]: (r, attrs) for r in records if r.kind == "COMPONENT"
            if (attrs := _component_attrs(r, children[r.id])).get("Designator")}


def _clean_target(root):
    root.mkdir()
    index = root / "Clean.eprj3"
    index.write_text('{"name":"Clean","format":"folder"}', encoding="utf-8")
    sch = root / "sch" / "Schematic1" / "Blank.esch2"
    pcb = root / "pcb" / "Blank.epcb2"
    sch.parent.mkdir(parents=True)
    pcb.parent.mkdir()
    sch.write_text("\n".join([
        record("DOCHEAD", {"docType": "SCH_PAGE", "uuid": "f000d5e123456789"}),
        record("META", {"title": "Blank", "source": "", "zIndex": 1}, "META", 2),
    ])[:-1], encoding="utf-8")
    pcb.write_text("\n".join([
        record("DOCHEAD", {"docType": "PCB", "uuid": "f000d5e123456780"}),
        record("META", {"title": "Blank", "source": ""}, "META", 2),
        *(record("LAYER", {"layerType": kind, "layerName": kind, "use": True}, ["LAYER", i], i + 2)
          for i, kind in enumerate(("TOP", "BOTTOM", "TOP_SILK", "BOTTOM_SILK"), 1)),
    ])[:-1], encoding="utf-8")
    return index, sch, pcb


@pytest.fixture(scope="module")
def live_packs(tmp_path_factory):
    if not REFERENCE.is_file():
        pytest.skip("local IMU reference project is unavailable")
    return decompile_project(REFERENCE, tmp_path_factory.mktemp("imu-hwpacks"))


@pytest.fixture(scope="module")
def validator():
    cli = LcedaCli()
    if not cli.executable:
        pytest.skip("lceda-pro is unavailable")
    return cli


def test_clone_section_with_crlf_and_preserved_eof():
    source = RecordStream.parse("\n".join([
        record("DOCHEAD", {"docType": "SYMBOL", "uuid": "symbol"}),
        record("META", {"title": "Symbol"}, "META")[:-1],
    ]))
    head = record("DOCHEAD", {"docType": "SCH_PAGE", "uuid": "page"})
    eof = record("META", {"title": "Page"}, "META")[:-1]
    target = RecordStream.parse("\ufeff" + head + "\r\n" + eof)
    assert target.insert_section_before(0, source.section_records(0)) == 0
    assert target.section_doc_keys() == {("SYMBOL", "symbol"), ("SCH_PAGE", "page")}
    assert target.section_doc_keys(set()) == set()
    assert [r.doc_index for r in target.records] == [0, 0, 1, 1]
    assert target.records[1].serialize().endswith("|\r\n")
    assert target.to_bytes().endswith((head + "\r\n" + eof).encode())
    target.records[1].payload["title"] = "Changed"
    assert source.records[1].payload["title"] == "Symbol"
    with pytest.raises(ValueError, match="No DOCHEAD"):
        target.insert_section_before(8, source.records)


def test_decompile_synthetic(synthetic_project, tmp_path):
    index, board = synthetic_project
    files = resolve_project_files(index)
    assert files["index_path"] == index and files["pcb_path"] == board
    assert [p.name for p in files["sheet_paths"] + files["config_paths"]] == ["Page.esch2", "Main.ecfg"]
    pack, = decompile_project(index, tmp_path / "packs")
    manifest, layout = _read_pack(pack)
    assert manifest.members == ["U1"]
    assert layout.components[0].designator_offset_mil == (10, 0)
    assert {("FOOTPRINT", "foot"), ("DEVICE", "dev")} <= RecordStream.load(pack / "slice.esch2").section_doc_keys()
    assert _components(_active(RecordStream.load(pack / "slice.esch2"), "SCH_PAGE")).keys() == {"U1"}


def test_slice_follows_wire_junctions_and_only_copies_referenced_libraries():
    source = RecordStream.parse("\n".join([
        record("DOCHEAD", {"docType": "BLOB", "uuid": "BLOB"}),
        record("BLOB", {"content": "data:image/png;base64,abc"}, "image-ref"),
        record("DOCHEAD", {"docType": "SYMBOL", "uuid": "selected-symbol"}),
        record("PIN", {"x": 0, "y": 0}, "e1"),
        record("IMAGE", {"url": "image-ref"}, "e2"),
        record("DOCHEAD", {"docType": "SYMBOL", "uuid": "other-symbol"}),
        record("PIN", {"x": 0, "y": 0}, "e1"),
        record("DOCHEAD", {"docType": "SCH_PAGE", "uuid": "page"}),
        record("COMPONENT", {"x": 0, "y": 0, "attrs": {"Designator": "U1", "Symbol": "selected-symbol"}}, "u1"),
        record("COMPONENT", {"x": 25, "y": 0, "attrs": {"Designator": "U2", "Symbol": "other-symbol"}}, "u2"),
        *[record("WIRE", {"zIndex": 1}, f"w{i}") for i in (1, 2, 3)],
        *[record("LINE", {"lineGroup": f"w{i}", "startX": x1, "startY": 0, "endX": x2, "endY": 0}, f"l{i}")
          for i, (x1, x2) in enumerate([(0, 10), (10, 25), (25, 40), (0, -10)], 1)],
        record("ATTR", {"parentId": "w2", "key": "NET", "value": "BOUNDARY"}, "label"),
    ]))
    sliced = build_schematic_slice([source], {"U1"}, "Boundary")
    assert sliced.section_doc_keys({"BLOB", "SYMBOL"}) == {("BLOB", "BLOB"), ("SYMBOL", "selected-symbol")}
    page = _active(sliced, "SCH_PAGE")
    assert _components(page).keys() == {"U1"}
    assert {r.id for r in page if r.kind in {"WIRE", "LINE"}} == {"w1", "w2", "l1", "l2"}
    assert any(r.id == "label" and r.payload["value"] == "BOUNDARY" for r in page)


def test_pin_transform_against_real_wire_endpoints(live_packs):
    sheet, = resolve_project_files(REFERENCE)["sheet_paths"]
    stream = RecordStream.load(sheet)
    records = _active(stream, "SCH_PAGE")
    components = _components(records)
    symbols = _library(stream, "SYMBOL")
    active_wires = {r.id for r in records if r.kind == "WIRE"}
    endpoints = {(r.payload[x], r.payload[y]) for r in records
                 if r.kind == "LINE" and r.payload.get("lineGroup") in active_wires
                 for x, y in (("startX", "startY"), ("endX", "endY"))}
    for ref, want in (("U1", {"1": (155, 1135), "14": (285, 1135)}),
                      ("C2", {"1": (325, 1065), "2": (325, 1025)}),
                      ("U9", {"5": (1390, 535), "6": (1390, 545)})):
        comp, attrs = components[ref]
        pins = dict(schematic_pins(comp, symbols[attrs["Symbol"]][1]))
        for number, point in want.items():
            assert pins[number] == point
            assert point in endpoints
    streams = [stream]
    with_power = build_schematic_slice(streams, {"U1", "C1", "C2"}, "Sensor")
    without_power = build_schematic_slice(streams, {"U1", "C1", "C2"}, "Sensor", include_power_symbols=False)
    assert any(r.payload.get("key") == "Global Net Name" for r in _active(with_power, "SCH_PAGE"))
    assert all(r.payload.get("key") != "Global Net Name" for r in _active(without_power, "SCH_PAGE"))


def test_all_live_slices_validate(live_packs, validator):
    assert len(live_packs) >= 10
    refs = set()
    for pack in live_packs:
        manifest, _ = _read_pack(pack)
        refs.update(manifest.members)
        page = _active(RecordStream.load(pack / "slice.esch2"), "SCH_PAGE")
        assert set(_components(page)) == set(manifest.members)
        labels = {r.payload.get("value") for r in page if r.kind == "ATTR" and r.payload.get("key") == "NET"}
        assert set(manifest.internal_nets) <= labels
        report = validator.validate_file(pack / "slice.esch2", lenient=True, max_problems=2000)
        assert report["summary"]["error"] == 0, report["problems"]
    assert len(refs) == 61


def _check_validation(validator, sch, pcb, schematic_errors=0):
    for path, count in ((pcb, 0), (sch, schematic_errors)):
        report = validator.validate_file(path, lenient=True, max_problems=2000)
        assert report["summary"]["error"] == count, report["problems"]
        issues = Counter(p["code"] for p in report["problems"] if p["severity"] == "error")
        assert issues == ({"LINE_GROUP_DANGLING": count} if count else {})


def test_install_same_pack_twice_in_clean_project(live_packs, validator, tmp_path):
    pack = next(p for p in live_packs if p.name.startswith("usb-uart-"))
    manifest, layout = _read_pack(pack)
    index, sch_path, pcb_path = _clean_target(tmp_path / "target")
    constraints_path = tmp_path / "target" / "contracts" / "installed.json"
    first = install_pack(index, pack, anchor_mm=(15, 20), constraints_path=constraints_path)
    second = install_pack(index, pack, mode="elastic", net_map={"GND": "AGND"}, constraints_path=constraints_path)
    assert first.instance_id == manifest.pack_id and second.instance_id == manifest.pack_id + "#2"
    assert first.designator_map == {ref: ref for ref in manifest.members}
    assert set(first.designator_map.values()).isdisjoint(second.designator_map.values())
    assert first.added_library_sections > 0 and second.added_library_sections == 0
    assert all(r.inserted_sch_components == r.inserted_pcb_components == len(manifest.members) for r in (first, second))
    board = load_board(index)
    pcb_by_ref = {comp.designator: comp for comp in board.components}
    assert len(pcb_by_ref) == 2 * len(manifest.members)
    assert len(board.diff_pairs) == 2
    sch, pcb = RecordStream.load(sch_path), RecordStream.load(pcb_path)
    assert sch.records[-1].raw_line.endswith('"zIndex": 1}')
    assert pcb.records[-1].raw_line.endswith('"use": true}')
    sch_page, pcb_page = _active(sch, "SCH_PAGE"), _active(pcb, "PCB")
    element_ids = [r.id for r in sch_page if r.kind in {"COMPONENT", "WIRE", "LINE", "ATTR"}]
    element_ids += [r.id for r in pcb_page if r.kind == "COMPONENT"]
    assert len(element_ids) == len(set(element_ids))
    assert all(re.fullmatch("[0-9a-f]{16}", value) for value in element_ids)
    sch_uids = {ref: attrs["Unique ID"] for ref, (_, attrs) in _components(sch_page).items()}
    pcb_uids = {ref: attrs["Unique ID"] for ref, (_, attrs) in _components(pcb_page).items()}
    assert sch_uids == pcb_uids
    assert len(set(sch_uids.values())) == len(sch_uids)
    assert all(re.fullmatch("cpco_[0-9a-f]{8}", value) for value in sch_uids.values())
    labels = {r.payload.get("value") for r in sch_page if r.kind == "ATTR" and r.payload.get("key") in {"NET", "Global Net Name"}}
    for net in manifest.internal_nets:
        assert net not in labels
        assert first.net_map[net] != second.net_map[net]
        assert {first.net_map[net], second.net_map[net]} <= labels
    assert {"GND", "AGND"} <= labels
    for report in (first, second):
        anchor = pcb_by_ref[report.designator_map[layout.anchor_ref]]
        for template in layout.components:
            comp = pcb_by_ref[report.designator_map[template.designator]]
            assert (comp.x_mm - anchor.x_mm, comp.y_mm - anchor.y_mm) == pytest.approx((template.dx_mm, template.dy_mm))
            assert (comp.angle_deg - anchor.angle_deg) % 360 == pytest.approx(template.d_angle_deg)
            assert {p.pad_id: p.net for p in comp.pads} == {p.pad_id: report.net_map.get(p.net, p.net) for p in template.pads}
    assert (pcb_by_ref[layout.anchor_ref].x_mm, pcb_by_ref[layout.anchor_ref].y_mm) == pytest.approx((15, 20))
    merged = ConstraintContract.model_validate_json(constraints_path.read_text(encoding="utf-8"))
    assert merged.preserve_schematic_pins
    assert [(g.pack_id, g.mode) for g in merged.module_groups] == [(first.instance_id, "rigid"), (second.instance_id, "elastic")]
    assert {p.name for p in merged.diff_pairs} == {p.name for p in board.diff_pairs}
    assert {lock.comp_ref for lock in merged.spatial_locks} >= {first.designator_map["USB1"], second.designator_map["USB1"]}
    _check_validation(validator, sch_path, pcb_path)


def test_install_into_legacy_sheet_preserves_existing_records(live_packs, validator, tmp_path):
    target = tmp_path / "IMU"
    shutil.copytree(REFERENCE.parent, target)
    index = target / REFERENCE.name
    files = resolve_project_files(index)
    originals = {p: RecordStream.load(p) for p in [*files["sheet_paths"], files["pcb_path"]]}
    pack = next(p for p in live_packs if p.name.endswith("-u2.hwpack"))
    report = install_pack(index, pack)
    assert {"$1N19", "$1N34"} <= report.net_map.keys()
    assert all(old != report.net_map[old] for old in ("$1N19", "$1N34"))
    for path, before in originals.items():
        after = RecordStream.load(path)
        assert after.records[-1].raw_line == before.records[-1].raw_line
        assert Counter(r.raw_line for r in before.records) <= Counter(r.raw_line for r in after.records)
    _check_validation(validator, report.sch_file, report.pcb_file, schematic_errors=136)


def test_selection_override_and_export(live_packs, tmp_path):
    board = load_board(REFERENCE)
    candidate = next(c for c in discover_modules(board) if c.pack_id.startswith("usb-uart-"))
    selection = PackSelectionSpec(project_name=board.project_name, modules=[PackSelectionItem(
        pack_id=candidate.pack_id, display_name="USB 串口", members=candidate.core_members, mode="elastic",
    )])
    selected = tmp_path / "selection.json"
    selected.write_text(selection.model_dump_json(), encoding="utf-8")
    out = tmp_path / "bundle"
    report = export_open_source_bundle(REFERENCE, out, selection=selected)
    pack, = list((out / "hwpacks").glob("*.hwpack"))
    manifest, _ = _read_pack(pack)
    assert manifest.members == sorted(candidate.core_members)
    assert (manifest.display_name, manifest.default_mode) == ("USB 串口", "elastic")
    entry, = report.exported_packs
    index = json.loads(Path(report.index_file).read_text(encoding="utf-8"))
    assert index["packs"] == [entry] and out / entry["path"] == pack
    assert (out / index["project_path"]).read_bytes() == REFERENCE.read_bytes()
    assert "OSHWHub" in Path(report.catalog_file).read_text(encoding="utf-8")
    assert Path(report.selector_html).is_file()
    payload = build_selector_payload(REFERENCE)
    assert len(payload["components"]) == 61
    assert {comp["module_id"] for comp in payload["components"]} == {module["pack_id"] for module in payload["modules"]}
