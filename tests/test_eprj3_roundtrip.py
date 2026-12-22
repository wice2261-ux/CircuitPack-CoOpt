import json
import shutil
from pathlib import Path

import pytest

from cpco.eprj3 import (
    LcedaCli, RecordStream, apply_placement_to_epcb2, apply_routing_to_epcb2,
    load_board,
)
from cpco.spi import ComponentPose, PlacementPlan, RoutingResult


REFERENCE = Path(__file__).resolve().parents[1] / "work_temp/cli-probe/imu_out/IMU/IMU.eprj3"


def record(kind, payload, record_id=None, ticket=1):
    header = {"type": kind, "ticket": ticket}
    if record_id is not None:
        header["id"] = json.dumps(record_id) if isinstance(record_id, list) else record_id
    return f"{json.dumps(header)}||{json.dumps(payload, ensure_ascii=False) if payload is not None else ''}|"


@pytest.fixture
def synthetic_project(tmp_path):
    board = tmp_path / "pcb" / "Test.epcb2"
    sheet = tmp_path / "sch" / "Main" / "Page.esch2"
    board.parent.mkdir()
    sheet.parent.mkdir(parents=True)
    index = tmp_path / "Demo.eprj3"
    index.write_text(json.dumps({"name": "Demo", "format": "folder", "profile": {
        "pcbs": {"pcb": {"title": "Test", "board": "b1"}},
        "schematics": {"sch": {"name": "Main", "board": "b1"}},
        "sheets": {"page": {"title": "Page", "schematic_uuid": "sch"}},
    }}), encoding="utf-8")
    lines = [
        record("DOCHEAD", {"docType": "SYMBOL", "uuid": "sym"}),
        '{ "type" : "FUTURE", "id": "id||1" }||{ "description": "中文 || |" }|',
        record("COMPONENT", {"x": 999}, "u"),
        record("DOCHEAD", {"docType": "FOOTPRINT", "uuid": "foot"}),
        record("META", {"title": "SOT-23"}, "META"),
        record("PAD", {"num": "1", "centerX": -10, "centerY": 20, "layerId": 1,
                       "defaultPad": {"width": 30, "height": 40, "padType": "OVAL"}}, "p"),
        record("PAD", {"num": "2", "centerX": 10, "centerY": 20}, "p2"),
        record("POLY", {"layerId": 48, "path": ["R", -25, 30, 50, 60, 0, 0]}, "body"),
        record("DOCHEAD", {"docType": "DEVICE", "uuid": "dev"}),
        record("META", {"title": "Test device", "attributes": {"Value": "10k", "Footprint": "foot"}}, "META"),
        record("DOCHEAD", {"docType": "FONT", "uuid": "font"}),
        record("FONT", None, "empty"),
        "",
        record("DOCHEAD", {"docType": "PCB", "uuid": "pcb"}),
        record("LAYER", {"layerType": "TOP", "layerName": "Top"}, ["LAYER", 1]),
        record("LAYER", {"layerType": "BOTTOM", "layerName": "Bottom"}, ["LAYER", 2]),
        record("LAYER", {"layerType": "PLANE", "layerName": "Inner", "use": True}, ["LAYER", 15]),
        record("LAYER", {"layerType": "SIGNAL", "layerName": "Inner 2", "use": True}, ["LAYER", 16]),
        record("LAYER", {"layerType": "SIGNAL", "use": False}, ["LAYER", 17]),
        record("LAYER", {"layerType": "OUTLINE", "layerName": "Board Outline"}, ["LAYER", 10]),
        record("COMPONENT", {"layerId": 1, "x": 100, "y": 200, "angle": 0,
                             "attrs": {"DeviceName": '{"name":"Test device","uuid":"dev"}'}}, "u"),
        record("ATTR", {"parentId": "u", "key": "Designator", "value": "U1", "x": 110,
                        "y": 200, "angle": 0, "layerId": 3}, "label"),
        record("ATTR", {"parentId": "u", "key": "Footprint", "value": "foot", "x": None,
                        "y": None}, "footprint"),
        record("PAD_NET", {"padNet": "USB_DP"}, ["PAD_NET", "u", "1", "p"]),
        record("NET", {"differentialName": "USB"}, ["NET", "USB_DP"]),
        record("NET", {"differentialName": "USB"}, ["NET", "USB_DM"]),
        record("LINE", {"layerId": 10, "startX": 0, "startY": 0, "endX": 1000,
                        "endY": 500, "width": 10}, "outline"),
        record("LINE", {"layerId": 1, "startX": 100, "startY": 200, "endX": 150,
                        "endY": 200, "width": 10, "netName": "USB_DP", "vendorField": 42}, "track"),
        record("VIA", {"centerX": 150, "centerY": 200, "holeDiameter": 12,
                       "viaDiameter": 24, "netName": "USB_DP"}, "via"),
        record("REGION", {"prohibitType": ["COPPER"], "path": [["R", 10, 30, 20, 10, 0, 0]]}, "zone"),
        record("DOCHEAD", {"docType": "OTHER", "uuid": "other"}),
        record("FUTURE", {"fields": ["ok"]}, "unknown")[:-1],
    ]
    board.write_bytes(b"\xef\xbb\xbf" + "\r\n".join(lines).encode("utf-8"))
    sheet.write_text("\n".join([
        record("DOCHEAD", {"docType": "SCH_PAGE", "uuid": "page"}),
        record("COMPONENT", {"attrs": {"Encoded": '{"Designator":"U1"}'}}, "u"),
        record("WIRE", {"zIndex": 1}, "w"),
    ]), encoding="utf-8")
    (sheet.parent / "Main.ecfg").write_text("\n".join([
        record("DOCHEAD", {"docType": "SCH", "uuid": "sch"}),
        record("DIFFERENTIAL_PAIR", {"positiveNet": "USB_DP", "negativeNet": "USB_DM"},
               ["DIFFERENTIAL_PAIR", "USB", "High Speed"]),
    ]), encoding="utf-8")
    return index, board


def test_extract_folder_project(synthetic_project):
    index, pcb = synthetic_project
    board = load_board(index)
    assert board.project_name == "Demo"
    assert board.copper_layer_count == 4
    assert board.board_outline_bbox.max_x_mm == pytest.approx(25.4)
    assert board.schematic.designators == ["U1"]
    assert (board.schematic.sheet_count, board.schematic.component_count, board.schematic.wire_count) == (1, 1, 1)
    comp, = board.components
    assert (comp.designator, comp.package, comp.device_title, comp.value) == ("U1", "SOT-23", "Test device", "10k")
    assert (comp.x_mm, comp.y_mm) == pytest.approx((2.54, 5.08))
    assert comp.courtyard_bbox.min_x_mm == pytest.approx(-0.635)
    pad = next(p for p in comp.pads if p.pad_number == "1")
    assert (pad.pad_id, pad.shape, pad.net) == ("p", "OVAL", "USB_DP")
    assert (pad.rel_x_mm, pad.rel_y_mm, pad.width_mm, pad.height_mm) == pytest.approx((-0.254, 0.508, 0.762, 1.016))
    assert len(comp.pads) == 2
    assert next(n for n in board.nets if n.name == "USB_DP").pad_refs == ["U1.1"]
    pair, = board.diff_pairs
    assert (pair.positive_net, pair.negative_net, pair.group_name) == ("USB_DP", "USB_DM", "High Speed")
    assert load_board(pcb).diff_pairs[0].positive_net == "USB_DP"
    track, = board.tracks
    assert track.width_mm == pytest.approx(0.254)
    assert board.vias[0].drill_mm == pytest.approx(0.3048)
    assert board.keepouts[0].bbox.min_y_mm == pytest.approx(0.508)


def test_byte_identical_round_trip_and_pose_update(synthetic_project, tmp_path):
    _, pcb = synthetic_project
    stream = RecordStream.load(pcb)
    output = tmp_path / "saved.epcb2"
    stream.save(output)
    assert output.read_bytes() == pcb.read_bytes()
    apply_placement_to_epcb2(output, PlacementPlan(engine_name="test", poses=[
        ComponentPose(comp_id="u", x_mm=5.08, y_mm=7.62, angle_deg=90, layer="BOTTOM"),
    ]))
    after = RecordStream.load(output)
    by_id = {r.header.get("id"): r for r in after.records if r.doc_type == "PCB"}
    pose = by_id["u"].payload
    assert (pose["x"], pose["y"], pose["angle"], pose["layerId"]) == pytest.approx((200, 300, 90, 2))
    label = by_id["label"].payload
    assert (label["x"], label["y"], label["angle"], label["layerId"]) == pytest.approx((200, 310, 90, 4))
    for old, new in zip(stream.records, after.records, strict=True):
        if old.doc_type != "PCB" or old.header.get("id") not in {"u", "label"}:
            assert old.raw_line == new.raw_line


def test_routing_updates_and_inserts_preserve_other_records(synthetic_project, tmp_path):
    _, pcb = synthetic_project
    output = tmp_path / "routed.epcb2"
    stream = RecordStream.load(pcb)
    result = RoutingResult(engine_name="test", tracks=[{
        "id": "track", "net": "USB_DP", "layer_id": 1, "start_x_mm": 0, "start_y_mm": 0,
        "end_x_mm": 2.54, "end_y_mm": 5.08, "width_mm": 0.127,
    }], vias=[{
        "id": "f123a00000000000", "net": "USB_DP", "x_mm": 2.54, "y_mm": 5.08,
        "drill_mm": 0.254, "diameter_mm": 0.508,
    }])
    apply_routing_to_epcb2(stream, result)
    stream.save(output)
    board = load_board(output)
    assert sorted(v.id for v in board.vias) == ["f123a00000000000", "via"]
    assert board.tracks[0] == result.tracks[0]
    after = RecordStream.load(output)
    saved = {r.header.get("id"): r for r in after.records if r.doc_type == "PCB"}
    assert saved["track"].payload["vendorField"] == 42
    assert saved["track"].payload["width"] == pytest.approx(5)
    assert saved["f123a00000000000"].payload["viaDiameter"] == pytest.approx(20)
    assert after.records[-1].raw_line.endswith('{"fields": ["ok"]}')
    before_retry = output.read_bytes()
    apply_routing_to_epcb2(output, result)
    assert output.read_bytes() == before_retry


def test_insert_route_after_unterminated_lone_pcb_header(tmp_path):
    pcb = tmp_path / "empty.epcb2"
    original = record("DOCHEAD", {"docType": "PCB"})[:-1]
    pcb.write_bytes(original.encode("utf-8"))
    apply_routing_to_epcb2(pcb, RoutingResult(engine_name="test", vias=[{
        "id": "f123a00000000000", "net": "", "x_mm": 2.54, "y_mm": 5.08,
        "drill_mm": 0.254, "diameter_mm": 0.508,
    }]))
    assert pcb.read_bytes().startswith(original.encode("utf-8") + b"|\n")
    assert len(load_board(pcb).vias) == 1


@pytest.mark.parametrize(("kind", "payload", "record_id", "layer"), [
    ("LINE", {"layerId": 3}, "track", 1),
    ("LAYER", {"layerType": "SIGNAL", "use": False}, ["LAYER", 17], 17),
])
def test_routing_rejects_nonrouting_lines_and_inactive_layers(tmp_path, kind, payload, record_id, layer):
    pcb = tmp_path / "layers.epcb2"
    original = "\n".join([
        record("DOCHEAD", {"docType": "PCB"}),
        record(kind, payload, record_id),
    ]).encode("utf-8")
    pcb.write_bytes(original)
    routing = RoutingResult(engine_name="test", tracks=[{
        "id": "track", "net": "", "layer_id": layer, "start_x_mm": 0, "start_y_mm": 0,
        "end_x_mm": 2.54, "end_y_mm": 5.08, "width_mm": 0.127,
    }])
    with pytest.raises(ValueError):
        apply_routing_to_epcb2(pcb, routing)
    assert pcb.read_bytes() == original


def test_v2_bridge_excludes_disabled_inner_copper(tmp_path):
    from cpco.engines.coopt_v2_bridge import board_v1_to_v2

    pcb = tmp_path / "stack.epcb2"
    pcb.write_text("\n".join([
        record("DOCHEAD", {"docType": "PCB"}),
        *(record("LAYER", {"layerType": "SIGNAL", "use": lid != 15}, ["LAYER", lid])
          for lid in (1, 15, 16, 17, 2)),
    ]), encoding="utf-8")
    assert board_v1_to_v2(load_board(pcb)).active_copper_layers == [1, 16, 17, 2]


def test_bottom_pad_fallback_and_pair_with_one_annotated_net(tmp_path):
    pcb = tmp_path / "bottom.epcb2"
    lines = [
        record("DOCHEAD", {"docType": "PCB"}),
        record("COMPONENT", {"layerId": 2, "attrs": {"Designator": "J1"}}, "j"),
        record("PAD_NET", {"padNet": "USB_DP"}, ["PAD_NET", "j", "1", "p"]),
        record("NET", {"differentialName": "USB"}, ["NET", "USB_DP"]),
        record("NET", {}, ["NET", "USB_DM"]),
    ]
    pcb.write_bytes("\n".join(lines).encode("utf-8"))
    board = load_board(pcb)
    assert board.components[0].pads[0].layer_id == 2
    pair, = board.diff_pairs
    assert (pair.positive_net, pair.negative_net) == ("USB_DP", "USB_DM")


@pytest.mark.parametrize(("positive", "negative", "other_payload"), [
    ("CLK_A", "CLK_B", {"differentialName": "pair"}),
    ("USB_DM", "USB_DP", {"isPositiveNet": False}),
])
def test_pair_inference_uses_one_explicit_polarity(tmp_path, positive, negative, other_payload):
    pcb = tmp_path / "pair.epcb2"
    pcb.write_text("\n".join([
        record("DOCHEAD", {"docType": "PCB"}),
        record("NET", {"differentialName": "pair", "isPositiveNet": False}, ["NET", negative]),
        record("NET", other_payload, ["NET", positive]),
    ]), encoding="utf-8")
    pair, = load_board(pcb).diff_pairs
    assert (pair.positive_net, pair.negative_net) == (positive, negative)


def test_board_outline_includes_arc_extrema(tmp_path):
    pcb = tmp_path / "rounded.epcb2"
    pcb.write_text("\n".join([
        record("DOCHEAD", {"docType": "PCB"}),
        record("POLY", {"layerId": 11, "polyType": "BOARD_OUTLINE",
                        "path": [100, 0, "ARC", 180, -100, 0, "L", 100, 0]}, "outline"),
    ]), encoding="utf-8")
    box = load_board(pcb).board_outline_bbox
    assert box.min_x_mm == pytest.approx(-2.54)
    assert box.max_y_mm == pytest.approx(2.54)


@pytest.mark.skipif(not REFERENCE.is_file(), reason="local IMU reference project is unavailable")
def test_real_project_placement_validates(tmp_path):
    board = load_board(REFERENCE)
    assert len(board.components) == 61
    assert board.copper_layer_count == 4
    assert board.board_outline_bbox.max_x_mm == pytest.approx(50)
    designators = {component.designator for component in board.components}
    assert {"U1", "R1", "C1"} <= designators
    assert all(ref and "?" not in ref for ref in designators)
    assert {"USB_DP", "USB_DM"} <= {net.name for net in board.nets}
    assert board.schematic.sheet_count == 1
    assert "U1" in board.schematic.designators
    c1 = next(component for component in board.components if component.designator == "C1")
    assert c1.package == "C0603"
    assert all(p.width_mm > 0 for p in c1.pads)
    source = REFERENCE.parent / "pcb" / "PCB1.epcb2"
    copy = tmp_path / source.name
    RecordStream.load(source).save(copy)
    assert copy.read_bytes() == source.read_bytes()
    shutil.copyfile(source, copy)
    apply_placement_to_epcb2(copy, PlacementPlan(engine_name="test", poses=[
        ComponentPose(comp_id=c1.id, x_mm=c1.x_mm + 0.05, y_mm=c1.y_mm - 0.05,
                      angle_deg=c1.angle_deg + 5, layer=c1.layer),
    ]))
    moved = next(component for component in load_board(copy).components if component.id == c1.id)
    assert moved.x_mm == pytest.approx(c1.x_mm + 0.05)
    report = LcedaCli().validate_file(copy, lenient=True)
    assert report["summary"]["error"] == 0, report["problems"]


def test_replace_unlocked_routes_removes_history_and_teardrops():
    from cpco.ir import TrackSegment

    stream = RecordStream.parse("\n".join([
        record("DOCHEAD", {"docType": "PCB"}),
        record("LINE", {"layerId": 1}, "stale", 2),
        record("LINE", {"layerId": 1}, "stale", 3),
        record("LINE", {"layerId": 1, "locked": True}, "locked", 4),
        record("LINE", {"layerId": 1}, "updated", 5),
        record("LINE", {"layerId": 3}, "silk", 6),
        record("LINE", {"layerId": 10}, "outline", 7),
        record("VIA", {"locked": True}, "locked-via", 8),
        record("VIA", {}, "stale-via", 9),
        record("TEARDROP", {"refs": ["stale-via"]}, "drop", 10),
        record("TEARDROP", {"refs": ["locked"]}, "retain", 11),
        record("DOCHEAD", {"docType": "FOOTPRINT"}),
        record("LINE", {"layerId": 1}, "stale", 12),
    ]))
    result = RoutingResult(engine_name="test", tracks=[TrackSegment(
        id="updated", net="N", layer_id=1, start_x_mm=1, start_y_mm=1,
        end_x_mm=2, end_y_mm=1, width_mm=.2,
    )])
    apply_routing_to_epcb2(stream, result, replace_unlocked=True)
    assert {r.id for r in stream.records if r.doc_index == 0 and r.id} == {
        "locked", "locked-via", "updated", "silk", "outline", "retain",
    }
    assert any(r.doc_index == 1 and r.id == "stale" for r in stream.records)
