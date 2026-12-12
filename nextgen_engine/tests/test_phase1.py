import json
import shutil
import sys
from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon

from coopt_v2.adapters import load_board_v2, path_to_polygons_mm, resolve_contract_v2, writeback_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import (
    BoardIRv2, ComponentPoseV2, ComponentV2, Contractv2,
    DecouplingV2Constraint, DiffPairStageRef, DiffPairV2Constraint, EngineCapabilities, GeometryRegion,
    TypedEndpointRef,
    PadV2, PlacementEngineV2, PlacementPlanV2, PlacementRequestV2, RoutingResultV2,
    SubprocessEngineV2, TrackV2, ViaV2, assert_capabilities_compatible,
)
from cpco.eprj3.cli_bridge import LcedaCli
from cpco.eprj3.reader import resolve_project_files


ROOT = Path(__file__).resolve().parents[2]


def polygon(path):
    (shape,) = path_to_polygons_mm(path)
    return shape


def test_rect_paths_in_mils_and_rotated_about_top_left():
    sharp = polygon(["R", 0, 100, 200, 100])
    rotated = polygon(["R", 0, 100, 200, 100, 90])
    assert sharp.exact and rotated.exact
    assert sharp.polygon.bounds == pytest.approx((0, 0, 5.08, 2.54))
    assert rotated.polygon.bounds == pytest.approx((0, 2.54, 2.54, 7.62))
    assert rotated.polygon.exterior.is_ccw


def test_rounded_outline_circle_and_polygon_hole():
    rounded = polygon(["R", 0, 1417.3228, 1968.5039, 1417.3228, 0, 78.7402])
    assert rounded.polygon.bounds == pytest.approx((0, 0, 50, 36), abs=1e-5)
    assert not rounded.polygon.covers(Point(0.25, 0.25))
    assert rounded.polygon.area == pytest.approx(50 * 36 - (4 - 3.14159) * 4, abs=0.32)
    assert not rounded.exact and rounded.approximation_tol_mm == 0.02
    circle = polygon(["CIRCLE", 20, 20, 20])
    assert circle.polygon.bounds == pytest.approx((0, 0, 1.016, 1.016))
    assert circle.polygon.area == pytest.approx(0.508**2 * 3.14159, abs=0.06)
    ring = polygon([["M", 0, 0, "L", 100, 0, 100, 100, 0, 100], ["R", 20, 60, 40, 40]])
    assert ring.exact and len(ring.polygon.interiors) == 1
    assert not ring.polygon.covers(Point(1, 1))


def test_arc_closed_ring():
    semicircle = polygon(["M", 0, 0, "ARC", 180, 100, 0, "L", 0, 0])
    assert not semicircle.exact
    assert semicircle.polygon.bounds == pytest.approx((0, -1.27, 2.54, 0))
    complementary = polygon(["M", 0, 0, "CARC", -180, 100, 0, "L", 0, 0])
    assert complementary.polygon.bounds == pytest.approx((0, 0, 2.54, 1.27))


def pad(number, net="N", **kwargs):
    return PadV2(pad_number=str(number), pad_id=f"p{number}", net=net, width_mm=0.4, height_mm=0.4, **kwargs)


def comp(ref, x, y, *pads, **kwargs):
    return ComponentV2(id=ref.lower(), designator=ref, x_mm=x, y_mm=y, pads=list(pads), **kwargs)


def track(ref, a, b, net="N", layer=1, **kwargs):
    return TrackV2(id=ref, net=net, layer_id=layer, width_mm=0.2,
                   start_x_mm=a[0], start_y_mm=a[1], end_x_mm=b[0], end_y_mm=b[1], **kwargs)


def outline(points):
    return GeometryRegion(region_id="outline", kind="board_outline", outer_ring_mm=points)


def test_courtyard_fallback_covers_rotated_pad_bounds():
    c = comp("U1", 0, 0, PadV2(pad_number="1", width_mm=2, height_mm=1, angle_deg=90))
    assert c.courtyard_source == "pad_envelope"
    assert Polygon(c.courtyard_polygon_mm).bounds == pytest.approx((-0.75, -1.25, 0.75, 1.25))


def test_resolves_unique_diff_endpoints_and_preserves_ambiguity():
    board = BoardIRv2(project_name="diff", components=[
        comp("USB1", 0, 0, pad(1, "DP"), pad(2, "DM")),
        comp("D1", 1, 0, pad(1, "DP"), pad(2, "DP"), pad(3, "DM")),
        comp("U9", 2, 0, pad(1, "DP"), pad(2, "DM")),
    ])
    contract, warnings = resolve_contract_v2(board, Contractv2(diff_pairs=[DiffPairV2Constraint(
        name="USB", positive_net="DP", negative_net="DM", flow_chain=["USB1", "D1", "U9"],
    )]))
    pair = contract.diff_pairs[0]
    assert len(pair.stages) == 3
    assert [(e.designator, e.pad_number) for e in pair.endpoint_refs if e.net == "DP"] == [("USB1", "1"), ("U9", "1")]
    assert any("D1" in warning and "DP" in warning and "1" in warning and "2" in warning for warning in warnings)


def test_diff_pair_chain_checks_stage_order_in_contract_and_copper():
    components = [comp(ref, x, 1, pad(1, "DP"), pad(2, "DM", rel_y_mm=1))
                  for ref, x in (("A", 1), ("B", 2), ("C", 3))]
    board = BoardIRv2(components=components, tracks=[
        track("positive", (1, 1), (3, 1), "DP"), track("negative", (1, 2), (3, 2), "DM"),
    ])

    def stage(ref):
        return DiffPairStageRef(comp_id=ref.lower(), designator=ref, endpoint_refs=[
            TypedEndpointRef(comp_id=ref.lower(), designator=ref, pad_number=number, net=net,
                             role=f"diff_{polarity}_{direction}")
            for number, net, polarity in (("1", "DP", "pos"), ("2", "DM", "neg"))
            for direction in ("in", "out")
        ])

    pair = DiffPairV2Constraint(name="pair", positive_net="DP", negative_net="DM", flow_chain=["A", "B", "C"],
                                stages=[stage(ref) for ref in ("A", "B", "C")])
    contract = Contractv2(diff_pairs=[pair])
    assert audit_board_v2(board, contract=contract).diff_pair_reports[0].flow_chain_pass
    wrong_physical_order = pair.model_copy(update={"flow_chain": ["A", "C", "B"],
                                                   "stages": [stage(ref) for ref in ("A", "C", "B")]})
    assert not audit_board_v2(board, contract=Contractv2(diff_pairs=[wrong_physical_order])).diff_pair_reports[0].flow_chain_pass
    wrong_contract_order = pair.model_copy(update={"stages": list(reversed(pair.stages))})
    with pytest.raises(ValueError, match="flow_chain"):
        resolve_contract_v2(board, Contractv2(diff_pairs=[wrong_contract_order]))


def test_audit_catches_overlap_concave_escape_and_copper_short():
    board = BoardIRv2(project_name="concave", geometry_regions=[outline([
        (0, 0), (10, 0), (10, 10), (6, 10), (6, 4), (4, 4), (4, 10), (0, 10),
    ])], components=[comp("A", 1, 1), comp("B", 1.1, 1), comp("C", 5, 5)], tracks=[
        track("track-n", (1, 2), (3, 2)), track("track-m", (2, 1), (2, 3), "M"),
    ])
    report = audit_board_v2(board)
    assert report.overlap_pairs == [("a", "b")]
    assert report.out_of_board_comps == ["c"]
    assert len(report.copper_clearance_violations) == 1
    assert report.copper_clearance_violations[0]["short"]
    clean = report.model_copy(update={"copper_clearance_violations": [], "total_track_length_mm": 10000})
    assert clean.lexicographic_key() < report.lexicographic_key()


def test_audit_rounded_corner_escape():
    rounded = polygon(["R", 0, 1417.3228, 1968.5039, 1417.3228, 0, 78.7402]).polygon
    board = BoardIRv2(project_name="rounded", geometry_regions=[outline(list(rounded.exterior.coords))],
                      components=[comp("A", 0.30, 0.30)])
    assert audit_board_v2(board).out_of_board_comps == ["a"]


def test_shared_bus_reports_one_missing_endpoint_and_layer_bridge():
    board = BoardIRv2(project_name="bus", components=[
        comp("A", 1, 1, pad(1)), comp("B", 3, 1, pad(1)),
        comp("C", 5, 1, pad(1, layer_id=2), layer="BOTTOM", layer_id=2), comp("D", 7, 1, pad(1)),
    ], tracks=[track("top", (1, 1), (3, 1)), track("bottom", (3, 1), (5, 1), layer=2)],
       vias=[ViaV2(id="via", net="N", x_mm=3, y_mm=1, drill_mm=0.3, diameter_mm=0.6)])
    report = audit_board_v2(board)
    assert (report.connected_endpoints, report.total_endpoints) == (3, 4)
    assert report.unconnected_endpoints == ["D.1"]
    assert report.net_routed_ratio == 0


def test_abutting_through_hole_and_smd_pads_on_opposite_sides_can_short():
    board = BoardIRv2(components=[
        comp("A", 1, 1, pad(1, "N", layer_id=12, is_through_hole=True)),
        comp("B", 1, 1, pad(1, "M", layer_id=2), layer="BOTTOM", layer_id=2),
    ])
    report = audit_board_v2(board)
    assert report.overlap_pairs == []
    (short,) = report.copper_clearance_violations
    assert short["short"] and short["layer_id"] == 2


def test_decoupling_nearest_pin_and_routed_length_at_mid_track_contact():
    board = BoardIRv2(project_name="decoupling", components=[
        comp("C1", 1, 1, pad(1, "VDD")), comp("U1", 2, 1, pad(1, "VDD"), pad(2, "VDD", rel_y_mm=5)),
    ], tracks=[track("out", (1, 0), (1, 4), "VDD"), track("cross", (1, 4), (2, 4), "VDD"),
               track("return", (2, 4), (2, 1), "VDD")])
    contract, warnings = resolve_contract_v2(board, Contractv2(decoupling=[DecouplingV2Constraint(
        cap_ref="C1", target_ic="U1", power_net="VDD", max_dist_mm=2,
    )]))
    assert contract.decoupling[0].target_endpoint.pad_number == "1"
    assert any("multiple" in warning for warning in warnings)
    item = audit_board_v2(board, contract=contract).decoupling_reports[0]
    assert item.pad_geom_dist_mm == pytest.approx(1)
    assert item.routed_path_len_mm == pytest.approx(7)
    assert item.geom_pass and not item.routed_pass


def test_pin_identity_and_locked_copper_can_be_compared_with_baseline():
    board = BoardIRv2(project_name="pins", components=[comp("A", 1, 1, pad(1))],
                      tracks=[track("locked", (1, 1), (2, 1), locked=True)])
    changed = board.model_copy(deep=True)
    changed.components[0].pads[0].net = "M"
    report = audit_board_v2(changed, routing=RoutingResultV2(), baseline_board=board)
    assert not report.pin_net_invariant
    assert report.locked_copper_violations == ["locked"]
    with pytest.raises(ValueError):
        Contractv2(preserve_schematic_pins=False)


class PythonPlacer(PlacementEngineV2):
    def describe(self):
        return EngineCapabilities(engine_name="python", engine_version="0.1", role="placement",
                                  supports_polygon_regions=True, supports_typed_endpoints=True)

    def place(self, request):
        return PlacementPlanV2(engine_name="python")


def test_capability_negotiation_rejects_missing_polygon_and_typed_endpoint_support():
    board = BoardIRv2(project_name="capabilities", geometry_regions=[outline([(0, 0), (1, 0), (0, 1)])])
    contract = Contractv2()
    capabilities = PythonPlacer().describe()
    assert_capabilities_compatible(capabilities, board, contract)
    with pytest.raises(ValueError, match="supports_polygon_regions"):
        assert_capabilities_compatible(capabilities.model_copy(update={"supports_polygon_regions": False}), board, contract)


@pytest.mark.parametrize("file_exchange", [False, True])
def test_subprocess_utf8_and_describe(file_exchange, tmp_path):
    script = tmp_path / "engine.py"
    script.write_text('''import json, sys
from pathlib import Path
if sys.argv[1:] == ["--describe"]:
    print(json.dumps(dict(engine_name="引擎", engine_version="0.1", role="placement"), ensure_ascii=False))
else:
    data = Path(sys.argv[2]).read_text(encoding="utf-8") if len(sys.argv) > 1 else sys.stdin.read()
    response = json.dumps(dict(engine_name=json.loads(data)["board"]["project_name"]), ensure_ascii=False)
    if len(sys.argv) > 1:
        Path(sys.argv[4]).write_text(response, encoding="utf-8")
    else:
        print(response)
''', encoding="utf-8")
    arguments = ["--input", "{input}", "--output", "{output}"] if file_exchange else []
    engine = SubprocessEngineV2([sys.executable, str(script), *arguments])
    assert engine.describe().engine_name == "引擎"
    request = PlacementRequestV2(board=BoardIRv2(project_name="板卡"), contract=Contractv2())
    assert engine.place(request).engine_name == "板卡"


def test_rust_describe(tmp_path):
    cargo = shutil.which("cargo")
    if not cargo:
        pytest.skip("cargo is unavailable")
    manifest = ROOT / "nextgen_engine/rust/coopt-router-rs/Cargo.toml"
    binary = [cargo, "run", "--quiet", "--offline", "--manifest-path", str(manifest),
              "--target-dir", str(tmp_path / "target"), "--"]
    described = SubprocessEngineV2(binary).describe()
    assert described.engine_name == "coopt-router-rs"
    assert described.protocol_version == "2.0" and described.role == "routing"
    board = BoardIRv2(project_name="board", geometry_regions=[outline([(0, 0), (1, 0), (0, 1)])])
    assert_capabilities_compatible(described, board, Contractv2())
    legacy = described.model_copy(update={"supports_polygon_regions": False})
    with pytest.raises(ValueError, match="supports_polygon_regions"):
        assert_capabilities_compatible(legacy, board, Contractv2())


@pytest.mark.parametrize("name,count,layers", [
    ("BoardA_USB_Power", 12, [1, 2]), ("BoardB_MCU_Base", 11, [1, 2]),
    ("BoardC_IMU_4L", 61, [1, 15, 16, 2]),
])
def test_real_boards_and_round_trip(name, count, layers, tmp_path):
    project = ROOT / "benchmarks/boards" / name / f"{name}.eprj3"
    baseline = load_board_v2(project)
    assert len(baseline.components) == count
    assert baseline.active_copper_layers == layers
    contract, _ = resolve_contract_v2(baseline)
    report = audit_board_v2(baseline, contract=contract)
    assert report.pin_net_invariant and report.total_endpoints > 0
    if len(layers) == 4:
        assert report.connected_endpoints == report.total_endpoints == 244
        assert report.unconnected_endpoints == []
        assert baseline.plane_layer_nets[15] == "GND"
    source = resolve_project_files(project)["pcb_path"]
    output = tmp_path / "roundtrip.epcb2"
    writeback_v2(source, PlacementPlanV2.from_board(baseline), RoutingResultV2.from_board(baseline), output)
    assert output.read_bytes() == source.read_bytes()
    assert audit_board_v2(load_board_v2(output), baseline_board=baseline).pin_net_invariant
    validator = LcedaCli()
    if validator.executable:
        assert validator.validate_file(output, lenient=True)["summary"]["error"] == 0


def test_writeback_applies_pose_and_preserves_pin_map(tmp_path):
    name = "BoardA_USB_Power"
    source = ROOT / "benchmarks/boards" / name / "pcb/PCB1.epcb2"
    board = load_board_v2(source)
    component = next(c for c in board.components if not c.locked)
    pose = ComponentPoseV2.from_component(component).model_copy(update={"x_mm": component.x_mm + 0.25})
    output = tmp_path / "moved.epcb2"
    writeback_v2(source, PlacementPlanV2(poses=[pose]), RoutingResultV2.from_board(board), output)
    moved = load_board_v2(output)
    assert next(c.x_mm for c in moved.components if c.id == component.id) == pytest.approx(pose.x_mm)
    assert audit_board_v2(moved, baseline_board=board).pin_net_invariant
    validator = LcedaCli()
    if validator.executable:
        assert validator.validate_file(output, lenient=True)["summary"]["error"] == 0


def pcb_stream(tmp_path, records):
    source = tmp_path / "input.epcb2"
    text = ['{"type":"DOCHEAD"}||{"docType":"PCB","uuid":"pcb"}|']
    for ticket, (kind, ref, data) in enumerate(records, 1):
        header = json.dumps(dict(type=kind, id=ref, ticket=ticket))
        text.append(f"{header}||{json.dumps(data)}|")
    source.write_text("\n".join(text) + "\n", encoding="utf-8")
    return source


def test_nested_outline_contours_keep_inner_board_islands(tmp_path):
    source = pcb_stream(tmp_path, [
        ("POLY", "outer", dict(layerId=11, path=["R", 0, 1000, 1000, 1000])),
        ("POLY", "cutout", dict(layerId=11, path=["R", 100, 900, 800, 800])),
        ("POLY", "island", dict(layerId=11, path=["R", 400, 600, 200, 200])),
    ])
    board = load_board_v2(source)
    board.components = [comp("ON_ISLAND", 12, 12), comp("IN_CUTOUT", 6, 6)]
    assert audit_board_v2(board).out_of_board_comps == ["in_cutout"]


def test_writeback_changes_via_span_and_preserves_unrelated_records(tmp_path):
    source = pcb_stream(tmp_path, [
        ("VIA", "v", dict(centerX=100, centerY=100, netName="N", holeDiameter=10, viaDiameter=20,
                          layerIds=[1], startLayerId=1, endLayerId=1)),
        ("LINE", "unused", dict(layerId=1, startX=100, startY=100, endX=125, endY=125, width=10)),
        ("META", "unused", dict(title="Keep original metadata")),
    ])
    board = load_board_v2(source)
    assert board.vias[0].layer_ids == [1]
    full_span = board.vias[0].model_copy(update={"layer_ids": []})
    output = tmp_path / "via.epcb2"
    writeback_v2(source, PlacementPlanV2(), RoutingResultV2(vias=[full_span]), output)
    written = load_board_v2(output)
    assert written.vias[0].layer_ids in ([], [1, 2])
    assert written.tracks == []
    assert "Keep original metadata" in output.read_text(encoding="utf-8")


def test_changed_route_invalidates_referenced_unlocked_teardrop(tmp_path):
    source = pcb_stream(tmp_path, [
        ("LINE", "line", dict(layerId=1, netName="N", startX=100, startY=100, endX=125, endY=100, width=10)),
        ("TEARDROP", "drop", dict(layerId=1, netName="N", path=["R", 100, 101, 5, 5], refs=["line"])),
    ])
    board = load_board_v2(source)
    assert [r.region_id for r in board.geometry_regions if r.kind == "copper_zone"] == ["drop"]
    route = board.tracks[0].model_copy(update={"end_x_mm": 4.0})
    output = tmp_path / "changed.epcb2"
    writeback_v2(source, PlacementPlanV2(), RoutingResultV2(tracks=[route]), output)
    updated = load_board_v2(output)
    assert updated.tracks[0].end_x_mm == pytest.approx(4.0)
    assert updated.geometry_regions == []
