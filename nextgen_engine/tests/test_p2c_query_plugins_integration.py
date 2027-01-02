"""P2-C integration tests: 10-tool freeze, Q01/Q02/Q06/Q09 P2 physics plugins & KB."""

from __future__ import annotations

import pytest

from coopt_v2.kb import default_component_kb
from coopt_v2.plugins import AnalysisPlugin, PluginResult, default_registry
from coopt_v2.protocol import (
    BBox2D,
    BoardIRv2,
    ComponentV2,
    Contractv2,
    GeometryRegion,
    NetV2,
    PadV2,
    TrackV2,
    ViaV2,
)
from coopt_v2.query import (
    ALL_TOOL_NAMES,
    P1_TOOL_NAMES,
    P2_TOOL_NAMES,
    EngineeringQueryService,
    EngineeringSession,
    mcp_tool_schemas,
    openai_tool_schemas,
)

CONFIRMED_4L_STACKUP = {
    "stackup_name": "4L_FR4_TEST",
    "source": "fab_confirmed",
    "board_thickness_mm": 1.6,
    "layers": [
        {
            "layer_id": 1,
            "reference_layer_id": 2,
            "topology": "microstrip",
            "dielectric_thickness_mm": 0.2,
            "er": 4.4,
            "loss_tangent": 0.02,
            "copper_thickness_mm": 0.035,
        },
        {
            "layer_id": 2,
            "reference_layer_id": 1,
            "topology": "stripline",
            "dielectric_thickness_mm": 0.2,
            "er": 4.4,
            "loss_tangent": 0.02,
            "copper_thickness_mm": 0.035,
        },
    ],
}

SAMPLE_STEP_CUBE = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('test'),'2;1');
FILE_NAME('cube.step','2026-01-01',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1 = CARTESIAN_POINT('', (-2.0, -2.0, 0.0));
#2 = CARTESIAN_POINT('', (2.0, 2.0, 5.0));
ENDSEC;
END-ISO-10303-21;
"""


def _make_board() -> BoardIRv2:
    outline = GeometryRegion(
        region_id="outline_0",
        kind="board_outline",
        outer_ring_mm=[(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0), (0.0, 0.0)],
    )
    gnd_pour = GeometryRegion(
        region_id="pour_gnd",
        kind="copper_zone",
        net="GND",
        layer_ids=[2],
        outer_ring_mm=[(1.0, 1.0), (39.0, 1.0), (39.0, 29.0), (1.0, 29.0), (1.0, 1.0)],
    )
    u1 = ComponentV2(
        id="u1",
        designator="U1",
        package="QFN-16",
        value="REG",
        x_mm=10.0,
        y_mm=15.0,
        width_mm=4.0,
        height_mm=4.0,
        body_height_mm=1.2,
        layer="TOP",
        pads=[
            PadV2(pad_id="u1_1", pad_number="1", net="VCC_3V3", rel_x_mm=-1.5, rel_y_mm=0.0, width_mm=0.8, height_mm=0.8),
            PadV2(pad_id="u1_2", pad_number="2", net="GND", rel_x_mm=1.5, rel_y_mm=0.0, width_mm=0.8, height_mm=0.8),
            PadV2(pad_id="u1_3", pad_number="3", net="RF_OUT", rel_x_mm=0.0, rel_y_mm=1.5, width_mm=0.6, height_mm=0.6),
        ],
    )
    u2 = ComponentV2(
        id="u2",
        designator="U2",
        package="0603",
        value="100nF",
        x_mm=25.0,
        y_mm=15.0,
        width_mm=2.0,
        height_mm=1.2,
        layer="TOP",
        pads=[
            PadV2(pad_id="u2_1", pad_number="1", net="VCC_3V3", rel_x_mm=-0.8, rel_y_mm=0.0, width_mm=0.9, height_mm=0.9),
            PadV2(pad_id="u2_2", pad_number="2", net="RF_OUT", rel_x_mm=0.8, rel_y_mm=0.0, width_mm=0.9, height_mm=0.9),
        ],
    )
    tp1 = ComponentV2(
        id="tp1",
        designator="TP1",
        package="TP",
        value="TP",
        x_mm=32.0,
        y_mm=20.0,
        width_mm=1.2,
        height_mm=1.2,
        layer="BOTTOM",
        pads=[
            PadV2(pad_id="tp1_1", pad_number="1", net="VCC_3V3", rel_x_mm=0.0, rel_y_mm=0.0, width_mm=1.0, height_mm=1.0),
        ],
    )
    tracks = [
        TrackV2(id="t_pwr", net="VCC_3V3", layer_id=1, start_x_mm=8.5, start_y_mm=15.0, end_x_mm=24.2, end_y_mm=15.0, width_mm=0.5),
        TrackV2(id="t_rf", net="RF_OUT", layer_id=1, start_x_mm=10.0, start_y_mm=16.5, end_x_mm=25.8, end_y_mm=15.0, width_mm=0.35),
    ]
    vias = [
        ViaV2(id="v_gnd_1", net="GND", x_mm=11.5, y_mm=15.0, diameter_mm=0.6, drill_mm=0.3),
        ViaV2(id="v_gnd_2", net="GND", x_mm=15.0, y_mm=17.0, diameter_mm=0.6, drill_mm=0.3),
        ViaV2(id="v_gnd_3", net="GND", x_mm=20.0, y_mm=17.0, diameter_mm=0.6, drill_mm=0.3),
    ]
    return BoardIRv2(
        project_name="p2c_test",
        board_outline_bbox=BBox2D(min_x_mm=0.0, min_y_mm=0.0, max_x_mm=40.0, max_y_mm=30.0),
        active_copper_layers=[1, 2],
        components=[u1, u2, tp1],
        nets=[NetV2(name="VCC_3V3", net_type="power"), NetV2(name="GND", net_type="ground"), NetV2(name="RF_OUT")],
        tracks=tracks,
        vias=vias,
        geometry_regions=[outline, gnd_pour],
    )


def test_p2_strict_10_tool_freeze():
    assert len(P2_TOOL_NAMES) == 10
    assert P2_TOOL_NAMES == P1_TOOL_NAMES == ALL_TOOL_NAMES
    assert len(mcp_tool_schemas()) == 10
    assert len(openai_tool_schemas()) == 10


def test_q01_stackup_honesty_and_p2_capabilities():
    board = _make_board()
    # Unconfirmed stackup -> impedance_calculation_supported MUST be False
    s_unconfirmed = EngineeringSession.from_board(board)
    api_u = EngineeringQueryService(s_unconfirmed)
    r_u = api_u.inspect_board(sections=["stackup", "capabilities"])
    assert r_u.data["stackup"]["impedance_calculation_supported"] is False
    caps = r_u.data["capabilities"]
    for name in (
        "controlled_impedance", "thermal_physics", "STEP", "pdn_ir_drop",
        "rf_physics", "irregular_common_centroid", "test_access_dft", "component_kb",
    ):
        assert caps[name]["status"] == "SUPPORTED"
        assert caps[name]["phase"] == "P2"
        assert caps[name]["plugin_backed"] is True
    assert isinstance(caps["plugins"], list) and len(caps["plugins"]) >= 5

    # Confirmed stackup -> impedance_calculation_supported MUST be True
    contract = Contractv2(confirmed_stackup=CONFIRMED_4L_STACKUP)
    s_confirmed = EngineeringSession.from_board(board, contract)
    api_c = EngineeringQueryService(s_confirmed)
    r_c = api_c.inspect_board(sections=["stackup"])
    assert r_c.data["stackup"]["impedance_calculation_supported"] is True
    assert r_c.data["stackup"]["confirmed_stackup"]["stackup_name"] == "4L_FR4_TEST"


def test_q09_analyze_domain_p2_modes_and_external_plugin():
    board = _make_board()
    session = EngineeringSession.from_board(board)
    before_board = session.board.model_dump_json()
    before_contract = session.contract.model_dump_json()
    api = EngineeringQueryService(session)

    # 1. impedance: unconfirmed -> UNVERIFIED; confirmed -> MODEL_BASED_ESTIMATE
    r_imp_u = api.analyze_domain(mode="impedance", nets=["RF_OUT"])
    assert r_imp_u.evidence_level == "UNVERIFIED"
    assert r_imp_u.unknowns

    r_imp_c = api.analyze_domain(mode="impedance", nets=["RF_OUT"], confirmed_stackup=CONFIRMED_4L_STACKUP)
    assert r_imp_c.evidence_level == "MODEL_BASED_ESTIMATE"
    assert len(r_imp_c.data["items"]) >= 1
    assert r_imp_c.data["items"][0]["z0_ohm"] > 20.0

    # 2. pdn
    r_pdn = api.analyze_domain(
        mode="pdn",
        nets=["VCC_3V3"],
        source_ref="U1",
        sink_currents_a={"U2": 0.5},
        max_ir_drop_mv=100.0,
    )
    assert r_pdn.evidence_level == "MODEL_BASED_ESTIMATE"
    assert len(r_pdn.data["items"]) >= 1

    # 3. thermal: without power -> HEURISTIC_ESTIMATE; with power -> MODEL_BASED_ESTIMATE
    r_th_h = api.analyze_domain(mode="thermal", comp_refs=["U1"])
    assert r_th_h.evidence_level == "HEURISTIC_ESTIMATE"
    assert "missing_power_dissipation_for_thermal_network" in r_th_h.unknowns

    r_th_p = api.analyze_domain(
        mode="thermal",
        comp_refs=["U1"],
        power_w_by_ref={"U1": 1.0},
        ambient_temp_c=25.0,
    )
    assert r_th_p.evidence_level == "MODEL_BASED_ESTIMATE"
    assert "thermal_network" in r_th_p.data
    assert len(r_th_p.data["thermal_network"]["nodes"]) >= 1

    # 4. rf: without freq -> HEURISTIC_ESTIMATE; with freq + confirmed stackup -> MODEL_BASED_ESTIMATE
    r_rf_h = api.analyze_domain(mode="rf", comp_refs=["U1"])
    assert r_rf_h.evidence_level == "HEURISTIC_ESTIMATE"
    assert "missing_frequency_ghz_for_rf_physics" in r_rf_h.unknowns

    r_rf_p = api.analyze_domain(
        mode="rf",
        nets=["RF_OUT"],
        freq_ghz=2.4,
        confirmed_stackup=CONFIRMED_4L_STACKUP,
    )
    assert r_rf_p.evidence_level == "MODEL_BASED_ESTIMATE"
    assert "rf_physics" in r_rf_p.data
    assert len(r_rf_p.data["rf_physics"]["lines"]) >= 1

    # 5. assembly_3d: STEP collision vs clear
    r_3d_hit = api.analyze_domain(
        mode="assembly_3d",
        obstacles=[{
            "obstacle_id": "lid",
            "bbox": {"min_x_mm": 0.0, "min_y_mm": 0.0, "min_z_mm": 3.0, "max_x_mm": 40.0, "max_y_mm": 30.0, "max_z_mm": 4.0},
        }],
        component_models=[{"comp_ref": "U1", "step_text": SAMPLE_STEP_CUBE}],
    )
    assert r_3d_hit.evidence_level == "EXACT_GEOMETRY"
    assert r_3d_hit.data["passed"] is False

    r_3d_ok = api.analyze_domain(
        mode="assembly_3d",
        obstacles=[{
            "obstacle_id": "high_lid",
            "bbox": {"min_x_mm": 0.0, "min_y_mm": 0.0, "min_z_mm": 10.0, "max_x_mm": 40.0, "max_y_mm": 30.0, "max_z_mm": 12.0},
        }],
        component_models=[{"comp_ref": "U1", "step_text": SAMPLE_STEP_CUBE}],
    )
    assert r_3d_ok.evidence_level == "EXACT_GEOMETRY"
    assert r_3d_ok.data["passed"] is True

    # 6. dft
    r_dft = api.analyze_domain(mode="dft", nets=["VCC_3V3"], probe_side="BOTTOM")
    assert r_dft.evidence_level == "EXACT_GEOMETRY"
    assert len(r_dft.data["items"]) == 1
    assert r_dft.data["items"][0]["status"] == "SATISFIED"

    # 7. Custom EXTERNAL_SIMULATION plugin via plugin_name
    class _MockExtFieldSolver(AnalysisPlugin):
        @property
        def name(self) -> str:
            return "mock_ext_em_solver"

        @property
        def domain(self) -> str:
            return "impedance"

        @property
        def evidence_level(self):
            return "EXTERNAL_SIMULATION"

        def analyze(self, board, *, contract=None, placement=None, routing=None, **options):
            return PluginResult(
                plugin_name=self.name,
                domain=self.domain,
                evidence_level="EXTERNAL_SIMULATION",
                passed=True,
                assumptions=["External 3D BEM solver"],
                metrics={"solver": "mock_bem"},
                items=[{"net": "RF_OUT", "z0_ohm": 50.1}],
            )

    reg = default_registry()
    reg.register(_MockExtFieldSolver(), replace=True)
    try:
        r_ext = api.analyze_domain(mode="impedance", nets=["RF_OUT"], plugin_name="mock_ext_em_solver")
        assert r_ext.evidence_level == "EXTERNAL_SIMULATION"
        assert r_ext.data["plugin_name"] == "mock_ext_em_solver"
        assert r_ext.data["items"][0]["z0_ohm"] == pytest.approx(50.1)
    finally:
        reg.unregister("mock_ext_em_solver")

    # Read-only invariant across all P2 queries
    assert session.board.model_dump_json() == before_board
    assert session.contract.model_dump_json() == before_contract


def test_q02_component_kb_enrichment_preserves_native_facts():
    board = _make_board()
    kb = default_component_kb()
    session = EngineeringSession.from_board(board, component_kb=kb)
    api = EngineeringQueryService(session)

    res = api.query_components(refs=["U1", "U2"], sections=["bom"])
    assert res.status == "ok"
    by_ref = {row["designator"]: row["bom"] for row in res.data["components"]}
    assert "kb_enrichment" in by_ref["U1"]
    assert "kb_enrichment" in by_ref["U2"]
    u2_kb = by_ref["U2"]["kb_enrichment"]
    assert u2_kb["kb_version"]
    assert u2_kb["kb_digest"].startswith("sha256:")
    assert u2_kb["matched_by"] is not None
    # Board-native body_height_mm on U1 (1.2 mm) is never overwritten by KB
    u1_kb = by_ref["U1"]["kb_enrichment"]
    assert u1_kb["facts"]["body_height_mm"] == pytest.approx(1.2)
    assert u1_kb["provenance"]["body_height_mm"]["source"] == "board_native"


def test_q06_validate_intent_draft_supports_p2_primitives_and_stackup():
    board = _make_board()
    session = EngineeringSession.from_board(board)
    api = EngineeringQueryService(session)

    draft = {
        "schema_version": "2.1",
        "confirmed_stackup": CONFIRMED_4L_STACKUP,
        "intents": [
            {
                "kind": "impedance_target",
                "intent_id": "imp_rf",
                "mode": "single_ended",
                "net": "RF_OUT",
                "target_ohm": 50.0,
            },
            {
                "kind": "test_access",
                "intent_id": "dft_pwr",
                "target_nets": ["VCC_3V3"],
                "probe_side": "BOTTOM",
            },
            {
                "kind": "assembly_3d",
                "intent_id": "asm_lid",
                "board_thickness_mm": 1.6,
                "min_clearance_mm": 0.5,
                "obstacles": [
                    {
                        "obstacle_id": "lid",
                        "bbox": {"min_x_mm": 0.0, "min_y_mm": 0.0, "min_z_mm": 10.0, "max_x_mm": 40.0, "max_y_mm": 30.0, "max_z_mm": 12.0},
                    }
                ],
            },
        ],
    }
    r = api.validate_intent_draft(draft)
    assert r.status != "error"
    assert r.data["valid"] is True
    assert r.data["unsupported_items"] == []
