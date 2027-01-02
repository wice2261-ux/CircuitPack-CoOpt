"""Comprehensive unit tests for Batch P2-A physics analysis plugins."""

from __future__ import annotations

import math

import pytest

from coopt_v2.plugins import (
    AnalysisPlugin,
    Box3D,
    Component3DModel,
    ConfirmedLayerDielectric,
    ConfirmedStackupSpec,
    EnclosureObstacle3D,
    ImpedancePlugin,
    PdnPlugin,
    PluginRegistry,
    PluginResult,
    RfPlugin,
    Step3DPlugin,
    ThermalPlugin,
    copper_resistivity_ohm_mm,
    create_default_registry,
    default_registry,
    diff_impedance,
    extract_confirmed_stackup,
    guided_wavelength_mm,
    microstrip_z0,
    parse_step_bounds,
    solve_width_for_impedance,
    stripline_z0,
)
from coopt_v2.protocol import (
    BoardIRv2,
    ComponentPoseV2,
    ComponentV2,
    Contractv2,
    DiffPairV2Constraint,
    GeometryRegion,
    LayerPhysEntryV2,
    PadV2,
    PlacementPlanV2,
    RoutingResultV2,
    TrackV2,
    ViaV2,
)


def _fr4_4layer_stackup() -> ConfirmedStackupSpec:
    return ConfirmedStackupSpec(
        stackup_name="FR4_4L_TEST",
        board_thickness_mm=1.6,
        layers=[
            ConfirmedLayerDielectric(
                layer_id=1,
                reference_layer_id=2,
                topology="microstrip",
                dielectric_thickness_mm=0.2,
                copper_thickness_mm=0.035,
                er=4.4,
                loss_tangent=0.02,
            ),
            ConfirmedLayerDielectric(
                layer_id=3,
                reference_layer_id=2,
                topology="stripline",
                dielectric_thickness_mm=0.5,
                dielectric_thickness_upper_mm=0.2325,
                copper_thickness_mm=0.035,
                er=4.4,
                loss_tangent=0.02,
            ),
        ],
    )


def _simple_comp(
    comp_id: str,
    designator: str,
    x: float,
    y: float,
    *,
    w: float = 2.0,
    h: float = 2.0,
    layer: str = "TOP",
    angle_deg: float = 0.0,
    pads: list[PadV2] | None = None,
    body_height_mm: float | None = None,
) -> ComponentV2:
    hw, hh = w / 2.0, h / 2.0
    return ComponentV2(
        id=comp_id,
        designator=designator,
        x_mm=x,
        y_mm=y,
        layer=layer,
        angle_deg=angle_deg,
        courtyard_polygon_mm=[(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)],
        pads=pads or [],
        body_height_mm=body_height_mm,
    )


# ---------------------------------------------------------------------------
# 1. Registry tests
# ---------------------------------------------------------------------------

def test_default_registry_and_external_simulation_plugin():
    reg = create_default_registry()
    names = {p["name"] for p in reg.list_plugins()}
    assert names == {"impedance", "pdn", "thermal", "rf", "step3d"}
    assert reg.get("impedance") is not None
    assert len(reg.for_domain("assembly_3d")) == 1

    # Duplicate registration fails unless replace=True.
    with pytest.raises(ValueError, match="already registered"):
        reg.register(ImpedancePlugin())

    class FakeFieldSolver(AnalysisPlugin):
        @property
        def name(self) -> str:
            return "external_em_solver"

        @property
        def domain(self) -> str:
            return "rf"

        @property
        def evidence_level(self):
            return "EXTERNAL_SIMULATION"

        def analyze(self, board, *, contract=None, placement=None, routing=None, **options):
            return PluginResult(
                plugin_name=self.name,
                plugin_version="2.1",
                domain=self.domain,
                evidence_level="EXTERNAL_SIMULATION",
                passed=True,
                assumptions=["External 3D FEM solver result"],
                metrics={"s11_db": -22.5},
            )

    ext = FakeFieldSolver()
    reg.register(ext)
    rf_plugins = reg.for_domain("rf")
    assert {p.name for p in rf_plugins} == {"rf", "external_em_solver"}
    res = reg.get("external_em_solver").analyze(BoardIRv2())
    assert res.evidence_level == "EXTERNAL_SIMULATION"
    assert res.passed is True
    assert reg.unregister("external_em_solver") is ext
    assert reg.get("external_em_solver") is None

    # Module-level singleton also contains all 5 built-ins.
    shared = default_registry()
    assert {"impedance", "pdn", "thermal", "rf", "step3d"}.issubset(
        {p["name"] for p in shared.list_plugins()}
    )


# ---------------------------------------------------------------------------
# 2. ImpedancePlugin tests
# ---------------------------------------------------------------------------

def test_impedance_refuses_unconfirmed_and_solder_mask_only_stackup():
    # Case A: solder mask has er=3.3, no dielectric substrate (real board trap!).
    board_mask_only = BoardIRv2(
        layer_phys_raw=[
            LayerPhysEntryV2(layer_id=1, z_index=0, layer_role="copper", thickness_mm=0.035, confidence="confirmed"),
            LayerPhysEntryV2(layer_id=5, z_index=1, layer_role="solder_mask", thickness_mm=0.02, permittivity_raw=3.3, confidence="confirmed"),
            LayerPhysEntryV2(layer_id=2, z_index=2, layer_role="copper", thickness_mm=0.035, confidence="confirmed"),
        ]
    )
    spec, reasons = extract_confirmed_stackup(board_mask_only)
    assert spec is None
    assert any("solder_mask" in r for r in reasons)
    res = ImpedancePlugin().analyze(board_mask_only)
    assert res.evidence_level == "UNVERIFIED"
    assert res.passed is None

    # Case B: dielectric has er=0 and unverified confidence (like BoardC!).
    board_zero_er = BoardIRv2(
        layer_phys_raw=[
            LayerPhysEntryV2(layer_id=1, z_index=0, layer_role="copper", thickness_mm=0.035, confidence="raw_partial"),
            LayerPhysEntryV2(layer_id=9, z_index=1, layer_role="dielectric", thickness_mm=0.2, permittivity_raw=0.0, confidence="unverified"),
            LayerPhysEntryV2(layer_id=2, z_index=2, layer_role="copper", thickness_mm=0.035, confidence="raw_partial"),
        ]
    )
    res_b = ImpedancePlugin().analyze(board_zero_er)
    assert res_b.evidence_level == "UNVERIFIED"
    assert res_b.passed is None
    assert len(res_b.unknowns) >= 1


def test_impedance_equations_roundtrip_and_diff_pair_plugin():
    # Microstrip FR4 reference: er=4.4, h=0.2, t=0.035
    w_ms_50 = solve_width_for_impedance(50.0, 0.2, 0.035, 4.4, topology="microstrip")
    assert w_ms_50 is not None
    z0_ms, er_eff_ms, tpd_ms = microstrip_z0(w_ms_50, 0.2, 0.035, 4.4)
    assert abs(z0_ms - 50.0) <= 0.1
    assert 2.5 < er_eff_ms < 4.4
    assert 5.0 <= tpd_ms <= 8.0

    # Stripline FR4 reference: er=4.4, b=0.5, t=0.035
    w_sl_50 = solve_width_for_impedance(50.0, 0.5, 0.035, 4.4, topology="stripline")
    assert w_sl_50 is not None
    z0_sl, er_eff_sl, tpd_sl = stripline_z0(w_sl_50, 0.5, 0.035, 4.4)
    assert abs(z0_sl - 50.0) <= 0.1
    assert er_eff_sl == pytest.approx(4.4)
    assert 5.0 <= tpd_sl <= 8.0

    # Differential impedance monotonicity & bounds
    z_tight = diff_impedance(50.0, 0.10, 0.20, topology="microstrip")
    z_loose = diff_impedance(50.0, 0.50, 0.20, topology="microstrip")
    z_far = diff_impedance(50.0, 2.0, 0.20, topology="microstrip")
    assert 0 < z_tight < z_loose < z_far < 100.0
    assert z_far == pytest.approx(100.0, abs=0.05)

    # Solve differential USB 90 ohm width for gap=0.15 mm
    w_diff_90 = solve_width_for_impedance(
        90.0, 0.2, 0.035, 4.4, topology="microstrip", differential=True, gap_mm=0.15
    )
    assert w_diff_90 is not None
    center_pitch = w_diff_90 + 0.15

    board = BoardIRv2(active_copper_layers=[1, 2, 3, 4])
    contract = Contractv2(
        diff_pairs=[
            DiffPairV2Constraint(
                name="USB_D",
                positive_net="USB_DP",
                negative_net="USB_DN",
                width_mm=w_diff_90,
                gap_mm=0.15,
            )
        ]
    )
    routing = RoutingResultV2(
        tracks=[
            TrackV2(id="tp1", net="USB_DP", layer_id=1, start_x_mm=0.0, start_y_mm=0.0, end_x_mm=20.0, end_y_mm=0.0, width_mm=w_diff_90),
            TrackV2(id="tn1", net="USB_DN", layer_id=1, start_x_mm=0.0, start_y_mm=center_pitch, end_x_mm=20.5, end_y_mm=center_pitch, width_mm=w_diff_90),
        ]
    )
    res = ImpedancePlugin().analyze(
        board,
        contract=contract,
        routing=routing,
        confirmed_stackup=_fr4_4layer_stackup(),
        default_diff_target_ohm=90.0,
        tolerance_pct=5.0,
    )
    assert res.evidence_level == "MODEL_BASED_ESTIMATE"
    assert res.passed is True
    item = res.items[0]
    assert abs(item["z_diff_ohm"] - 90.0) <= 1.0
    assert item["gap_source"] == "routed_geometry"
    assert item["delay_skew_ps"] > 2.0  # 0.5 mm length mismatch * ~6 ps/mm ≈ 3 ps

    # Confirm native confirmed layer_phys_raw derives stackup automatically.
    board_confirmed = BoardIRv2(
        active_copper_layers=[1, 2],
        layer_phys_raw=[
            LayerPhysEntryV2(layer_id=1, z_index=0, layer_role="copper", thickness_mm=0.035, confidence="confirmed"),
            LayerPhysEntryV2(layer_id=9, z_index=1, layer_role="dielectric", thickness_mm=0.2, permittivity_raw=4.4, loss_tangent_raw=0.02, confidence="confirmed"),
            LayerPhysEntryV2(layer_id=2, z_index=2, layer_role="copper", thickness_mm=0.035, confidence="confirmed"),
        ],
    )
    derived, reasons = extract_confirmed_stackup(board_confirmed)
    assert derived is not None
    assert reasons == []
    assert derived.for_layer(1).topology == "microstrip"


# ---------------------------------------------------------------------------
# 3. PdnPlugin tests
# ---------------------------------------------------------------------------

def test_pdn_nodal_ir_drop_matches_ohms_law_and_detects_disconnected_sink():
    # Source U1 at (0,0), Sink U2 at (20,0) via 0.5mm-wide 1oz trace, Sink U3 at (40,0) disconnected!
    u1 = _simple_comp("u1", "U1", 0.0, 0.0, pads=[PadV2(pad_number="1", net="3V3", layer_id=1, width_mm=0.8, height_mm=0.8)])
    u2 = _simple_comp("u2", "U2", 20.0, 0.0, pads=[PadV2(pad_number="1", net="3V3", layer_id=1, width_mm=0.8, height_mm=0.8)])
    u3 = _simple_comp("u3", "U3", 40.0, 0.0, pads=[PadV2(pad_number="1", net="3V3", layer_id=1, width_mm=0.8, height_mm=0.8)])
    board = BoardIRv2(active_copper_layers=[1, 2], components=[u1, u2, u3])

    # Analytical single-branch trace drop at 25C, I = 1.0 A, L = 20 mm, w = 0.5 mm, t = 0.035 mm
    rho = copper_resistivity_ohm_mm(25.0)
    expected_r = rho * 20.0 / (0.5 * 0.035)
    expected_drop_mv = 1.0 * expected_r * 1000.0

    routing_ok = RoutingResultV2(
        tracks=[
            TrackV2(id="t1", net="3V3", layer_id=1, start_x_mm=0.0, start_y_mm=0.0, end_x_mm=20.0, end_y_mm=0.0, width_mm=0.5),
        ]
    )
    res_ok = PdnPlugin().analyze(
        board,
        routing=routing_ok,
        net="3V3",
        source_ref="U1",
        sink_currents_a={"U2": 1.0},
        ambient_temp_c=25.0,
        nominal_voltage_v=3.3,
        max_ir_drop_mv=50.0,
    )
    assert res_ok.evidence_level == "MODEL_BASED_ESTIMATE"
    assert res_ok.passed is True
    assert abs(res_ok.metrics["worst_ir_drop_mv"] - expected_drop_mv) / expected_drop_mv < 0.01
    assert "assumed_1oz_copper_0.035mm" in res_ok.assumptions

    # Add a via hop (L1->L2->L1) and verify via barrel adds positive resistance drop.
    routing_via = RoutingResultV2(
        tracks=[
            TrackV2(id="t1", net="3V3", layer_id=1, start_x_mm=0.0, start_y_mm=0.0, end_x_mm=10.0, end_y_mm=0.0, width_mm=0.5),
            TrackV2(id="t2", net="3V3", layer_id=2, start_x_mm=10.0, start_y_mm=0.0, end_x_mm=20.0, end_y_mm=0.0, width_mm=0.5),
        ],
        vias=[
            ViaV2(id="v1", net="3V3", x_mm=10.0, y_mm=0.0, drill_mm=0.3, diameter_mm=0.6, layer_ids=[1, 2]),
            ViaV2(id="v2", net="3V3", x_mm=20.0, y_mm=0.0, drill_mm=0.3, diameter_mm=0.6, layer_ids=[1, 2]),
        ],
    )
    res_via = PdnPlugin().analyze(
        board,
        routing=routing_via,
        net="3V3",
        source_ref="U1",
        sink_currents_a={"U2": 1.0},
        ambient_temp_c=25.0,
    )
    assert res_via.metrics["worst_ir_drop_mv"] > res_ok.metrics["worst_ir_drop_mv"]
    assert res_via.metrics["worst_via_current_a"] == pytest.approx(1.0, rel=1e-2)

    # Disconnected sink U3 reported honestly.
    res_disc = PdnPlugin().analyze(
        board,
        routing=routing_ok,
        net="3V3",
        source_ref="U1",
        sink_currents_a={"U2": 1.0, "U3": 0.5},
    )
    assert res_disc.passed is False
    assert any("disconnected_sink:3V3:U3" in u for u in res_disc.unknowns)
    assert res_disc.items[0]["disconnected_sinks"] == ["U3"]

    # Missing currents returns UNVERIFIED.
    res_unv = PdnPlugin().analyze(board, routing=routing_ok)
    assert res_unv.evidence_level == "UNVERIFIED"
    assert res_unv.passed is None


# ---------------------------------------------------------------------------
# 4. ThermalPlugin tests
# ---------------------------------------------------------------------------

def test_thermal_unverified_without_power_and_physics_trends():
    q1 = _simple_comp("q1", "Q1", 10.0, 10.0, w=4.0, h=4.0)
    u_sens = _simple_comp("s1", "U_SENS", 16.0, 10.0, w=3.0, h=3.0)
    board_base = BoardIRv2(active_copper_layers=[1, 2], components=[q1, u_sens])

    # Without power dissipation -> honest UNVERIFIED
    unv = ThermalPlugin().analyze(board_base)
    assert unv.evidence_level == "UNVERIFIED"
    assert unv.passed is None
    assert "missing_power_dissipation" in unv.unknowns

    # Baseline with 1.5 W on Q1, monitoring U_SENS
    base_res = ThermalPlugin().analyze(
        board_base,
        power_w_by_ref={"Q1": 1.5},
        comp_refs=["Q1", "U_SENS"],
        ambient_temp_c=25.0,
    )
    assert base_res.evidence_level == "MODEL_BASED_ESTIMATE"
    by_ref_base = {item["comp_ref"]: item for item in base_res.items}

    # Adding thermal vias + copper pour lowers Q1 junction temp.
    pour = GeometryRegion(
        region_id="cu_therm",
        kind="copper_zone",
        layer_ids=[1],
        outer_ring_mm=[(5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0)],
        net="GND",
    )
    board_cooled = board_base.model_copy(update={"geometry_regions": [pour]})
    vias = [
        ViaV2(id=f"tv{i}", net="GND", x_mm=9.0 + (i % 3) * 1.0, y_mm=9.0 + (i // 3) * 1.0, drill_mm=0.3, diameter_mm=0.6)
        for i in range(9)
    ]
    cooled_res = ThermalPlugin().analyze(
        board_cooled,
        routing=RoutingResultV2(vias=vias),
        power_w_by_ref={"Q1": 1.5},
        comp_refs=["Q1", "U_SENS"],
        ambient_temp_c=25.0,
    )
    by_ref_cooled = {item["comp_ref"]: item for item in cooled_res.items}
    assert by_ref_cooled["Q1"]["thermal_via_count"] == 9
    assert by_ref_cooled["Q1"]["copper_spread_area_mm2"] > 0
    assert by_ref_cooled["Q1"]["junction_temp_c"] < by_ref_base["Q1"]["junction_temp_c"]

    # Moving U_SENS further from Q1 lowers U_SENS delta_t_c.
    placement_far = PlacementPlanV2(
        poses=[
            ComponentPoseV2(comp_id="q1", designator="Q1", x_mm=10.0, y_mm=10.0),
            ComponentPoseV2(comp_id="s1", designator="U_SENS", x_mm=45.0, y_mm=10.0),
        ]
    )
    far_res = ThermalPlugin().analyze(
        board_base,
        placement=placement_far,
        power_w_by_ref={"Q1": 1.5},
        comp_refs=["Q1", "U_SENS"],
        ambient_temp_c=25.0,
    )
    by_ref_far = {item["comp_ref"]: item for item in far_res.items}
    assert by_ref_far["U_SENS"]["delta_t_c"] < by_ref_base["U_SENS"]["delta_t_c"]


# ---------------------------------------------------------------------------
# 5. RfPlugin tests
# ---------------------------------------------------------------------------

def test_rf_missing_inputs_and_via_fence_lambda_check():
    board = BoardIRv2(active_copper_layers=[1, 2])
    stackup = _fr4_4layer_stackup()
    w50 = solve_width_for_impedance(50.0, 0.2, 0.035, 4.4, topology="microstrip")
    assert w50 is not None
    routing = RoutingResultV2(
        tracks=[
            TrackV2(id="rf1", net="RF_ANT", layer_id=1, start_x_mm=0.0, start_y_mm=0.0, end_x_mm=30.0, end_y_mm=0.0, width_mm=w50),
            TrackV2(id="agg1", net="CLK_SPI", layer_id=1, start_x_mm=5.0, start_y_mm=0.6, end_x_mm=20.0, end_y_mm=0.6, width_mm=0.2),
        ],
        vias=[
            ViaV2(id="g1", net="GND", x_mm=0.0, y_mm=1.0, drill_mm=0.3, diameter_mm=0.6),
            ViaV2(id="g2", net="GND", x_mm=25.0, y_mm=1.0, drill_mm=0.3, diameter_mm=0.6),
        ],
    )

    # Missing freq_ghz -> UNVERIFIED with explicit unknown.
    res_no_f = RfPlugin().analyze(board, routing=routing, confirmed_stackup=stackup, nets=["RF_ANT"])
    assert res_no_f.evidence_level == "UNVERIFIED"
    assert "missing_frequency_ghz" in res_no_f.unknowns

    # Unconfirmed stackup -> UNVERIFIED with explicit unknown.
    res_no_s = RfPlugin().analyze(board, routing=routing, freq_ghz=2.4, nets=["RF_ANT"])
    assert res_no_s.evidence_level == "UNVERIFIED"
    assert any("stackup" in u for u in res_no_s.unknowns)

    # Confirmed stackup + 2.4 GHz with sparse fence (25 mm > lambda_g/10 ≈ 6.8 mm) -> fails fence check!
    res_sparse = RfPlugin().analyze(
        board, routing=routing, confirmed_stackup=stackup, freq_ghz=2.4, nets=["RF_ANT"], target_z0_ohm=50.0
    )
    assert res_sparse.evidence_level == "MODEL_BASED_ESTIMATE"
    item_s = res_sparse.items[0]
    lam_g_expected = guided_wavelength_mm(2.4, item_s["er_eff"])
    assert item_s["lambda_g_mm"] == pytest.approx(lam_g_expected, rel=1e-3)
    assert item_s["fence_pass"] is False
    assert item_s["return_loss_db"] > 20.0
    assert item_s["alpha_c_db_per_cm"] > 0.0
    assert item_s["alpha_d_db_per_cm"] > 0.0
    assert item_s["insertion_loss_db"] > 0.0
    assert item_s["worst_aggressor_net"] == "CLK_SPI"
    assert item_s["max_crosstalk_kb"] > 0.0
    assert res_sparse.passed is False

    # Tight fence vias every 2.0 mm (< lambda_g/10) -> passes!
    tight_vias = [
        ViaV2(id=f"gl{i}", net="GND", x_mm=float(i * 2), y_mm=1.0, drill_mm=0.3, diameter_mm=0.6)
        for i in range(16)
    ] + [
        ViaV2(id=f"gr{i}", net="GND", x_mm=float(i * 2), y_mm=-1.0, drill_mm=0.3, diameter_mm=0.6)
        for i in range(16)
    ]
    res_tight = RfPlugin().analyze(
        board,
        routing=RoutingResultV2(tracks=routing.tracks, vias=tight_vias),
        confirmed_stackup=stackup,
        freq_ghz=2.4,
        nets=["RF_ANT"],
        target_z0_ohm=50.0,
    )
    assert res_tight.items[0]["fence_pass"] is True
    assert res_tight.passed is True


# ---------------------------------------------------------------------------
# 6. Step3DPlugin tests
# ---------------------------------------------------------------------------

_STEP_MM_SAMPLE = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Test box'),'2;1');
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = CARTESIAN_POINT('p1', (-2.0, -3.0, 0.0));
#11 = CARTESIAN_POINT('p2', (2.0, -3.0, 0.0));
#12 = CARTESIAN_POINT('p3', (2.0, 3.0, 0.0));
#13 = CARTESIAN_POINT('p4', (-2.0, 3.0, 0.0));
#14 = CARTESIAN_POINT(
  'p5', (2.0, 3.0, 5.5E0)
);
ENDSEC;
END-ISO-10303-21;
"""

_STEP_INCH_SAMPLE = """ISO-10303-21;
DATA;
#1 = CONVERSION_BASED_UNIT('INCH', #2);
#10 = CARTESIAN_POINT('', (0.0, 0.0, 0.0));
#11 = CARTESIAN_POINT('', (1.0, 2.0, 0.5));
ENDSEC;
END-ISO-10303-21;
"""


def test_step_parser_mm_and_inch_units():
    env_mm = parse_step_bounds(_STEP_MM_SAMPLE)
    assert env_mm.detected_unit == "mm"
    assert env_mm.unit_assumed is False
    assert env_mm.point_count == 5
    assert env_mm.dims_mm == pytest.approx((4.0, 6.0, 5.5))
    assert env_mm.min_z_mm == pytest.approx(0.0)
    assert env_mm.max_z_mm == pytest.approx(5.5)

    env_in = parse_step_bounds(_STEP_INCH_SAMPLE)
    assert env_in.detected_unit == "inch"
    assert env_in.dims_mm == pytest.approx((25.4, 50.8, 12.7))


def test_step3d_enclosure_bottom_z_and_mating_sweep():
    # Components:
    # - J1: TOP USB connector at (10, 10), height 4.0, mating sweep +6 mm along +X
    # - C_BLOCK: TOP tall cap at (15, 10), height 3.5 -> blocks J1's mating sweep!
    # - U_BOT: BOTTOM IC at (30, 10), height 2.5 -> spans [-4.1, -1.6] for 1.6mm board!
    # - R_UNK: TOP resistor with NO height -> must be listed in unknowns!
    j1 = _simple_comp("j1", "J1", 10.0, 10.0, w=4.0, h=4.0, body_height_mm=4.0)
    c_blk = _simple_comp("c1", "C_BLOCK", 15.0, 10.0, w=2.0, h=2.0, body_height_mm=3.5)
    u_bot = _simple_comp("u_bot", "U_BOT", 30.0, 10.0, w=4.0, h=4.0, layer="BOTTOM", body_height_mm=2.5)
    r_unk = _simple_comp("r1", "R_UNK", 40.0, 10.0, w=1.0, h=1.0, body_height_mm=None)

    board = BoardIRv2(components=[j1, c_blk, u_bot, r_unk])

    # Unverified when NO component has 3D height or STEP
    board_no_h = BoardIRv2(components=[r_unk])
    unv = Step3DPlugin().analyze(board_no_h)
    assert unv.evidence_level == "UNVERIFIED"
    assert unv.passed is None
    assert "missing_3d_height:R_UNK" in unv.unknowns

    # Roof rib at z=[3.0, 8.0] over J1 (collides with J1 height 4.0)
    rib_low = EnclosureObstacle3D(
        obstacle_id="ROOF_RIB",
        bbox=Box3D(min_x_mm=8.0, min_y_mm=8.0, min_z_mm=3.0, max_x_mm=12.0, max_y_mm=12.0, max_z_mm=8.0),
        kind="rib",
        min_clearance_mm=0.2,
    )
    # Bottom floor obstacle at z=[-6.0, -3.5] under U_BOT (collides since U_BOT extends to -4.1!)
    floor_obs = EnclosureObstacle3D(
        obstacle_id="BOT_FLOOR",
        bbox=Box3D(min_x_mm=25.0, min_y_mm=5.0, min_z_mm=-6.0, max_x_mm=35.0, max_y_mm=15.0, max_z_mm=-3.5),
        kind="wall",
        min_clearance_mm=0.2,
    )
    models = [
        Component3DModel(comp_ref="J1", step_text=_STEP_MM_SAMPLE, mating_sweep_mm=(6.0, 0.0, 4.0)),
    ]

    res_fail = Step3DPlugin().analyze(
        board,
        board_thickness_mm=1.6,
        obstacles=[rib_low, floor_obs],
        component_models=models,
    )
    assert res_fail.evidence_level == "EXACT_GEOMETRY"
    assert res_fail.passed is False
    assert "missing_3d_height:R_UNK" in res_fail.unknowns
    pairs = {(it["check_kind"], it["comp_ref"], it["obstacle_id"]) for it in res_fail.items}
    assert ("component_vs_enclosure", "J1", "ROOF_RIB") in pairs
    assert ("component_vs_enclosure", "U_BOT", "BOT_FLOOR") in pairs
    assert ("mating_sweep_vs_component", "J1", "C_BLOCK") in pairs

    # Raise roof rib above J1 (z=[6.5, 9.0]), lower bottom floor below U_BOT (z=[-8.0, -5.0]), remove C_BLOCK -> PASS!
    rib_high = EnclosureObstacle3D(
        obstacle_id="ROOF_RIB",
        bbox=Box3D(min_x_mm=8.0, min_y_mm=8.0, min_z_mm=6.5, max_x_mm=12.0, max_y_mm=12.0, max_z_mm=9.0),
        kind="rib",
        min_clearance_mm=0.5,
    )
    floor_deep = EnclosureObstacle3D(
        obstacle_id="BOT_FLOOR",
        bbox=Box3D(min_x_mm=25.0, min_y_mm=5.0, min_z_mm=-8.0, max_x_mm=35.0, max_y_mm=15.0, max_z_mm=-5.0),
        kind="wall",
        min_clearance_mm=0.5,
    )
    board_clear = BoardIRv2(components=[j1, u_bot])
    res_pass = Step3DPlugin().analyze(
        board_clear,
        board_thickness_mm=1.6,
        obstacles=[rib_high, floor_deep],
        component_models=models,
    )
    assert res_pass.evidence_level == "EXACT_GEOMETRY"
    assert res_pass.passed is True
    assert res_pass.metrics["collision_count"] == 0
    assert res_pass.metrics["clearance_violation_count"] == 0
