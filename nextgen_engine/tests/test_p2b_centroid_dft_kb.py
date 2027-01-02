"""Comprehensive tests for Batch P2-B: heterogeneous common-centroid, P2 intents, DFT, and KB."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import coopt_v2.plugins as plugins_mod
import coopt_v2.protocol as protocol_mod
from coopt_v2.adapters.intent_compiler import compile_intent_patch
from coopt_v2.eval import audit_board_v2
from coopt_v2.kb import (
    ComponentKBEntry,
    ComponentKnowledgeBase,
    default_component_kb,
)
from coopt_v2.placer import cpsat_placer
from coopt_v2.plugins import diff_impedance, microstrip_z0, solve_width_for_impedance
from coopt_v2.protocol import (
    Assembly3DCheck,
    BBox2D,
    BoardIRv2,
    Box3D,
    Component3DModel,
    ComponentPoseV2,
    ComponentV2,
    ConfirmedLayerDielectric,
    ConfirmedStackupSpec,
    Contractv2,
    EnclosureObstacle3D,
    GeometryRegion,
    ImpedanceTarget,
    LayerPhysEntryV2,
    PadV2,
    PlacementPlanV2,
    PlacementRequestV2,
    RoutingResultV2,
    SymmetryArray,
    TestAccess,
    TrackV2,
    ViaV2,
)


def _comp(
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
    package: str = "",
    lcsc_part: str = "",
    manufacturer_part: str = "",
    symbol_title: str = "",
    body_height_mm: float | None = None,
    tags: list[str] | None = None,
    description: str = "",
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
        package=package,
        lcsc_part=lcsc_part,
        manufacturer_part=manufacturer_part,
        symbol_title=symbol_title,
        body_height_mm=body_height_mm,
        tags=tags or [],
        description=description,
    )


def _outline_board(
    comps: list[ComponentV2],
    *,
    width: float = 40.0,
    height: float = 30.0,
    tracks: list[TrackV2] | None = None,
    vias: list[ViaV2] | None = None,
    layer_phys_raw: list[LayerPhysEntryV2] | None = None,
    active_copper_layers: list[int] | None = None,
    nets: list[dict] | None = None,
    diff_pairs: list[dict] | None = None,
) -> BoardIRv2:
    return BoardIRv2(
        components=comps,
        board_outline_bbox=BBox2D.from_bounds((0.0, 0.0, width, height)),
        geometry_regions=[
            GeometryRegion(
                region_id="outline",
                kind="board_outline",
                outer_ring_mm=[(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)],
            )
        ],
        tracks=tracks or [],
        vias=vias or [],
        layer_phys_raw=layer_phys_raw or [],
        active_copper_layers=active_copper_layers or [1, 2],
        nets=nets or [],
        diff_pairs=diff_pairs or [],
    )


def _eval_by_id(report, intent_id: str):
    matches = [ev for ev in report.intent_evaluations if ev.intent_id == intent_id]
    assert len(matches) == 1, f"Expected 1 eval for {intent_id}, got {[e.intent_id for e in report.intent_evaluations]}"
    return matches[0]


def _fr4_stackup() -> ConfirmedStackupSpec:
    return ConfirmedStackupSpec(
        stackup_name="FR4_4L",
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


def _sample_step_box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> str:
    pts = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        "ENDSEC;",
        "DATA;",
        "#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));",
    ]
    for idx, (x, y, z) in enumerate(pts, start=10):
        lines.append(f"#{idx}=CARTESIAN_POINT('P{idx}',({x},{y},{z}));")
    lines.extend(["ENDSEC;", "END-ISO-10303-21;"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Shared model identity & v2.0 backward compatibility
# ---------------------------------------------------------------------------

def test_physics_protocol_identity_and_v20_backward_compatibility():
    assert protocol_mod.ConfirmedStackupSpec is plugins_mod.ConfirmedStackupSpec
    assert protocol_mod.ConfirmedLayerDielectric is plugins_mod.ConfirmedLayerDielectric
    assert protocol_mod.Box3D is plugins_mod.Box3D
    assert protocol_mod.EnclosureObstacle3D is plugins_mod.EnclosureObstacle3D
    assert protocol_mod.Component3DModel is plugins_mod.Component3DModel

    c = Contractv2()
    dumped = c.model_dump(mode="json")
    assert "confirmed_stackup" not in dumped
    assert "intents" not in dumped
    assert "intent_meta" not in dumped
    assert c.schema_version == "2.0"

    reg_arr = SymmetryArray(pattern="grid", members=["R1", "R2"], rows=1, cols=2)
    arr_dumped = reg_arr.model_dump(mode="json")
    assert "member_weights" not in arr_dumped
    assert "group_assignments" not in arr_dumped
    assert "max_centroid_offset_mm" not in arr_dumped


# ---------------------------------------------------------------------------
# 2. Irregular heterogeneous common-centroid
# ---------------------------------------------------------------------------

def test_heterogeneous_common_centroid_validation():
    with pytest.raises(ValidationError):
        SymmetryArray(
            pattern="common_centroid",
            members=["A1", "A2"],
            member_weights={"A1": 0.0},
        )
    with pytest.raises(ValidationError):
        SymmetryArray(
            pattern="common_centroid",
            members=["A1", "A2"],
            member_weights={"UNKNOWN": 1.0},
        )
    with pytest.raises(ValidationError):
        SymmetryArray(
            pattern="common_centroid",
            members=["A1", "A2"],
            group_assignments={"A1": "G1", "A2": "G1"},
        )
    with pytest.raises(ValidationError):
        SymmetryArray(
            pattern="common_centroid",
            members=["A1", "A2"],
            group_assignments={"A1": "G1", "X9": "G2"},
        )


def test_heterogeneous_common_centroid_cpsat_and_audit():
    # 4 components of different courtyard sizes in 2 weighted groups.
    comps = [
        _comp("id-A1", "A1", 6.0, 6.0, w=2.0, h=1.5),
        _comp("id-A2", "A2", 18.0, 14.0, w=3.2, h=2.4),
        _comp("id-B1", "B1", 10.0, 15.0, w=1.6, h=2.8),
        _comp("id-B2", "B2", 22.0, 8.0, w=2.6, h=1.8),
    ]
    board = _outline_board(comps, width=36.0, height=28.0)

    compiled = compile_intent_patch(
        board,
        Contractv2(),
        {
            "intents": [
                {
                    "kind": "symmetry_array",
                    "intent_id": "het_cc",
                    "strength": "H1",
                    "pattern": "common_centroid",
                    "members": ["id-A1", "A2", "B1", "B2"],
                    "orientation_mode": "free",
                    "member_weights": {"id-A1": 2.0, "A2": 1.0, "B1": 1.5, "B2": 1.5},
                    "group_assignments": {"id-A1": "G_A", "A2": "G_A", "B1": "G_B", "B2": "G_B"},
                    "max_centroid_offset_mm": 0.15,
                }
            ]
        },
    )
    assert not compiled.errors, compiled.errors
    arr = compiled.contract.symmetry_arrays[0]
    assert arr.members == ["A1", "A2", "B1", "B2"]
    assert arr.member_weights["A1"] == 2.0
    assert arr.group_assignments["A1"] == "G_A"

    req = PlacementRequestV2(board=board, contract=compiled.contract, mode="fresh", time_budget_s=5.0)
    plan = cpsat_placer.CPSATPlacementEngineV2().place(req)
    report = audit_board_v2(board, plan, contract=compiled.contract)
    assert not report.overlap_pairs
    assert not report.out_of_board_comps

    ev = _eval_by_id(report, "het_cc")
    assert ev.status == "SATISFIED", ev.model_dump()
    assert ev.measured["max_centroid_offset_mm"] <= 0.15 + 1e-6
    assert set(ev.measured["group_centroids_mm"]) == {"G_A", "G_B"}

    # Perturb one member to violate centroid balance.
    poses = [p.model_copy(deep=True) for p in plan.poses]
    for p in poses:
        if p.comp_id == "id-A2":
            p.x_mm += 4.0
    bad_plan = PlacementPlanV2(poses=poses, metrics=plan.metrics)
    bad_report = audit_board_v2(board, bad_plan, contract=compiled.contract)
    bad_ev = _eval_by_id(bad_report, "het_cc")
    assert bad_ev.status == "VIOLATED"
    assert bad_ev.residual_mm is not None and bad_ev.residual_mm > 0.5
    assert "id-A1" in bad_ev.violated_refs and "id-A2" in bad_ev.violated_refs


# ---------------------------------------------------------------------------
# 3. ImpedanceTarget + ConfirmedStackupSpec
# ---------------------------------------------------------------------------

def test_impedance_target_validators():
    with pytest.raises(ValidationError):
        ImpedanceTarget(mode="single_ended", target_ohm=50.0)
    with pytest.raises(ValidationError):
        ImpedanceTarget(mode="differential", target_ohm=90.0)
    with pytest.raises(ValidationError):
        ImpedanceTarget(mode="differential", positive_net="DP", target_ohm=90.0)


def test_impedance_target_unconfirmed_matching_and_wrong_width():
    stackup = _fr4_stackup()
    w50 = solve_width_for_impedance(50.0, 0.2, 0.035, 4.4, topology="microstrip")
    assert w50 is not None
    gap = 0.15
    w90 = solve_width_for_impedance(
        90.0, 0.2, 0.035, 4.4, topology="microstrip", differential=True, gap_mm=gap
    )
    assert w90 is not None

    comps = [
        _comp("id-U1", "U1", 5.0, 10.0, pads=[
            PadV2(pad_number="1", net="CLK", rel_x_mm=0.0, rel_y_mm=0.0, width_mm=0.5, height_mm=0.5),
            PadV2(pad_number="2", net="USB_P", rel_x_mm=0.0, rel_y_mm=2.0, width_mm=0.5, height_mm=0.5),
            PadV2(pad_number="3", net="USB_N", rel_x_mm=0.0, rel_y_mm=2.0 + w90 + gap, width_mm=0.5, height_mm=0.5),
        ]),
        _comp("id-U2", "U2", 25.0, 10.0, pads=[
            PadV2(pad_number="1", net="CLK", rel_x_mm=0.0, rel_y_mm=0.0, width_mm=0.5, height_mm=0.5),
            PadV2(pad_number="2", net="USB_P", rel_x_mm=0.0, rel_y_mm=2.0, width_mm=0.5, height_mm=0.5),
            PadV2(pad_number="3", net="USB_N", rel_x_mm=0.0, rel_y_mm=2.0 + w90 + gap, width_mm=0.5, height_mm=0.5),
        ]),
    ]
    # Solder-mask only layer_phys_raw must NOT be treated as confirmed dielectric.
    board = _outline_board(
        comps,
        layer_phys_raw=[
            LayerPhysEntryV2(layer_id=101, layer_name="TopSolderMask", layer_role="solder_mask",
                             thickness_mm=0.02, permittivity_raw=3.5, confidence="confirmed"),
        ],
        nets=[{"name": "CLK"}, {"name": "USB_P"}, {"name": "USB_N"}],
        diff_pairs=[{"name": "USB", "positive_net": "USB_P", "negative_net": "USB_N"}],
        active_copper_layers=[1, 2, 3, 4],
    )

    good_routing = RoutingResultV2(
        tracks=[
            TrackV2(id="t_clk", net="CLK", layer_id=1, start_x_mm=5.0, start_y_mm=10.0,
                    end_x_mm=25.0, end_y_mm=10.0, width_mm=w50),
            TrackV2(id="t_dp", net="USB_P", layer_id=1, start_x_mm=5.0, start_y_mm=12.0,
                    end_x_mm=25.0, end_y_mm=12.0, width_mm=w90),
            TrackV2(id="t_dn", net="USB_N", layer_id=1, start_x_mm=5.0, start_y_mm=12.0 + w90 + gap,
                    end_x_mm=25.0, end_y_mm=12.0 + w90 + gap, width_mm=w90),
        ],
        vias=[],
    )

    # 1. Without confirmed_stackup: compiles with warning, audits UNVERIFIED.
    unconf = compile_intent_patch(
        board,
        Contractv2(),
        {
            "intents": [
                {
                    "kind": "impedance_target",
                    "intent_id": "imp_clk",
                    "mode": "single_ended",
                    "net": "CLK",
                    "target_ohm": 50.0,
                    "tolerance_pct": 5.0,
                }
            ]
        },
    )
    assert not unconf.errors
    assert "requires_confirmed_stackup_for_physics_audit" in unconf.warnings
    assert "physics_plugins" in unconf.receipts[0].consumers
    assert "independent_auditor" in unconf.receipts[0].consumers

    plan = PlacementPlanV2(poses=[ComponentPoseV2.from_component(c) for c in comps])
    rep_unconf = audit_board_v2(board, plan, routing=good_routing, contract=unconf.contract)
    ev_unconf = _eval_by_id(rep_unconf, "imp_clk")
    assert ev_unconf.status == "UNVERIFIED"
    assert ev_unconf.evidence_level == "UNVERIFIED"

    # 2. With confirmed_stackup: matching single-ended & differential targets pass.
    conf = compile_intent_patch(
        board,
        Contractv2(),
        {
            "confirmed_stackup": stackup.model_dump(),
            "diff_pairs": [
                {"name": "USB", "positive_net": "USB_P", "negative_net": "USB_N",
                 "width_mm": w90, "gap_mm": gap}
            ],
            "intents": [
                {
                    "kind": "impedance_target",
                    "intent_id": "imp_clk",
                    "mode": "single_ended",
                    "net": "CLK",
                    "target_ohm": 50.0,
                    "tolerance_pct": 5.0,
                    "layer_ids": [1],
                    "max_delay_ps": 200.0,
                },
                {
                    "kind": "impedance_target",
                    "intent_id": "imp_usb",
                    "mode": "differential",
                    "diff_pair_name": "USB",
                    "target_ohm": 90.0,
                    "tolerance_pct": 5.0,
                    "max_delay_skew_ps": 5.0,
                },
            ],
        },
    )
    assert not conf.errors, conf.errors
    assert conf.contract.confirmed_stackup is not None
    assert len(conf.contract.impedance_targets) == 2

    rep_ok = audit_board_v2(board, plan, routing=good_routing, contract=conf.contract)
    ev_clk = _eval_by_id(rep_ok, "imp_clk")
    assert ev_clk.status == "SATISFIED", ev_clk.model_dump()
    assert ev_clk.evidence_level == "MODEL_BASED_ESTIMATE"
    assert ev_clk.measured["z0_ohm"] == pytest.approx(50.0, abs=0.5)
    assert ev_clk.measured["tpd_ps_per_mm"] > 5.0
    assert ev_clk.measured["total_delay_ps"] is not None
    assert ev_clk.measured["recommended_width_mm"] == pytest.approx(w50, abs=0.01)

    ev_usb = _eval_by_id(rep_ok, "imp_usb")
    assert ev_usb.status == "SATISFIED", ev_usb.model_dump()
    assert ev_usb.evidence_level == "MODEL_BASED_ESTIMATE"
    z0_check, _, _ = microstrip_z0(w90, 0.2, 0.035, 4.4)
    assert ev_usb.measured["z_diff_ohm"] == pytest.approx(
        diff_impedance(z0_check, gap, 0.2, topology="microstrip"), abs=0.5
    )
    assert ev_usb.measured["delay_skew_ps"] == pytest.approx(0.0, abs=1e-3)

    # 3. Wrong width violates target.
    wrong_routing = RoutingResultV2(
        tracks=[
            TrackV2(id="t_clk", net="CLK", layer_id=1, start_x_mm=5.0, start_y_mm=10.0,
                    end_x_mm=25.0, end_y_mm=10.0, width_mm=0.9),
            TrackV2(id="t_dp", net="USB_P", layer_id=1, start_x_mm=5.0, start_y_mm=12.0,
                    end_x_mm=25.0, end_y_mm=12.0, width_mm=0.9),
            TrackV2(id="t_dn", net="USB_N", layer_id=1, start_x_mm=5.0, start_y_mm=12.0 + 0.9 + gap,
                    end_x_mm=25.0, end_y_mm=12.0 + 0.9 + gap, width_mm=0.9),
        ],
        vias=[],
    )
    rep_bad = audit_board_v2(board, plan, routing=wrong_routing, contract=conf.contract)
    ev_clk_bad = _eval_by_id(rep_bad, "imp_clk")
    assert ev_clk_bad.status == "VIOLATED"
    assert ev_clk_bad.evidence_level == "MODEL_BASED_ESTIMATE"
    assert "impedance_out_of_tolerance" in ev_clk_bad.blocking_reasons
    ev_usb_bad = _eval_by_id(rep_bad, "imp_usb")
    assert ev_usb_bad.status == "VIOLATED"

    # 4. Removing confirmed_stackup via compiler sets it cleanly back to None.
    removed = compile_intent_patch(
        board,
        conf.contract,
        {"operations": [{"op": "remove", "section": "confirmed_stackup"}]},
    )
    assert not removed.errors
    assert removed.contract.confirmed_stackup is None


# ---------------------------------------------------------------------------
# 4. TestAccess (DFT)
# ---------------------------------------------------------------------------

def test_test_access_validator():
    with pytest.raises(ValidationError):
        TestAccess()


def test_test_access_flying_probe_bed_of_nails_and_violations():
    comps = [
        _comp("id-TP1", "TP1", 5.0, 5.0, w=1.2, h=1.2, layer="BOTTOM", tags=["testpoint"], pads=[
            PadV2(pad_number="1", net="SIG_A", rel_x_mm=0.0, rel_y_mm=0.0, width_mm=1.0, height_mm=1.0, layer_id=1),
        ]),
        _comp("id-J1", "J1", 20.0, 10.0, w=4.0, h=4.0, layer="TOP", pads=[
            PadV2(pad_number="1", net="SWD_CLK", rel_x_mm=-1.0, rel_y_mm=0.0, width_mm=1.0, height_mm=1.0,
                  is_through_hole=True, layer_id=11, hole_mm=0.6),
            PadV2(pad_number="2", net="SWD_DIO", rel_x_mm=1.0, rel_y_mm=0.0, width_mm=1.0, height_mm=1.0,
                  is_through_hole=True, layer_id=11, hole_mm=0.6),
        ]),
        # Component sitting on BOTTOM shadowing SIG_SHADOW's bottom via.
        _comp("id-U9", "U9", 10.0, 15.0, w=4.0, h=4.0, layer="BOTTOM"),
    ]
    vias = [
        ViaV2(id="v_b", net="SIG_B", x_mm=8.0, y_mm=5.0, drill_mm=0.3, diameter_mm=0.9),
        ViaV2(id="v_c_close", net="SIG_C", x_mm=8.6, y_mm=5.0, drill_mm=0.3, diameter_mm=0.9),
        ViaV2(id="v_c_alt", net="SIG_C", x_mm=14.0, y_mm=5.0, drill_mm=0.3, diameter_mm=0.9),
        ViaV2(id="v_sh", net="SIG_SHADOW", x_mm=10.0, y_mm=15.0, drill_mm=0.3, diameter_mm=0.9),
        ViaV2(id="v_npth", net="SIG_MISSING", x_mm=30.0, y_mm=5.0, drill_mm=0.5, diameter_mm=1.2, via_type="NPTH"),
    ]
    board = _outline_board(comps, vias=vias)
    plan = PlacementPlanV2(poses=[ComponentPoseV2.from_component(c) for c in comps])
    routing = RoutingResultV2(tracks=[], vias=vias)

    # 1. Passing flying_probe with alternative probe resolving pitch clash.
    c_pass = Contractv2(
        intents=[
            TestAccess(
                intent_id="dft_ok",
                fixture_type="flying_probe",
                target_nets=["SIG_A", "SIG_B", "SIG_C"],
                probe_side="BOTTOM",
                min_probe_pitch_mm=1.27,
                min_pad_diameter_mm=0.8,
            ),
            TestAccess(
                intent_id="dft_nails",
                fixture_type="bed_of_nails",
                target_nets=["SIG_A", "SIG_B", "SWD_CLK"],
                probe_side="BOTTOM",
                min_probe_pitch_mm=1.27,
                min_pad_diameter_mm=0.8,
            ),
            TestAccess(
                intent_id="dft_swd_ok",
                fixture_type="swd_debug",
                debug_connector_ref="J1",
                probe_side="ANY",
            ),
        ]
    )
    rep = audit_board_v2(board, plan, routing=routing, contract=c_pass)
    for iid in ("dft_ok", "dft_nails", "dft_swd_ok"):
        ev = _eval_by_id(rep, iid)
        assert ev.status == "SATISFIED", ev.model_dump()
        assert ev.evidence_level == "EXACT_GEOMETRY"
    assert _eval_by_id(rep, "dft_ok").measured["probes_by_net"]["SIG_C"]["ref"] == "v_c_alt"
    assert _eval_by_id(rep, "dft_swd_ok").measured["debug_connector_ok"] is True

    # 2. Missing net (only NPTH via), shadowed net, and unresolvable pitch clash.
    c_fail = Contractv2(
        intents=[
            TestAccess(
                intent_id="dft_missing",
                target_nets=["SIG_MISSING"],
                probe_side="BOTTOM",
            ),
            TestAccess(
                intent_id="dft_shadow",
                target_nets=["SIG_SHADOW"],
                probe_side="BOTTOM",
                probe_keepout_radius_mm=0.5,
            ),
            TestAccess(
                intent_id="dft_pitch",
                target_nets=["SIG_A", "SIG_B"],
                probe_side="BOTTOM",
                min_probe_pitch_mm=5.0,
            ),
        ]
    )
    rep_fail = audit_board_v2(board, plan, routing=routing, contract=c_fail)
    ev_miss = _eval_by_id(rep_fail, "dft_missing")
    assert ev_miss.status == "VIOLATED"
    assert ev_miss.measured["missing_nets"] == ["SIG_MISSING"]

    ev_sh = _eval_by_id(rep_fail, "dft_shadow")
    assert ev_sh.status == "VIOLATED"
    assert ev_sh.measured["shadowed_nets"] == ["SIG_SHADOW"]

    ev_pitch = _eval_by_id(rep_fail, "dft_pitch")
    assert ev_pitch.status == "VIOLATED"
    assert len(ev_pitch.measured["pitch_violations"]) == 1
    assert ev_pitch.residual_mm is not None and ev_pitch.residual_mm == pytest.approx(2.0, abs=0.01)

    # 3. Blocked debug connector.
    comps_blocked = [*comps, _comp("id-U_OV", "U_OV", 20.0, 10.0, w=2.0, h=2.0, layer="TOP")]
    board_blocked = _outline_board(comps_blocked, vias=vias)
    plan_blocked = PlacementPlanV2(poses=[ComponentPoseV2.from_component(c) for c in comps_blocked])
    rep_blk = audit_board_v2(
        board_blocked,
        plan_blocked,
        contract=Contractv2(intents=[TestAccess(intent_id="swd_blk", fixture_type="swd_debug", debug_connector_ref="J1")]),
    )
    ev_blk = _eval_by_id(rep_blk, "swd_blk")
    assert ev_blk.status == "VIOLATED"
    assert ev_blk.measured["debug_connector_ok"] is False
    assert "debug_connector_blocked" in ev_blk.blocking_reasons


# ---------------------------------------------------------------------------
# 5. Assembly3DCheck
# ---------------------------------------------------------------------------

def test_assembly_3d_check_collision_clearance_unverified_and_compile():
    c_tall = _comp("id-U1", "U1", 10.0, 10.0, w=4.0, h=4.0, body_height_mm=6.0)
    c_low = _comp("id-R1", "R1", 25.0, 10.0, w=2.0, h=1.2, body_height_mm=1.0)
    board = _outline_board([c_tall, c_low])
    plan = PlacementPlanV2(poses=[ComponentPoseV2.from_component(c) for c in (c_tall, c_low)])

    step_hit = _sample_step_box(8.0, 8.0, 4.0, 12.0, 12.0, 9.0)
    step_clear = _sample_step_box(8.0, 8.0, 8.0, 12.0, 12.0, 11.0)

    compiled = compile_intent_patch(
        board,
        Contractv2(),
        {
            "intents": [
                {
                    "kind": "assembly_3d",
                    "intent_id": "a3d_hit",
                    "board_thickness_mm": 1.6,
                    "min_clearance_mm": 0.5,
                    "obstacles": [
                        {
                            "obstacle_id": "roof_rib",
                            "step_text": step_hit,
                            "min_clearance_mm": 0.5,
                            "kind": "rib",
                        }
                    ],
                    "target_refs": ["id-U1"],
                    "component_models": [{"comp_ref": "id-U1", "body_height_mm": 6.0}],
                }
            ]
        },
    )
    assert not compiled.errors, compiled.errors
    a3d = compiled.contract.assembly_3d_checks[0]
    assert a3d.target_refs == ["U1"]
    assert a3d.component_models[0].comp_ref == "U1"

    rep_hit = audit_board_v2(board, plan, contract=compiled.contract)
    ev_hit = _eval_by_id(rep_hit, "a3d_hit")
    assert ev_hit.status == "VIOLATED"
    assert ev_hit.evidence_level == "EXACT_GEOMETRY"
    assert ev_hit.measured["collisions"]
    assert "U1" in ev_hit.violated_refs

    # Cleared obstacle -> SATISFIED.
    c_clear = Contractv2(
        intents=[
            Assembly3DCheck(
                intent_id="a3d_ok",
                board_thickness_mm=1.6,
                min_clearance_mm=0.5,
                obstacles=[EnclosureObstacle3D(obstacle_id="roof", step_text=step_clear, min_clearance_mm=0.5, kind="roof")],
            )
        ]
    )
    ev_ok = _eval_by_id(audit_board_v2(board, plan, contract=c_clear), "a3d_ok")
    assert ev_ok.status == "SATISFIED", ev_ok.model_dump()
    assert ev_ok.evidence_level == "EXACT_GEOMETRY"

    # except_refs exempts colliding component -> SATISFIED.
    c_exempt = Contractv2(
        intents=[
            Assembly3DCheck(
                intent_id="a3d_ex",
                obstacles=[EnclosureObstacle3D(obstacle_id="roof_rib", step_text=step_hit, min_clearance_mm=0.5)],
                except_refs=["U1"],
            )
        ]
    )
    ev_ex = _eval_by_id(audit_board_v2(board, plan, contract=c_exempt), "a3d_ex")
    assert ev_ex.status == "SATISFIED"

    # Missing heights -> UNVERIFIED.
    c_no_h = _comp("id-X1", "X1", 10.0, 10.0, w=2.0, h=2.0, body_height_mm=None)
    b_no_h = _outline_board([c_no_h])
    p_no_h = PlacementPlanV2(poses=[ComponentPoseV2.from_component(c_no_h)])
    ev_unv = _eval_by_id(
        audit_board_v2(
            b_no_h, p_no_h,
            contract=Contractv2(intents=[Assembly3DCheck(intent_id="a3d_unv")]),
        ),
        "a3d_unv",
    )
    assert ev_unv.status == "UNVERIFIED"
    assert ev_unv.evidence_level == "UNVERIFIED"


# ---------------------------------------------------------------------------
# 6. Versioned Component Knowledge Base
# ---------------------------------------------------------------------------

def test_component_kb_digest_roundtrip_priority_and_provenance(tmp_path: Path):
    kb = default_component_kb()
    expected_pkgs = {
        "0402", "0603", "0805", "1206", "SOT-23", "SOT-23-5",
        "SOIC-8", "QFN-24", "QFN-32", "LGA-14", "USB-C",
    }
    assert expected_pkgs <= {e.package for e in kb.entries}
    assert kb.kb_digest.startswith("sha256:")

    # Order-independent deterministic digest.
    reordered = ComponentKnowledgeBase(
        kb_schema_version=kb.kb_schema_version,
        kb_version=kb.kb_version,
        description=kb.description,
        entries=list(reversed(kb.entries)),
    )
    assert reordered.kb_digest == kb.kb_digest

    # JSON round-trip.
    out_file = tmp_path / "kb.json"
    kb.to_json_file(out_file)
    loaded = ComponentKnowledgeBase.from_json_file(out_file)
    assert loaded.kb_digest == kb.kb_digest
    assert len(loaded.entries) == len(kb.entries)

    # Priority matching: lcsc_part > manufacturer_part > package > symbol_title.
    custom_kb = ComponentKnowledgeBase(
        kb_version="2027.2",
        entries=[
            ComponentKBEntry(entry_id="by_lcsc", lcsc_part="C12345", body_height_mm=2.2, confidence="datasheet_verified"),
            ComponentKBEntry(entry_id="by_mpn", manufacturer_part="ACME-IC1", body_height_mm=1.8, confidence="datasheet_verified"),
            ComponentKBEntry(entry_id="by_pkg", package="QFN-24", body_height_mm=0.9, theta_ja_c_per_w=45.0),
            ComponentKBEntry(entry_id="by_sym", symbol_title="REG_5V", body_height_mm=1.5),
        ],
    )
    assert custom_kb.kb_digest != kb.kb_digest

    c_lcsc = _comp("c1", "U1", 0, 0, lcsc_part="c12345", manufacturer_part="ACME-IC1", package="QFN-24", symbol_title="REG_5V")
    assert custom_kb.lookup(c_lcsc).matched_by == "lcsc_part"

    c_mpn = _comp("c2", "U2", 0, 0, manufacturer_part="acme-ic1", package="QFN-24", symbol_title="REG_5V")
    assert custom_kb.lookup(c_mpn).matched_by == "manufacturer_part"

    c_pkg = _comp("c3", "U3", 0, 0, package="QFN-24_4x4mm", symbol_title="REG_5V")
    assert custom_kb.lookup(c_pkg).matched_by == "package_normalized"

    c_sym = _comp("c4", "U4", 0, 0, symbol_title="reg_5v")
    assert custom_kb.lookup(c_sym).matched_by == "symbol_title"

    # Non-overwriting enrichment: native body_height_mm wins over KB.
    c_native = _comp("c5", "U5", 0, 0, package="QFN-24", body_height_mm=1.12)
    enriched_native = custom_kb.enrich_component_facts(c_native)
    assert enriched_native["facts"]["body_height_mm"] == 1.12
    assert enriched_native["provenance"]["body_height_mm"]["source"] == "board_native"
    assert enriched_native["facts"]["theta_ja_c_per_w"] == 45.0
    assert enriched_native["provenance"]["theta_ja_c_per_w"]["source"] == "kb:2027.2"
    assert enriched_native["provenance"]["theta_ja_c_per_w"]["kb_digest"] == custom_kb.kb_digest

    c_missing_h = _comp("c6", "U6", 0, 0, package="QFN-24", body_height_mm=None)
    enriched_kb = custom_kb.enrich_component_facts(c_missing_h)
    assert enriched_kb["facts"]["body_height_mm"] == 0.9
    assert enriched_kb["provenance"]["body_height_mm"]["source"] == "kb:2027.2"
    assert enriched_kb["provenance"]["body_height_mm"]["matched_by"] == "package_exact"
