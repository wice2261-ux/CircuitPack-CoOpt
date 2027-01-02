"""P1-A tests: 11 generic electrical/physical primitives, dynamic SidePolicy, and diff-pair skew/coupling audit."""

import pytest
from pydantic import ValidationError

from coopt_v2.adapters.intent_compiler import compile_intent_patch
from coopt_v2.adapters.stitching import generate_p1_vias
from coopt_v2.eval import audit_board_v2
from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentPoseV2, ComponentV2, Contractv2, CopperPourIntent,
    CurrentLoop, ElectricalPath, GeometryRegion, GroundDomain, HeightRegion,
    IntentPatch, LoopEndpoint, NetV2, PlacementPlanV2, PlacementRequestV2, PowerBranch,
    ReturnReference, RoutingResultV2, ShieldBoundary, SidePolicy, ThermalRelation,
    TrackV2, ViaPattern, ViaV2,
)


def _comp(ref, x, y, *, pads=(), bounds=(-1, -1, 1, 1), locked=False, layer="TOP", height=None):
    l, b, r, t = bounds
    return ComponentV2(
        id=f"id-{ref}",
        designator=ref,
        x_mm=x,
        y_mm=y,
        layer=layer,
        layer_id=1 if layer == "TOP" else 2,
        locked=locked,
        body_height_mm=height,
        courtyard_polygon_mm=[(l, b), (l, t), (r, t), (r, b)],
        pads=[
            dict(
                pad_id=f"{ref}-{num}",
                pad_number=str(num),
                net=net,
                rel_x_mm=px,
                rel_y_mm=py,
                width_mm=0.4,
                height_mm=0.4,
                is_through_hole=tht,
                hole_mm=0.8 if tht else 0.0,
                layer_id=11 if tht else (1 if layer == "TOP" else 2),
            )
            for num, net, px, py, tht in pads
        ],
    )


def _board(comps, *, size=(40, 30), regions=(), tracks=(), vias=(), plane_layer_nets=None):
    return BoardIRv2(
        components=comps,
        board_outline_bbox=BBox2D.from_bounds((0, 0, size[0], size[1])),
        active_copper_layers=[1, 2],
        plane_layer_nets=plane_layer_nets or {},
        geometry_regions=list(regions),
        tracks=list(tracks),
        vias=list(vias),
        default_clearance_mm=0.15,
        default_track_width_mm=0.2,
        default_via_drill_mm=0.3,
        default_via_diameter_mm=0.6,
        native_rules=dict(native_track_mm=0.15, native_edge_mm=0.25, native_contact_mm=0.15),
    )


def _eval(report, intent_id):
    matches = [e for e in report.intent_evaluations if e.intent_id == intent_id]
    assert len(matches) == 1, f"Expected 1 evaluation for {intent_id}, got {len(matches)}"
    return matches[0]


def test_v20_backward_compatibility_and_strict_schemas():
    comp = _comp("U1", 5, 5)
    dumped = comp.model_dump_json()
    assert "body_height_mm" not in dumped
    assert ComponentV2.model_validate_json(dumped).body_height_mm is None

    base = Contractv2(name="legacy")
    legacy_json = base.model_dump_json()
    assert "intents" not in legacy_json and "intent_meta" not in legacy_json
    assert Contractv2.model_validate_json(legacy_json).model_dump_json() == legacy_json

    with pytest.raises(ValidationError):
        CurrentLoop(endpoints=[LoopEndpoint(comp_ref="U1"), LoopEndpoint(comp_ref="U2")], bad_field=1)
    with pytest.raises(ValidationError):
        IntentPatch.model_validate({"intents": [dict(kind="side_policy", comp_refs=["U1"], extra_key=True)]})


def test_current_loop_linear_placement_and_audit():
    u1 = _comp("U1", 4, 10, locked=True, pads=[(1, "SW", 0.5, 0.0, False), (2, "GND", -0.5, 0.0, False)])
    c1 = _comp("C1", 20, 10, pads=[(1, "SW", -0.4, 0.0, False), (2, "GND", 0.4, 0.0, False)])
    board = _board([u1, c1])
    loop = dict(
        kind="current_loop",
        intent_id="buck_loop",
        strength="H1",
        endpoints=[
            dict(comp_ref="U1", pin="1", net="SW"),
            dict(comp_ref="C1", pin="1", net="SW"),
            dict(comp_ref="C1", pin="2", net="GND"),
            dict(comp_ref="U1", pin="2", net="GND"),
        ],
        max_loop_l1_mm=10.0,
        max_span_x_mm=5.0,
        max_span_y_mm=3.0,
        prefer_same_side=True,
    )
    res = compile_intent_patch(board, Contractv2(), {"intents": [loop]})
    assert not res.errors and res.receipts[0].status == "COMPILED"
    assert "cpsat_linear_l1_span_no_quadratic_area" in res.receipts[0].assumptions

    plan = CPSATPlacementEngineV2().place(
        PlacementRequestV2(board=board, contract=res.contract, mode="optimize", time_budget_s=3.0)
    )
    report = audit_board_v2(board, plan, contract=res.contract)
    ev = _eval(report, "buck_loop")
    assert ev.status == "SATISFIED"
    assert ev.measured["loop_l1_mm"] <= 10.0 + 1e-6

    # Perturb C1 far away -> VIOLATED
    bad_poses = [
        p.model_copy(update={"x_mm": 30.0}) if p.designator == "C1" else p
        for p in plan.poses
    ]
    bad_ev = _eval(audit_board_v2(board, PlacementPlanV2(poses=bad_poses), contract=res.contract), "buck_loop")
    assert bad_ev.status == "VIOLATED" and bad_ev.residual_mm > 0


def test_electrical_path_ground_domain_and_thermal_relation():
    s1 = _comp("J1", 4, 15, locked=True)
    s2 = _comp("R1", 25, 15)
    s3 = _comp("U1", 30, 15)
    sens = _comp("U2", 30, 18)
    tie = _comp("NT1", 15, 15)
    board = _board([s1, s2, s3, sens, tie], regions=[])
    board.nets = [NetV2(name="AGND"), NetV2(name="DGND"), NetV2(name="SIG")]
    patch = {
        "intents": [
            dict(kind="electrical_path", intent_id="epath", strength="H1",
                 stages=["J1", "R1", "U1"], axis="+X", max_stage_gap_mm=8.0, max_total_l1_mm=15.0, nets=["SIG"]),
            dict(kind="thermal_relation", intent_id="therm", strength="H1", mode="isolate",
                 heat_source_refs=["U1"], sensitive_refs=["U2"], min_separation_mm=5.0),
            dict(kind="ground_domain", intent_id="dom_a", strength="H1",
                 domain_name="ANALOG", ground_net="AGND", member_refs=["J1", "R1"],
                 isolated_from_domains=["DIGITAL"], min_separation_mm=4.0, tie_ref="NT1"),
            dict(kind="ground_domain", intent_id="dom_d", strength="H1",
                 domain_name="DIGITAL", ground_net="DGND", member_refs=["U2"], tie_ref="NT1"),
        ]
    }
    res = compile_intent_patch(board, Contractv2(), patch)
    assert not res.errors, res.errors
    plan = CPSATPlacementEngineV2().place(
        PlacementRequestV2(board=board, contract=res.contract, mode="optimize", time_budget_s=3.0)
    )
    report = audit_board_v2(board, plan, contract=res.contract)
    assert _eval(report, "epath").status == "SATISFIED"
    assert _eval(report, "therm").status == "SATISFIED"
    assert _eval(report, "therm").evidence_level == "GEOMETRY_ONLY_NOT_P2_THERMAL"
    assert _eval(report, "dom_a").status == "SATISFIED"


def test_power_branch_lowers_to_net_class_and_audits():
    u1 = _comp("U1", 5, 5, pads=[(1, "VDD", 0, 0, False)])
    u2 = _comp("U2", 15, 5, pads=[(1, "VDD", 0, 0, False)])
    tracks_ok = [TrackV2(id="t1", net="VDD", layer_id=1, start_x_mm=5, start_y_mm=5, end_x_mm=15, end_y_mm=5, width_mm=0.5)]
    board = _board([u1, u2], tracks=tracks_ok)
    pb = dict(kind="power_branch", intent_id="pb1", source_ref="U1", sink_refs=["U2"],
              net="VDD", trunk_width_mm=0.5, branch_width_mm=0.35, neck_down_width_mm=0.2,
              max_neck_length_mm=1.0, min_vias_per_transition=1)
    res = compile_intent_patch(board, Contractv2(), {"intents": [pb]})
    assert not res.errors, res.errors
    assert any(nc.intent_id == "pb1" and nc.width_mm == 0.5 and nc.width_profile.neck_down.min_width_mm == 0.2
               for nc in res.contract.net_classes)
    assert _eval(audit_board_v2(board, contract=res.contract), "pb1").status == "SATISFIED"

    # Too-narrow track -> VIOLATED
    bad_board = board.model_copy(update={"tracks": [
        TrackV2(id="t1", net="VDD", layer_id=1, start_x_mm=5, start_y_mm=5, end_x_mm=15, end_y_mm=5, width_mm=0.15)
    ]})
    assert _eval(audit_board_v2(bad_board, contract=res.contract), "pb1").status == "VIOLATED"


def test_return_reference_split_and_companion_via_stitching():
    u1 = _comp("U1", 4, 10, pads=[(1, "CLK", 0, 0, False), (2, "GND", 0, 2, False)])
    u2 = _comp("U2", 20, 10, pads=[(1, "CLK", 0, 0, False), (2, "GND", 0, 2, False)])
    # Split GND pour on layer 2 with a gap in x=[11, 13]
    pour_left = GeometryRegion(
        region_id="gnd_l", kind="copper_zone", layer_ids=[2], net="GND", is_filled=True,
        outer_ring_mm=[(1, 1), (11, 1), (11, 20), (1, 20)],
    )
    pour_right = GeometryRegion(
        region_id="gnd_r", kind="copper_zone", layer_ids=[2], net="GND", is_filled=True,
        outer_ring_mm=[(13, 1), (30, 1), (30, 20), (13, 20)],
    )
    sig_track = TrackV2(id="t_clk", net="CLK", layer_id=1, start_x_mm=4, start_y_mm=10, end_x_mm=20, end_y_mm=10, width_mm=0.2)
    sig_via = ViaV2(id="v_clk", net="CLK", x_mm=8, y_mm=10, drill_mm=0.3, diameter_mm=0.6)
    board_split = _board([u1, u2], regions=[pour_left, pour_right], tracks=[sig_track], vias=[sig_via])
    rr = dict(kind="return_reference", intent_id="rr1", strength="H1",
              signal_nets=["CLK"], reference_net="GND", reference_layer_ids=[2],
              max_split_crossing_mm=0.0, require_return_via=True, max_return_via_dist_mm=2.0,
              reserve_corridor=True)
    res = compile_intent_patch(board_split, Contractv2(), {"intents": [rr]})
    assert not res.errors, res.errors
    assert any(lp.layer_id == 2 and lp.reserve_reference_corridor == "forbid" for lp in res.contract.layer_policies)

    rep_split = audit_board_v2(board_split, contract=res.contract)
    ev_split = _eval(rep_split, "rr1")
    assert ev_split.status == "VIOLATED"
    assert "split_plane_crossing" in ev_split.blocking_reasons
    assert "missing_return_via" in ev_split.blocking_reasons

    # Fix split plane with solid pour, then run generate_p1_vias to add companion ground via
    pour_solid = GeometryRegion(
        region_id="gnd_all", kind="copper_zone", layer_ids=[2], net="GND", is_filled=True,
        outer_ring_mm=[(1, 1), (30, 1), (30, 20), (1, 20)],
    )
    board_solid = _board([u1, u2], regions=[pour_solid], tracks=[sig_track], vias=[sig_via])
    assert _eval(audit_board_v2(board_solid, contract=res.contract), "rr1").status == "VIOLATED"

    placement = PlacementPlanV2(poses=[ComponentPoseV2.from_component(c) for c in board_solid.components])
    routing = RoutingResultV2(tracks=[sig_track], vias=[sig_via])
    new_vias, new_tracks = generate_p1_vias(board_solid, placement, routing, res.contract)
    assert len(new_vias) >= 1
    fixed_routing = RoutingResultV2(tracks=[sig_track, *new_tracks], vias=[sig_via, *new_vias])
    ev_ok = _eval(audit_board_v2(board_solid, placement, fixed_routing, contract=res.contract), "rr1")
    assert ev_ok.status == "SATISFIED"


def test_copper_pour_via_pattern_and_shield_boundary():
    u1 = _comp("U1", 10, 10, pads=[(1, "GND", -0.5, 0, False)])
    pour = GeometryRegion(
        region_id="gnd_zone", kind="copper_zone", layer_ids=[2], net="GND", is_filled=True,
        outer_ring_mm=[(2, 2), (20, 2), (20, 20), (2, 20)],
    )
    trk = TrackV2(id="t1", net="GND", layer_id=1, start_x_mm=5, start_y_mm=5, end_x_mm=6, end_y_mm=5, width_mm=0.2)
    board = _board([u1], regions=[pour], tracks=[trk])
    patch = {
        "intents": [
            dict(kind="copper_pour_intent", intent_id="cp1", net="GND", layer_ids=[2],
                 bbox=BBox2D.from_bounds((2, 2, 20, 20)).model_dump(), min_area_mm2=200.0),
            dict(kind="via_pattern", intent_id="vp1", pattern="thermal", net="GND",
                 bbox=BBox2D.from_bounds((14, 14, 19, 19)).model_dump(), pitch_mm=2.0, min_vias=2, max_dist_mm=1.0),
            dict(kind="shield_boundary", intent_id="sb1", owner_refs=["U1"], ground_net="GND",
                 via_pitch_mm=2.0, margin_mm=1.0, guard_trace=True),
        ]
    }
    res = compile_intent_patch(board, Contractv2(), patch)
    assert not res.errors, res.errors
    placement = PlacementPlanV2(poses=[ComponentPoseV2.from_component(c) for c in board.components])
    base_routing = RoutingResultV2(tracks=[trk], vias=[])
    rep_before = audit_board_v2(board, placement, base_routing, contract=res.contract)
    assert _eval(rep_before, "cp1").status == "SATISFIED"
    assert _eval(rep_before, "vp1").status == "VIOLATED"
    assert _eval(rep_before, "sb1").status == "VIOLATED"

    new_vias, new_tracks = generate_p1_vias(board, placement, base_routing, res.contract)
    assert len(new_vias) >= 3
    routed = RoutingResultV2(tracks=[trk, *new_tracks], vias=new_vias)
    rep_after = audit_board_v2(board, placement, routed, contract=res.contract)
    assert _eval(rep_after, "vp1").status == "SATISFIED"
    assert _eval(rep_after, "sb1").status == "SATISFIED"

    # Unfilled pour boundary -> honest UNVERIFIED
    board_unfilled = _board([u1], tracks=[trk])
    ev_unfilled = _eval(audit_board_v2(board_unfilled, contract=res.contract), "cp1")
    assert ev_unfilled.status == "UNVERIFIED" and "no_filled_copper" in ev_unfilled.blocking_reasons


def test_height_region_satisfied_violated_and_honest_unverified():
    low = _comp("C1", 5, 5, height=0.8)
    tall = _comp("L1", 5, 5, height=3.5)
    unknown = _comp("U1", 5, 5, height=None)
    hr = HeightRegion(
        intent_id="hr1", strength="H1", layer="TOP", max_height_mm=1.5,
        bbox=BBox2D.from_bounds((2, 2, 10, 10)),
    )
    contract = Contractv2(schema_version="2.1", intents=[hr])

    # Satisfied
    assert _eval(audit_board_v2(_board([low]), contract=contract), "hr1").status == "SATISFIED"
    # Violated
    ev_bad = _eval(audit_board_v2(_board([tall]), contract=contract), "hr1")
    assert ev_bad.status == "VIOLATED" and ev_bad.residual_mm == pytest.approx(2.0)
    # Honest UNVERIFIED when height is unknown
    ev_unk = _eval(audit_board_v2(_board([unknown]), contract=contract), "hr1")
    assert ev_unk.status == "UNVERIFIED"
    assert "missing_component_height:U1" in ev_unk.blocking_reasons

    # CP-SAT excludes tall component from HeightRegion
    tall_move = _comp("L1", 5, 5, height=3.5)
    plan = CPSATPlacementEngineV2().place(
        PlacementRequestV2(board=_board([tall_move], size=(24, 20)), contract=contract, mode="optimize", time_budget_s=3.0)
    )
    assert _eval(audit_board_v2(_board([tall_move], size=(24, 20)), plan, contract=contract), "hr1").status == "SATISFIED"


def test_side_policy_dynamic_flip_and_caps_and_tht_rejection():
    # Reject > 15 components
    many = [_comp(f"R{i}", 2 + (i % 8) * 3, 2 + (i // 8) * 3) for i in range(16)]
    res_cap = compile_intent_patch(_board(many), Contractv2(), {
        "intents": [dict(kind="side_policy", comp_refs=[f"R{i}" for i in range(16)], allowed_layers=["TOP", "BOTTOM"])]
    })
    assert res_cap.errors and "15" in " ".join(res_cap.errors)

    # Reject THT component in SidePolicy
    tht = _comp("J1", 5, 5, pads=[(1, "GND", 0, 0, True)])
    res_tht = compile_intent_patch(_board([tht]), Contractv2(), {
        "intents": [dict(kind="side_policy", comp_refs=["J1"], allowed_layers=["TOP", "BOTTOM"])]
    })
    assert res_tht.errors and "THT" in " ".join(res_tht.errors)

    # Reject locked component in SidePolicy
    lk = _comp("R1", 5, 5, locked=True)
    res_lk = compile_intent_patch(_board([lk]), Contractv2(), {
        "intents": [dict(kind="side_policy", comp_refs=["R1"], allowed_layers=["TOP", "BOTTOM"])]
    })
    assert res_lk.errors and "fixed/locked" in " ".join(res_lk.errors)

    # Reject BOTTOM under top_only without waiver
    smd = _comp("R1", 5, 5)
    res_top = compile_intent_patch(_board([smd]), Contractv2(layer_policy=dict(policy="top_only")), {
        "intents": [dict(kind="side_policy", comp_refs=["R1"], allowed_layers=["TOP", "BOTTOM"])]
    })
    assert res_top.errors and "top_only" in " ".join(res_top.errors)

    # Dynamic flip: TOP is completely blocked by a keepout region -> C1 MUST flip to BOTTOM!
    c1 = _comp("C1", 5, 5, pads=[(1, "VDD", -0.4, 0, False), (2, "GND", 0.4, 0, False)])
    top_block = GeometryRegion(
        region_id="blk_top", kind="keepout", layer_ids=[1], prohibit_types=["COMPONENT"],
        outer_ring_mm=[(0, 0), (12, 0), (12, 12), (0, 12)],
    )
    board = _board([c1], size=(12, 12), regions=[top_block])
    contract = Contractv2(
        schema_version="2.1",
        layer_policy=dict(policy="both"),
        intents=[SidePolicy(intent_id="flip_c1", comp_refs=["C1"], allowed_layers=["TOP", "BOTTOM"],
                            prefer_layer="TOP", bottom_penalty=1.0)],
    )
    plan = CPSATPlacementEngineV2().place(
        PlacementRequestV2(board=board, contract=contract, mode="optimize", time_budget_s=3.0)
    )
    pose_c1, = plan.poses
    assert pose_c1.layer == "BOTTOM"
    rep = audit_board_v2(board, plan, contract=contract)
    assert not rep.overlap_pairs and not rep.component_keepout_violations
    assert _eval(rep, "flip_c1").status == "SATISFIED"

    # THT dual-side non-overlap: C1 on BOTTOM must avoid fixed THT component J1 on TOP!
    j1_tht = _comp("J1", 5, 5, locked=True, bounds=(-2, -2, 2, 2), pads=[(1, "GND", 0, 0, True)])
    top_block_tht = top_block.model_copy(update={"except_comp_ids": ["id-J1"]})
    board_tht = _board([c1, j1_tht], size=(12, 12), regions=[top_block_tht])
    plan_tht = CPSATPlacementEngineV2().place(
        PlacementRequestV2(board=board_tht, contract=contract, mode="optimize", time_budget_s=3.0)
    )
    p_map = {p.designator: p for p in plan_tht.poses}
    assert p_map["C1"].layer == "BOTTOM"
    rep_tht = audit_board_v2(board_tht, plan_tht, contract=contract)
    assert not rep_tht.overlap_pairs and not rep_tht.component_keepout_violations
    assert _eval(rep_tht, "flip_c1").status == "SATISFIED"


def test_diff_pair_skew_and_coupling_independent_audit():
    # Pad height is 0.4 mm; place pads at y=+/-0.3 so pad-to-pad gap is 0.2 >= 0.15 mm clearance.
    u1 = _comp("U1", 4, 10, pads=[(1, "DP", 0, 0.3, False), (2, "DN", 0, -0.3, False)])
    u2 = _comp("U2", 14, 10, pads=[(1, "DP", 0, 0.3, False), (2, "DN", 0, -0.3, False)])
    # Equal length, tight coupling (centerline gap 0.6 - width 0.2 = 0.4 mm == target gap_mm)
    tracks_ok = [
        TrackV2(id="tp", net="DP", layer_id=1, start_x_mm=4, start_y_mm=10.3, end_x_mm=14, end_y_mm=10.3, width_mm=0.2),
        TrackV2(id="tn", net="DN", layer_id=1, start_x_mm=4, start_y_mm=9.7, end_x_mm=14, end_y_mm=9.7, width_mm=0.2),
    ]
    board_ok = _board([u1, u2], tracks=tracks_ok)
    contract = Contractv2(schema_version="2.1", diff_pairs=[dict(
        intent_id="dp_skew", name="usb", positive_net="DP", negative_net="DN",
        width_mm=0.2, gap_mm=0.4, max_skew_mm=0.5,
    )])
    res = compile_intent_patch(board_ok, Contractv2(), {"diff_pairs": [dict(
        name="usb", positive_net="DP", negative_net="DN", width_mm=0.2, gap_mm=0.4, max_skew_mm=0.5,
    )]})
    assert not res.errors and res.receipts[0].status == "COMPILED"
    assert "independent_auditor" in res.receipts[0].consumers

    rep_ok = audit_board_v2(board_ok, contract=contract)
    dp_item, = rep_ok.diff_pair_reports
    assert dp_item.skew_pass and dp_item.skew_mm == pytest.approx(0.0)
    assert dp_item.coupling_pass and dp_item.observed_gap_mm == pytest.approx(0.4, abs=1e-4)
    assert dp_item.coupling_ratio == pytest.approx(1.0)
    assert _eval(rep_ok, "dp_skew").status == "SATISFIED"

    # Skew exceeded: DP is 12 mm, DN is 10 mm -> skew=2.0 > 0.5
    tracks_bad = [
        TrackV2(id="tp", net="DP", layer_id=1, start_x_mm=4, start_y_mm=10.3, end_x_mm=16, end_y_mm=10.3, width_mm=0.2),
        TrackV2(id="tn", net="DN", layer_id=1, start_x_mm=4, start_y_mm=9.7, end_x_mm=14, end_y_mm=9.7, width_mm=0.2),
    ]
    board_bad = _board([u1, u2], tracks=tracks_bad)
    rep_bad = audit_board_v2(board_bad, contract=contract)
    dp_bad, = rep_bad.diff_pair_reports
    assert not dp_bad.skew_pass and dp_bad.skew_mm == pytest.approx(2.0)
    ev_bad = _eval(rep_bad, "dp_skew")
    assert ev_bad.status == "VIOLATED"
    assert "diff_pair_skew_exceeded" in ev_bad.blocking_reasons
    assert ev_bad.residual_mm == pytest.approx(1.5)
