"""P1-C tests: Q09 analyze_domain, Q10 plan_eco, 10-tool freeze, and Q05 channel_congestion."""

from __future__ import annotations

from copy import deepcopy
import json

import pytest

from coopt_v2.protocol import (
    BBox2D,
    BoardIRv2,
    ComponentV2,
    Contractv2,
    CurrentLoop,
    DecouplingV2Constraint,
    DiffPairV2Constraint,
    GeometryRegion,
    LoopEndpoint,
    NetV2,
    PadV2,
    ReturnReference,
    ShieldBoundary,
    SymmetryArray,
    ThermalRelation,
    TrackV2,
    ViaV2,
)
from coopt_v2.query import (
    ALL_TOOL_NAMES,
    P0B_TOOL_NAMES,
    P0C_TOOL_NAMES,
    P1_TOOL_NAMES,
    EngineeringQueryService,
    EngineeringSession,
    mcp_tool_schemas,
    openai_tool_schemas,
)


def _synthetic_board_and_contract():
    outline = GeometryRegion(
        region_id="outline",
        kind="board_outline",
        outer_ring_mm=[(0, 0), (40, 0), (40, 30), (0, 30), (0, 0)],
        exact=True,
    )
    gnd_pour = GeometryRegion(
        region_id="pour_gnd_l2",
        kind="copper_zone",
        net="GND",
        layer_ids=[2],
        outer_ring_mm=[(2, 2), (38, 2), (38, 28), (2, 28), (2, 2)],
        is_filled=True,
        exact=True,
    )
    keepout = GeometryRegion(
        region_id="ko_rf",
        kind="keepout",
        layer_ids=[1, 2],
        outer_ring_mm=[(30, 20), (38, 20), (38, 28), (30, 28), (30, 20)],
        exact=True,
    )

    def _comp(cid, des, x, y, pads):
        return ComponentV2(
            id=cid,
            designator=des,
            x_mm=x,
            y_mm=y,
            width_mm=2.0,
            height_mm=2.0,
            pads=[
                PadV2(
                    pad_id=f"{cid}_p{i}",
                    pad_number=str(i),
                    net=net,
                    rel_x_mm=-0.5 + i * 0.5,
                    rel_y_mm=0.0,
                    width_mm=0.4,
                    height_mm=0.4,
                )
                for i, net in enumerate(pads, 1)
            ],
        )

    comps = [
        _comp("u1", "U1", 10.0, 15.0, ["VDD", "GND", "DP", "DN", "CLK"]),
        _comp("c1", "C1", 13.0, 15.0, ["VDD", "GND"]),
        _comp("c2", "C2", 20.0, 15.0, ["VDD", "GND"]),
        _comp("u2", "U2", 25.0, 15.0, ["VDD", "GND", "DP", "DN", "CLK"]),
        _comp("r1", "R1", 10.0, 8.0, ["CLK", "GND"]),
        _comp("r2", "R2", 14.0, 8.0, ["CLK", "GND"]),
        _comp("r3", "R3", 18.0, 8.0, ["CLK", "GND"]),
        _comp("ant1", "ANT1", 32.0, 10.0, ["RF_OUT", "GND"]),
    ]
    tracks = [
        TrackV2(id="t_vdd", net="VDD", layer_id=1, start_x_mm=10.0, start_y_mm=15.0, end_x_mm=13.0, end_y_mm=15.0, width_mm=0.3),
        TrackV2(id="t_dp", net="DP", layer_id=1, start_x_mm=11.0, start_y_mm=15.0, end_x_mm=26.0, end_y_mm=15.0, width_mm=0.2),
        TrackV2(id="t_dn", net="DN", layer_id=1, start_x_mm=11.5, start_y_mm=15.5, end_x_mm=26.5, end_y_mm=15.5, width_mm=0.2),
        TrackV2(id="t_clk", net="CLK", layer_id=1, start_x_mm=12.0, start_y_mm=15.0, end_x_mm=27.0, end_y_mm=15.0, width_mm=0.2),
    ]
    vias = [
        ViaV2(id="v_clk", net="CLK", x_mm=18.0, y_mm=15.0, drill_mm=0.3, diameter_mm=0.6, layer_ids=[1, 2]),
        ViaV2(id="v_gnd1", net="GND", x_mm=18.5, y_mm=15.0, drill_mm=0.3, diameter_mm=0.6, layer_ids=[1, 2]),
        ViaV2(id="v_gnd2", net="GND", x_mm=10.0, y_mm=15.5, drill_mm=0.3, diameter_mm=0.6, layer_ids=[1, 2]),
    ]
    nets = [
        NetV2(name="VDD", net_type="power"),
        NetV2(name="GND", net_type="ground"),
        NetV2(name="DP", net_type="signal"),
        NetV2(name="DN", net_type="signal"),
        NetV2(name="CLK", net_type="signal"),
        NetV2(name="RF_OUT", net_type="signal"),
    ]
    board = BoardIRv2(
        project_name="synth_p1c",
        board_outline_bbox=BBox2D(min_x_mm=0, min_y_mm=0, max_x_mm=40, max_y_mm=30),
        active_copper_layers=[1, 2],
        components=comps,
        nets=nets,
        tracks=tracks,
        vias=vias,
        geometry_regions=[outline, gnd_pour, keepout],
    )
    contract = Contractv2(
        decoupling=[
            DecouplingV2Constraint(cap_ref="C1", target_ic="U1", target_pin="1", power_net="VDD", max_dist_mm=6.0),
        ],
        diff_pairs=[
            DiffPairV2Constraint(name="USB_DP_DN", positive_net="DP", negative_net="DN", gap_mm=0.3, max_skew_mm=1.0),
        ],
        intents=[
            CurrentLoop(
                intent_id="loop_pwr",
                endpoints=[
                    LoopEndpoint(comp_ref="U1", pin="1", net="VDD"),
                    LoopEndpoint(comp_ref="C1", pin="1", net="VDD"),
                    LoopEndpoint(comp_ref="C1", pin="2", net="GND"),
                ],
                max_loop_l1_mm=15.0,
            ),
            ReturnReference(
                intent_id="ret_clk",
                signal_nets=["CLK"],
                reference_net="GND",
                reference_layer_ids=[2],
                max_split_crossing_mm=2.0,
                max_return_via_dist_mm=3.0,
            ),
            ThermalRelation(
                intent_id="therm_u1_u2",
                heat_source_refs=["U1"],
                sensitive_refs=["U2"],
                min_separation_mm=5.0,
            ),
            SymmetryArray(
                intent_id="arr_r",
                members=["R1", "R2", "R3"],
                rows=1,
                cols=3,
                pattern="linear",
            ),
            ShieldBoundary(
                intent_id="shield_rf",
                bbox=BBox2D(min_x_mm=29, min_y_mm=7, max_x_mm=36, max_y_mm=14),
                ground_net="GND",
                via_pitch_mm=2.0,
                margin_mm=1.0,
            ),
        ],
    )
    return board, contract


def test_frozen_10_tool_catalog():
    assert len(P1_TOOL_NAMES) == 10
    assert ALL_TOOL_NAMES == P1_TOOL_NAMES
    assert len(P0C_TOOL_NAMES) == 8
    assert len(P0B_TOOL_NAMES) == 7
    assert len(mcp_tool_schemas()) == 10
    assert len(openai_tool_schemas()) == 10
    assert tuple(t["name"] for t in mcp_tool_schemas()) == P1_TOOL_NAMES
    assert tuple(t["function"]["name"] for t in openai_tool_schemas()) == P1_TOOL_NAMES


def test_analyze_domain_all_7_modes_and_readonly():
    board, contract = _synthetic_board_and_contract()
    session = EngineeringSession.from_board(board, contract)
    before_board = session.board.model_dump_json()
    before_contract = session.contract.model_dump_json()
    api = EngineeringQueryService(session)

    # 1. decoupling
    r_dec = api.analyze_domain(mode="decoupling")
    assert r_dec.status == "ok" and r_dec.evidence_level == "EXACT_GEOMETRY"
    assert len(r_dec.data["decoupling"]) == 1
    assert r_dec.data["decoupling"][0]["cap_ref"] == "C1"
    assert r_dec.data["decoupling"][0]["geom_pass"] is True
    assert any(c["designator"] == "C2" for c in r_dec.data["unpaired_power_caps"])

    # 2. loop
    r_loop = api.analyze_domain(mode="loop")
    assert r_loop.status == "ok" and r_loop.evidence_level == "EXACT_GEOMETRY"
    assert "bounding_box_area_is_geometric_proxy_not_em_inductance" in r_loop.assumptions
    assert len(r_loop.data["loops"]) == 1
    assert r_loop.data["loops"][0]["perimeter_l1_mm"] > 0

    # 3. diff_pair
    r_dp = api.analyze_domain(mode="diff_pair")
    assert r_dp.status == "ok" and r_dp.evidence_level == "EXACT_GEOMETRY"
    assert len(r_dp.data["diff_pairs"]) == 1
    assert r_dp.data["diff_pairs"][0]["name"] == "USB_DP_DN"

    # 4. return_path
    r_rp = api.analyze_domain(mode="return_path")
    assert r_rp.status == "ok" and r_rp.evidence_level == "EXACT_GEOMETRY"
    assert len(r_rp.data["return_paths"]) == 1
    rp_item = r_rp.data["return_paths"][0]
    assert rp_item["signal_net"] == "CLK"
    assert rp_item["layer_transition_vias"] == 1
    assert rp_item["nearest_return_via_dist_mm"] == pytest.approx(0.5, abs=0.01)

    # 5. thermal
    r_th = api.analyze_domain(mode="thermal")
    assert r_th.evidence_level == "HEURISTIC_ESTIMATE"
    assert "thermal_resistance_network_and_cfd_planned_p2" in r_th.unknowns
    assert len(r_th.data["thermal_relations"]) == 1
    assert r_th.data["thermal_relations"][0]["separation_pass"] is True

    # 6. array
    r_arr = api.analyze_domain(mode="array")
    assert r_arr.status == "ok" and r_arr.evidence_level == "EXACT_GEOMETRY"
    assert len(r_arr.data["arrays"]) == 1
    arr_item = r_arr.data["arrays"][0]
    assert arr_item["pitch_x_mm"] == pytest.approx(4.0, abs=0.01)
    assert arr_item["orientation_uniform"] is True

    # 7. rf
    r_rf = api.analyze_domain(mode="rf")
    assert r_rf.evidence_level == "HEURISTIC_ESTIMATE"
    assert "rf_em_field_and_controlled_impedance_simulation_planned_p2" in r_rf.unknowns
    assert len(r_rf.data["rf_items"]) == 1
    assert r_rf.data["rf_items"][0]["ref_or_id"] == "shield_rf"

    # Pagination check on ad-hoc thermal/rf or decoupling
    r_p1 = api.analyze_domain(mode="thermal", comp_refs=["U1", "U2"], limit=1)
    assert r_p1.coverage.shown <= r_p1.coverage.total

    # Read-only invariant
    assert session.board.model_dump_json() == before_board
    assert session.contract.model_dump_json() == before_contract


def test_plan_eco_all_4_modes_and_readonly():
    board, contract = _synthetic_board_and_contract()
    session = EngineeringSession.from_board(board, contract)
    before_board = session.board.model_dump_json()
    before_contract = session.contract.model_dump_json()
    before_placement = deepcopy(session.placement)
    api = EngineeringQueryService(session)

    # 1. affected_nets
    r_aff = api.plan_eco(mode="affected_nets", comp_refs=["U1"], limit=2)
    assert r_aff.status == "ok" and r_aff.evidence_level == "ELECTRICAL_CONNECTIVITY"
    assert r_aff.coverage.total >= 2
    assert r_aff.truncated == (r_aff.coverage.shown < r_aff.coverage.total)

    # 2. removal_impact
    r_rem = api.plan_eco(mode="removal_impact", nets=["CLK"], limit=5)
    assert r_rem.status == "ok" and r_rem.evidence_level == "ELECTRICAL_CONNECTIVITY"
    assert len(r_rem.data["impacts"]) >= 1
    assert "affected_constraints" in r_rem.data["impacts"][0]

    # 3. derive_scope
    r_scope = api.plan_eco(mode="derive_scope", comp_refs=["C1"], protected_comp_refs=["U1"])
    assert r_scope.status == "ok" and r_scope.evidence_level == "EXACT_GEOMETRY"
    assert r_scope.data["base_board_digest"] == session.board_digest
    assert r_scope.data["base_contract_digest"] == session.contract_digest
    assert r_scope.data["base_rule_digest"] == session.rule_digest
    assert "u1" in r_scope.data["protected_comp_ids"]
    assert "c1" in r_scope.data["unfrozen_comp_ids"]

    # 4. preview_eco (normal dry-run)
    r_prev = api.plan_eco(mode="preview_eco", comp_refs=["C1"], protected_comp_refs=["U1"], time_budget_s=1.0)
    assert r_prev.status in ("ok", "partial")
    for key in ("accepted", "rollback_applied", "rejection_reasons", "before_summary", "after_summary", "elapsed_ms"):
        assert key in r_prev.data

    # 4b. preview_eco with stale digest -> must reject cleanly
    r_stale = api.plan_eco(
        mode="preview_eco",
        eco_request={"base_board_digest": "sha256:" + "0" * 64, "target_comp_refs": ["C1"]},
    )
    assert r_stale.data["accepted"] is False
    assert any("STALE_BASE_DIGEST" in reason for reason in r_stale.data["rejection_reasons"])

    # Read-only zero-mutation invariant
    assert session.board.model_dump_json() == before_board
    assert session.contract.model_dump_json() == before_contract
    assert session.placement == before_placement


def test_preview_sketch_includes_channel_congestion_and_capabilities():
    board, contract = _synthetic_board_and_contract()
    session = EngineeringSession.from_board(board, contract)
    before_board = session.board.model_dump_json()
    api = EngineeringQueryService(session)

    r_sketch = api.evaluate_placement(mode="preview_sketch", comp_refs=["C1"], time_budget_s=1.0)
    assert r_sketch.status in ("ok", "partial")
    assert "channel_congestion" in r_sketch.data
    cc = r_sketch.data["channel_congestion"]
    assert "overflow_corridors" in cc
    assert "max_congestion_ratio" in cc
    assert "congested_regions" in cc
    assert session.board.model_dump_json() == before_board

    caps = api.inspect_board(sections=["capabilities"]).data["capabilities"]
    for name in ("analyze_domain", "plan_eco", "EcoRequest", "CurrentLoop", "SidePolicy", "diff_pair_skew_audit"):
        assert caps[name]["status"] == "SUPPORTED" and caps[name]["phase"] == "P1"
    for name in ("controlled_impedance", "thermal_physics", "STEP"):
        assert caps[name]["status"] == "UNSUPPORTED" and caps[name]["phase"] == "P2"
