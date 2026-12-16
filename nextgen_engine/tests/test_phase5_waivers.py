"""Waivers affect named statutes only, never physical legality."""

import pytest

from coopt_v2.eval import audit_board_v2
from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2
from coopt_v2.protocol import (
    BoardIRv2, Contractv2, DecouplingV2Constraint, DiffPairV2Constraint, EquityWaiver,
    LayerPolicyV2, ModuleGroupV2, PlacementPlanV2, PlacementRequestV2, ViaV2,
)
from test_phase2_planner import component, region


def waiver(rule, ref, **parameters):
    return EquityWaiver(waiver_id="w", case_signature="sig", waived_rule=rule,
                        target_refs=[ref], verified=True, parameters=parameters)


@pytest.mark.parametrize("policy,rule", [
    ("top_only", "top_only_allow_bottom"),
    ("prefer_top", "layer_preference_override"),
])
def test_scoped_layer_change_and_nonwaivable_keepout(policy, rule):
    board = BoardIRv2(components=[component("R1", 2, 2, []), component("U1", 4, 4, [])])
    contract = Contractv2(layer_policy=LayerPolicyV2(policy=policy),
                          equity_waivers=[waiver(rule, "R1"), waiver(rule, "U1")])
    plan = CPSATPlacementEngineV2().place(PlacementRequestV2(board=board, contract=contract))
    assert [p.layer for p in plan.poses] == ["BOTTOM", "TOP"]
    assert audit_board_v2(board, plan, contract=contract).lexicographic_key()[:2] == (0, 0)
    board.geometry_regions.append(region("forbidden", "keepout", 1, 1, 3, 3, layer_ids=[2]))
    assert audit_board_v2(board, plan, contract=contract).component_keepout_violations
    if policy == "top_only":
        plan.poses[1].layer = "BOTTOM"
        contract.equity_waivers[0].verified = False
        assert audit_board_v2(board, plan, contract=contract).layer_policy_violations == ["R1", "U1"]


def test_rigid_waiver_keeps_fixed_and_overlap_checks():
    board = BoardIRv2(components=[component("U1", 2, 2, [], fixed=True), component("R1", 4, 2, [])])
    group = ModuleGroupV2(pack_id="pack", members=["U1", "R1"], anchor_ref="U1",
                          template_offsets_mm={"U1": (0, 0, 0), "R1": (2, 0, 0)})
    contract = Contractv2(module_groups=[group])
    plan = PlacementPlanV2.from_board(board)
    plan.poses[0].x_mm = 4
    assert audit_board_v2(board, plan, contract=contract).rigid_drift_violations
    contract.equity_waivers.append(waiver("rigid_to_elastic", "pack"))
    report = audit_board_v2(board, plan, contract=contract)
    assert not report.rigid_drift_violations
    assert report.overlap_pairs and report.fixed_comp_violations == ["U1"]
    assert group.mode == "rigid"


def test_bounded_distance_and_extra_via_do_not_stack():
    board = BoardIRv2(components=[component("C1", 2, 2, [("VCC", 0)]),
                                  component("U1", 4.3, 2, [("VCC", 0)])],
                      vias=[ViaV2(id="v", net="P", x_mm=0, y_mm=0, drill_mm=.3, diameter_mm=.6)])
    contract = Contractv2(
        decoupling=[DecouplingV2Constraint(cap_ref="C1", target_ic="U1", target_pin="1",
                                           power_net="VCC", max_dist_mm=2)],
        diff_pairs=[DiffPairV2Constraint(name="DP", positive_net="P", negative_net="N", max_vias=0)],
        equity_waivers=[waiver("relax_decoupling_mm", "C1", delta_mm=5)],
    )
    report = audit_board_v2(board, contract=contract)
    assert not report.decoupling_reports[0].geom_pass and not report.diff_pair_reports[0].via_pass
    contract.equity_waivers += [waiver("relax_decoupling_mm", "C1", delta_mm=.5),
                                waiver("allow_extra_diff_via", "DP")] * 2
    report = audit_board_v2(board, contract=contract)
    dec, pair = report.decoupling_reports[0], report.diff_pair_reports[0]
    assert dec.geom_pass and dec.max_dist_mm == 2.5 and not dec.routed_pass
    assert pair.via_pass and pair.max_vias == 1
    assert contract.decoupling[0].max_dist_mm == 2 and contract.diff_pairs[0].max_vias == 0
