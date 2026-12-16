"""End-to-end checks on small placement models with known feasible sets."""

from math import dist
from time import monotonic

import pytest

from coopt_v2.eval import audit_board_v2
from coopt_v2.orchestrator.coopt_v2 import eligible_edge_passives
from coopt_v2.placer import CPSATPlacementEngineV2
from coopt_v2.placer.cpsat_placer import NoLegalPlacement
from coopt_v2.planner.placement import PlacementScorer, PortChannelPlacerV2, pose_map
from coopt_v2.protocol import (
    BBox2D, BendersCut, BoardIRv2, ConflictWitness, Contractv2, EquityWaiver, LayerPolicyV2,
    ModuleGroupV2, PlacementPlanV2, PlacementRequestV2, SpatialLockV2,
)
from test_phase2_planner import component, pair, region


def test_joint_keepout_swap_and_polarity():
    # Two one-place bays. The left bay is forbidden to A, and B occupies the only other site.
    a = component("A", .5, .7, [("P", -.35), ("N", .35)])
    b = component("B", 2.5, .7, [("P", .35), ("N", -.35)])
    board = BoardIRv2(components=[a,b], geometry_regions=[
        region("outline", "board_outline", 0, 0, 3, 1.4),
        region("wall", "keepout", 1, 0, 2, 1.4, prohibit_types=["COMPONENT"]),
    ])
    contract = Contractv2(diff_pairs=[pair(a,b)], spatial_locks=[
        SpatialLockV2(comp_ref="A", lock_type="forbid_zone", zone_bbox=BBox2D.from_bounds((0,0,1,1.4)))])
    request = PlacementRequestV2(board=board, contract=contract, time_budget_s=1)
    scorer = PlacementScorer(request)
    stuck = PortChannelPlacerV2().place(request)
    assert not scorer.legal(stuck) and scorer.coarse(stuck)[0] == 1
    start = monotonic()
    plan = CPSATPlacementEngineV2().place(request)
    assert monotonic()-start < 2
    assert plan.poses[0].x_mm > 2 and plan.poses[1].x_mm < 1
    assert not plan.warnings and scorer.legal(plan) and scorer.coarse(plan)[0] == 0
    assert audit_board_v2(board, plan, contract=contract).lexicographic_key()[0] == 0


def test_proven_joint_cut_keeps_outside_window_fixed():
    board = BoardIRv2(components=[component("A", 2, 2, []), component("B", 6, 2, [])],
                      geometry_regions=[region("outline", "board_outline", 0, 0, 8, 4)])
    window = BBox2D.from_bounds((1,1,3,3))
    witness = ConflictWitness(witness_id="proof", kind="channel_overflow", region_bbox=window,
                              evidence_level="CAPACITY_CUT_PROOF", blocking_comp_ids=["A","B"])
    start = PlacementPlanV2.from_board(board)
    request = PlacementRequestV2(board=board, contract=Contractv2(), previous_placement=start,
                                 local_window=window, benders_cuts=[BendersCut(cut_id="x", witness=witness)])
    plan = CPSATPlacementEngineV2().place(request)
    a,b = plan.poses
    assert b == start.poses[1]
    assert a.angle_deg or max(abs(a.x_mm-2), abs(a.y_mm-2)) > .25
    assert not plan.warnings and PlacementScorer(request).legal(plan)


def test_rigid_rotation_and_two_round_unlock():
    board = BoardIRv2(components=[component("U1", .5, .5, []), component("C1", 3.5, .5, [])],
                      geometry_regions=[region("outline", "board_outline", 0, 0, 1, 4)])
    group = ModuleGroupV2(pack_id="sensor", anchor_ref="U1", core_locked_members=["U1"],
                          members=["U1","C1"], template_offsets_mm={"U1": (0,0,0), "C1": (3,0,0)})
    request = PlacementRequestV2(board=board, contract=Contractv2(module_groups=[group]))
    engine = CPSATPlacementEngineV2()
    u,c = engine.place(request).poses
    assert u.angle_deg == c.angle_deg in (90, 270) and abs(c.y_mm-u.y_mm) == pytest.approx(3)
    board.geometry_regions.append(region("hole", "cutout", 0, 2, 1, 4))
    witness = ConflictWitness(witness_id="congestion", kind="channel_overflow", object_refs=["sensor"],
                              evidence_level="HEURISTIC_CONGESTION", region_bbox=BBox2D.from_bounds((0,2,1,4)))
    assert not eligible_edge_passives(board, request.contract, witness, 1)
    with pytest.raises(NoLegalPlacement):
        engine.place(request)
    request.rigid_edge_unlocks = sorted(eligible_edge_passives(board, request.contract, witness, 2))
    assert request.rigid_edge_unlocks == ["C1"]
    plan = engine.place(request)
    poses = pose_map(board, plan)
    u,c = poses["U1"],poses["C1"]
    assert 0 < dist((u.x_mm,u.y_mm + (3 if u.angle_deg == 90 else -3)), (c.x_mm,c.y_mm)) <= 2
    assert PlacementScorer(request).legal(plan, request.rigid_edge_unlocks)


def test_bottom_requires_verified_scoped_waiver():
    board = BoardIRv2(components=[component("A",2,2,[]), component("B",4,4,[])])
    policy = LayerPolicyV2(policy="top_only", locked_layers={"A":"BOTTOM"})
    waiver = EquityWaiver(waiver_id="w", case_signature="sig", target_refs=["A"],
                          waived_rule="top_only_allow_bottom")
    request = PlacementRequestV2(board=board, contract=Contractv2(layer_policy=policy, equity_waivers=[waiver]))
    with pytest.raises(ValueError, match="layer constraints"):
        CPSATPlacementEngineV2().place(request)
    waiver.verified = True
    plan = CPSATPlacementEngineV2().place(request)
    assert [p.layer for p in plan.poses] == ["BOTTOM","TOP"]
    assert PlacementScorer(request).legal(plan)


def test_notched_outline_and_keepout_hole_on_one_side():
    board = BoardIRv2(components=[component("R1", 3, 3, []), component("R2", 2, 2, [], fixed=True)],
                      geometry_regions=[
                          region("left", "board_outline", 0, 0, 1, 4),
                          region("base", "board_outline", 1, 0, 4, 2.5),
                          region("mask", "keepout", 0, 0, 4, 4, layer_ids=[1],
                                 holes_mm=[[(1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)]]),
                      ])
    board.components[1].layer = "BOTTOM"
    request = PlacementRequestV2(board=board, contract=Contractv2())
    plan = CPSATPlacementEngineV2().place(request)
    assert 1.75 < plan.poses[0].x_mm < 2.25 and 1.75 < plan.poses[0].y_mm < 2.25
    assert PlacementScorer(request).legal(plan)

