"""Small discrete domains exercise the real CP master and the routing boundary."""

import pytest
from ortools.sat.python import cp_model as cp

from coopt_v2.eval import audit_board_v2
from coopt_v2.orchestrator.coopt_v2 import CoOptResult, CounterfactualOrchestratorV2
from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2, _refine_electrical
from coopt_v2.placer.scoped_master_slave import _select_scope, solve_scoped_master_slave
from coopt_v2.planner.placement import pose_map
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ConflictWitness, Contractv2, Feedbackv2, ModuleGroupV2,
    PlacementPlanV2, PlacementRequestV2, RoutingOutputV2, RoutingResultV2,
)
from coopt_v2.router.rust_router import RustRoutingEngineV2, find_rust_router
from test_phase2_planner import component, pair, region


def _case():
    board = BoardIRv2(components=[
        component("launch", 2, 3, [("link", 0)]), component("sink", 8, 3, [("link", 0)]),
        component("spare", 5, 5, []), component("remote", 18, 3, []),
        component("extra", 4, 6, []), component("tail", 8, 6, []),
    ], geometry_regions=[region("edge", "board_outline", 0, 0, 22, 9)])
    plan = PlacementPlanV2.from_board(board)
    request = PlacementRequestV2(board=board, previous_placement=plan, contract=Contractv2(),
                                 local_window=BBox2D.from_bounds((1, 1, 9, 7)))
    witness = ConflictWitness(witness_id="link", kind="unconnected_endpoint",
                              evidence_level="OBSERVED_GEOM_VIOLATION", object_refs=["link"],
                              blocking_comp_ids=["launch", "sink"], region_bbox=request.local_window)
    audit = audit_board_v2(board, plan, contract=request.contract)
    output = RoutingOutputV2(result=RoutingResultV2(), feedback=Feedbackv2(witnesses=[witness]))
    return request, CoOptResult(plan, output, audit, source_audit=audit), witness


@pytest.mark.skipif(find_rust_router() is None, reason="Rust router not built")
@pytest.mark.parametrize("reason", ["Deadline", "NodeLimit", "LabelTruncated", "AnchorLimit",
                                    "ReservationConflict", "UnknownRule"])
def test_private_retry_and_real_slave(reason):
    request, best, witness = _case()
    calls = []

    class LimitedRouter(RustRoutingEngineV2):
        def route(self, req):
            calls.append(req)
            assert req.local_window == request.local_window and req.target_nets == ["link"]
            assert 0 < req.time_budget_s <= 2
            if len(calls) == 1:
                failure = dict(reason=reason, solve_status="budget_exhausted")
                return RoutingOutputV2(result=RoutingResultV2(), feedback=Feedbackv2(
                    route_failures=[failure], witnesses=[witness.model_copy(update={"kind": "solver_timeout"})]))
            return super().route(req)

    result = solve_scoped_master_slave(request, LimitedRouter(), best, witness, time_budget_s=2, max_blocks=2)
    assert result.iterations == len(calls) == 2
    assert not result.cuts_added and not best.benders_cuts and not request.benders_cuts
    assert result.audit.lexicographic_key()[:2] == (0, 0)
    assert result.audit.certain_connected_endpoints == result.audit.total_endpoints == 2
    assert calls[0].placement.poses != calls[1].placement.poses
    for call in calls:
        assert call.placement.poses[2:] == best.placement.poses[2:]
        for pose in call.placement.poses[:2]:
            assert 1 <= pose.x_mm <= 9 and 1 <= pose.y_mm <= 7
    assert len(_select_scope(request, witness, 20, False).members) == 4


def test_proof_cut_and_trial_cap():
    request, best, witness = _case()
    witness.evidence_level = "CAPACITY_CUT_PROOF"
    calls = []

    class ProofRouter:
        def describe(self):
            return CPSATPlacementEngineV2().describe().model_copy(update={
                "role": "routing", "semantic_capabilities": ["certain_connectivity.v1", "length_metric.trace_2d.v1"]})

        def route(self, req):
            calls.append(req)
            return RoutingOutputV2(result=RoutingResultV2(), feedback=Feedbackv2(witnesses=[witness]))

    result = CounterfactualOrchestratorV2(ProofRouter(), CPSATPlacementEngineV2()).run(
        request.board, request.contract, best.placement, initial_routing=best.routing,
        initial_audit=best.audit, trial_budget=1, time_budget_s=3)
    assert len(result.trials) == len(calls) == 1
    assert result.trials[0]["action"] == "scoped_master_slave"
    assert len(result.benders_cuts) == 2
    assert all(c.witness.evidence_level == "CAPACITY_CUT_PROOF" for c in result.benders_cuts)
    assert result.benders_cuts[0].blocking_poses != result.benders_cuts[1].blocking_poses
    expired = solve_scoped_master_slave(request, ProofRouter(), best, witness, time_budget_s=1, stop=0)
    assert expired.iterations == 0 and len(calls) == 1


def test_sync_prefers_equal_offsets_with_unrelated_names():
    request, _, witness = _case()
    parts, groups = [], []
    for x, a, b in [(2, "west", "satellite"), (6, "other", "token")]:
        parts.extend([component(a, x, 3, [(a, 0)]), component(b, x+1, 3, [(b, 0)])])
        groups.append(ModuleGroupV2(pack_id=a, anchor_ref=a, members=[b, a]))
    request.board.components = parts
    request.contract.module_groups = groups
    plan = request.previous_placement = PlacementPlanV2.from_board(request.board)
    # Give the second module an incumbent quarter turn. Matching it costs displacement.
    plan.poses[2].angle_deg = plan.poses[3].angle_deg = 90
    plan.poses[3].x_mm, plan.poses[3].y_mm = 6, 4
    for sync in (False, True):
        scope = _select_scope(request, witness, 4, sync)
        placed = CPSATPlacementEngineV2().place(request, scope=scope)
        left, _, right, _ = placed.poses
        assert (left.angle_deg == right.angle_deg) == sync
    parts[-1].pads[0].width_mm *= 2
    assert not _select_scope(request, witness, 4, True).sync_pairs


@pytest.mark.parametrize("distance,offset,allowed", [(6000, .35, {0}), (0, .35, set(range(4))),
                                                    (6000, 0, set(range(4)))])
def test_signed_projection_and_degenerate_fallback(distance, offset, allowed):
    parts = [component(name, x, 2, [("P", -offset), ("N", offset)]) for name, x in (("a", 2), ("b", 8))]
    board = BoardIRv2(components=parts)
    request = PlacementRequestV2(board=board, contract=Contractv2(diff_pairs=[pair(*parts)]))
    feasible = set()
    for turn in range(4):
        model = cp.CpModel()
        bits = {p.id: [model.new_bool_var("") for _ in range(4)] for p in parts}
        for key, index in (("a", 0), ("b", turn)):
            model.add_exactly_one(bits[key])
            model.add(bits[key][index] == 1)
        _refine_electrical(model, request, pose_map(board, None), {p.id: p.layer for p in parts},
                           {"a": (0, 0), "b": (distance, 0)}, bits)
        solver = cp.CpSolver()
        solver.parameters.num_search_workers = 1
        if solver.solve(model) == cp.OPTIMAL:
            feasible.add(turn)
    assert feasible == allowed


@pytest.mark.skipif(find_rust_router() is None, reason="Rust router not built")
def test_physical_throat_requires_second_master_pose():
    from coopt_v2.protocol import MobilityPolicy

    board = BoardIRv2(components=[
        component("source", 1, 3, [("span", 0)], fixed=True),
        component("destination", 7, 3, [("span", 0)], fixed=True),
        component("shutter", 4, 3.32, [("guard", 0)]),
        component("peer", 5, 5, []),
    ], geometry_regions=[
        region("outline", "board_outline", 0, 0, 8, 7),
        region("floor", "keepout", 0, 0, 8, 2.89, prohibit_types=["TRACK", "VIA"]),
        region("roof", "keepout", 0, 3.11, 8, 7, prohibit_types=["TRACK", "VIA"]),
    ])
    contract = Contractv2(mobility_policies=[
        MobilityPolicy(comp_ref="shutter", allowed_rotation=False,
                       allowed_translation_region=BBox2D.from_bounds((4, 3.32, 4, 3.38))),
        MobilityPolicy(comp_ref="peer", max_drift_mm=.01),
    ])
    window = BBox2D.from_bounds((0, 0, 8, 7))
    plan = PlacementPlanV2.from_board(board)
    request = PlacementRequestV2(board=board, contract=contract, previous_placement=plan,
                                 local_window=window, target_nets=["span"])
    audit = audit_board_v2(board, plan, contract=contract, target_nets=request.target_nets)
    best = CoOptResult(plan, RoutingOutputV2(result=RoutingResultV2()), audit, source_audit=audit)
    witness = ConflictWitness(witness_id="gap", kind="pad_escape_blocked", object_refs=["span"],
                              evidence_level="HEURISTIC_CONGESTION", region_bbox=window)
    log = []
    result = solve_scoped_master_slave(request, RustRoutingEngineV2(), best, witness,
                                       time_budget_s=2, trial_log=log)
    assert [t["accepted"] for t in log] == [False, True], log
    assert result.iterations == 2 and not result.cuts_added
    assert pose_map(board, result.placement)["shutter"].y_mm == pytest.approx(3.37)
    assert result.audit.lexicographic_key()[:2] == (0, 0)
    assert result.audit.certain_connected_endpoints == result.audit.total_endpoints == 2


def test_master_model_size_independent_of_distant_frozen_blocks(monkeypatch):
    request, _, witness = _case()
    sizes = []
    solve = cp.CpSolver.solve

    def measured(self, model, *args, **kwargs):
        sizes.append(len(model.proto.variables))
        return solve(self, model, *args, **kwargs)

    monkeypatch.setattr(cp.CpSolver, "solve", measured)
    request.board.geometry_regions = [region("edge", "board_outline", 0, 0, 150, 10)]
    for extra in (0, 100):
        request.board.components.extend(component(f"outer{i}", 25+i, 3, []) for i in range(extra))
        request.previous_placement = PlacementPlanV2.from_board(request.board)
        scope = _select_scope(request, witness, 2, False)
        placed = CPSATPlacementEngineV2().place(request, scope=scope)
        assert placed.poses[2:] == request.previous_placement.poses[2:]
    assert len(sizes) == 2 and sizes[0] == sizes[1]


def test_window_cannot_be_escaped_to_satisfy_proof():
    from coopt_v2.placer.cpsat_placer import NoLegalPlacement
    from coopt_v2.placer.scoped_master_slave import proven_cuts
    from coopt_v2.protocol import MobilityPolicy

    request, best, witness = _case()
    witness.evidence_level = "CAPACITY_CUT_PROOF"
    request.benders_cuts = list(proven_cuts(request.board, best.placement, [witness], []))
    request.local_window = BBox2D.from_bounds((1.8, 2.8, 8.2, 3.2))
    request.contract.mobility_policies = [
        MobilityPolicy(comp_ref=name, allowed_rotation=False,
                       allowed_translation_region=BBox2D.from_bounds((x, 0, x, 9)))
        for name, x in (("launch", 2), ("sink", 8))
    ]
    scope = _select_scope(request, witness, 2, False)
    with pytest.raises(NoLegalPlacement):
        CPSATPlacementEngineV2().place(request, scope=scope)
    request.local_window = BBox2D.from_bounds((1, 1, 9, 7))
    assert CPSATPlacementEngineV2().place(request, scope=scope).poses != best.placement.poses


def test_timeout_charged_without_leaking_transport_deadline(monkeypatch):
    import subprocess
    from coopt_v2.protocol.spi import SubprocessEngineError, SubprocessEngineV2

    request, best, witness = _case()
    engine = SubprocessEngineV2(["unavailable"], timeout=60.)
    timeouts = []

    def expired(cmd, **kwargs):
        timeouts.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", expired)
    log = []
    result = solve_scoped_master_slave(request, engine, best, witness, time_budget_s=2,
                                       max_iterations=8, trial_log=log)
    assert result.iterations == len(log) == len(timeouts) == 3
    assert all(0 < t <= 2 for t in timeouts)
    assert all(t["rejection_reason"] == "timeout" for t in log)
    assert result.placement == best.placement and not result.cuts_added
    with pytest.raises(SubprocessEngineError):
        engine.describe()
    assert timeouts[-1] == 60.
