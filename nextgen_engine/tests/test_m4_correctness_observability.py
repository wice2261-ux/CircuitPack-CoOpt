"""M4 cross-engine policy and feedback checks. Search traps live in pathfinder.rs."""
from ortools.sat.python import cp_model

from coopt_v2.eval import audit_board_v2
from coopt_v2.orchestrator.coopt_v2 import _refresh_feedback, _route_request
from coopt_v2.placer.objective import objective_terms
from coopt_v2.planner.channel_graph import build_channel_graph
from coopt_v2.planner.topology import assign_layer_hints
from coopt_v2.protocol import BoardIRv2, Contractv2, PlacementPlanV2, PlacementRequestV2, RoutingOutputV2
from coopt_v2.protocol.rules import (
    LayerOperationPolicyV2, LayerSpecV2, dedicated_plane_layers, layer_cost_multiplier, routable_layers,
)
from test_phase2_planner import component, region


def _board():
    return BoardIRv2(
        active_copper_layers=[1, 7, 2], plane_layer_nets={7: "signal"},
        layer_stack=[LayerSpecV2(layer_id=7, z_index=1, side="INNER", native_layer_type="SIGNAL",
                                 pour_nets=["signal"])],
        components=[component(name, x, 3, [("signal", 0)]) for name, x in [("left", 2), ("right", 8)]],
        geometry_regions=[region("outline", "board_outline", 0, 0, 10, 6)],
    )


def _base_cost(board, contract):
    model = cp_model.CpModel()
    request = PlacementRequestV2(board=board, contract=contract)
    xy = {c.id: (int(c.x_mm * 100), int(c.y_mm * 100)) for c in board.components}
    rotations = {c.id: (1, 0, 0, 0) for c in board.components}
    model.minimize(sum(objective_terms(model, request, xy, rotations, {}, 100)))
    solver = cp_model.CpSolver()
    assert solver.solve(model) == cp_model.OPTIMAL
    return solver.objective_value


def test_mixed_layer_visible_to_planner_branch_and_objective():
    board = _board()
    plan = PlacementPlanV2.from_board(board)
    contract = Contractv2()
    assert routable_layers(board, contract, "other") == (1, 2)
    plane_cost = _base_cost(board, contract)
    board.layer_operation_policies = [LayerOperationPolicyV2(layer_id=7, route_track="forbid")]
    assert dedicated_plane_layers(board, contract) == {7: {"signal"}}
    assert routable_layers(board, contract, "signal") == (1, 2)
    contract.layer_policies = [LayerOperationPolicyV2(layer_id=7, preferred_nets=["signal"])]
    assert dedicated_plane_layers(board, contract) == {}
    assert _base_cost(board, contract) == 4 * plane_cost
    assert routable_layers(board, contract, "other") == (1, 7, 2)
    assert layer_cost_multiplier(board, contract, 7, "other") == 1.15
    assert assign_layer_hints(board, plan, contract) == {"signal": 7}
    demand, = build_channel_graph(board, plan, contract).demands
    assert demand.allowed_layers == (1, 7, 2)
    contract.layer_policies[0].preferred_nets = ["other"]
    request, _ = _route_request(board, contract, plan, None, [], branch=True)
    assert request.layer_hints == {"signal": 7}
    demand, = build_channel_graph(board, plan, contract).demands
    assert demand.layer_costs[7] == 1.15


def test_filtered_override_and_contract_only_disable_legacy():
    board = _board()
    contract = Contractv2(layer_policies=[
        LayerOperationPolicyV2(layer_id=7, route_track="prefer_avoid", overflow_cost_multiplier=3,
                               preferred_nets=["priority"]),
        LayerOperationPolicyV2(layer_id=7, route_track="requires_validation", net_filter=["blocked"]),
    ])
    assert layer_cost_multiplier(board, contract, 7, "priority") == 1
    assert layer_cost_multiplier(board, contract, 7, "other") == 3
    assert 7 in routable_layers(board, contract, "other")
    assert 7 not in routable_layers(board, contract, "blocked")


def test_refresh_retains_search_evidence():
    evidence = dict(route_failures=[dict(net="signal", solve_status="search_exhausted")],
                    diff_pair_diagnostics=[dict(link_index=1, outcome="failed")],
                    ripup_rollback_reasons={"deadline": 1}, search_metrics={"s1_fallbacks": 1})
    output = RoutingOutputV2(result={}, feedback=evidence)
    _refresh_feedback(output, audit_board_v2(_board(), contract=Contractv2()))
    assert output.feedback.model_dump(include=set(evidence)) == evidence


def test_separator_proof_uses_authorized_minimum_width():
    from coopt_v2.protocol import NeckDownPolicyV2, NetClassV2, WidthProfileV2

    board = _board()
    board.active_copper_layers = [1]
    for part in board.components:
        part.locked = True
    board.geometry_regions.append(region("wall", "keepout", 4, -1, 6, 7, prohibit_types=["TRACK", "VIA"]))
    profile = WidthProfileV2(nominal_width_mm=.35,
                             neck_down=NeckDownPolicyV2(min_width_mm=.2, max_length_mm=1))
    contract = Contractv2(net_classes=[NetClassV2(name="power", nets=["signal"], width_mm=.4,
                                                  clearance_mm=.15, width_profile=profile)])
    graph = build_channel_graph(board, PlacementPlanV2.from_board(board), contract)
    assert graph.demands[0].width_mm == .35
    assert graph.proofs[0].demand_mm == .2
