"""Joint pose regression shared with the Rust paired router."""
from pathlib import Path

from coopt_v2.eval import audit_board_v2
from coopt_v2.orchestrator import CounterfactualOrchestratorV2
from coopt_v2.placer import CPSATPlacementEngineV2, cpsat_placer
from coopt_v2.planner.placement import PlacementScorer, PortChannelPlacerV2, rotate_component, translate
from coopt_v2.planner.topology import port_face_misalignments
from coopt_v2.protocol import PlacementPlanV2, PlacementRequestV2, RoutingRequestV2
from coopt_v2.router.rust_router import RustRoutingEngineV2


def _request():
    return RoutingRequestV2.model_validate_json(Path(__file__).with_name("m5_joint_pose.json").read_bytes())


def test_joint_pose():
    req = _request()
    board, contract = req.board, req.contract
    plan = PlacementPlanV2.from_board(board)
    assert audit_board_v2(board, contract=contract).lexicographic_key()[0] == 0
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
    assert not scorer.legal(rotate_component(plan, "A", 180))
    shifted = translate(plan, {"A"}, .8, 0)
    assert scorer.legal(shifted) and port_face_misalignments(board, shifted, contract) == 1

    class NoPreview(PortChannelPlacerV2):
        def place(self, request):
            return request.previous_placement

    result = CounterfactualOrchestratorV2(RustRoutingEngineV2(), NoPreview(), rounds=1).run(
        board, contract, time_budget_s=5)
    assert any(t["action"] == "translate_and_rotate_component" and t["accepted"]
               for t in result.trials), result.trials
    assert result.audit.lexicographic_key()[:2] == (0, 0)
    assert result.audit.diff_pair_reports[0].flow_chain_pass


def test_port_face(monkeypatch):
    req = _request()
    board, contract = req.board, req.contract
    src, dst = board.components
    src.x_mm = 2.4
    dst.locked = False
    dst.angle_deg = 180
    assert port_face_misalignments(board, None, contract) == 1
    # Tie the base objective at fixed centres. Turning both by 180 preserves
    # transverse order and changes only which side of the source faces the link.
    monkeypatch.setattr(cpsat_placer, "objective_terms", lambda *args, **kwargs: [])
    plan = CPSATPlacementEngineV2().place(PlacementRequestV2(
        board=board, contract=contract, previous_placement=PlacementPlanV2.from_board(board)))
    assert port_face_misalignments(board, plan, contract) == 0
    assert audit_board_v2(board, plan, contract=contract).lexicographic_key()[0] == 0
