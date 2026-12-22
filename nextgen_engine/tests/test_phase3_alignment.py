"""Placement polishing and persistent conflict integration."""

import pytest

from coopt_v2.eval import AuditReportV2, audit_board_v2
from coopt_v2.orchestrator import coopt_v2
from coopt_v2.placer.alignment import apply_tex_box_glue_alignment, optical_alignment_score
from coopt_v2.planner.placement import PlacementScorer, translate
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, ConflictWitness, Contractv2, DecouplingV2Constraint, EngineCapabilities,
    Feedbackv2, PadV2, PlacementPlanV2, PlacementRequestV2, RoutingOutputV2, RoutingResultV2, TrackV2, TypedEndpointRef,
)


def _array(target_y):
    def part(ref, x, y):
        return ComponentV2(id=ref, designator=ref, x_mm=x, y_mm=y,
                           pads=[PadV2(pad_number="1", net="VCC", width_mm=.2, height_mm=.2)])

    def endpoint(ref):
        return TypedEndpointRef(comp_id=ref, designator=ref, pad_number="1", net="VCC")

    board = BoardIRv2(board_outline_bbox=BBox2D.from_bounds((0, 0, 20, 20)), components=[
        part("C1", 3, 5), part("C2", 4, 5.3), part("C3", 8, 5.6), part("U1", 3, target_y),
    ])
    contract = Contractv2(decoupling=[DecouplingV2Constraint(
        cap_ref="C1", target_ic="U1", target_pin="1", power_net="VCC",
        cap_endpoint=endpoint("C1"), target_endpoint=endpoint("U1"),
    )])
    return board, contract, PlacementPlanV2.from_board(board)


def test_glue_improves_baseline_and_spacing():
    board, contract, start = _array(7)
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
    aligned = apply_tex_box_glue_alignment(board, start, contract, scorer=scorer)
    assert optical_alignment_score(board, aligned, contract) > optical_alignment_score(board, start, contract)
    assert [p.y_mm for p in aligned.poses[:3]] == pytest.approx([5.3] * 3)
    assert [p.x_mm for p in aligned.poses[:3]] == pytest.approx([3, 5.5, 8])
    assert scorer.legal(aligned)
    assert scorer.hpwl(scorer.positions(aligned)) <= scorer.hpwl(scorer.positions(start))
    report = audit_board_v2(board, aligned, contract=contract)
    assert report.lexicographic_key()[0] == 0
    assert report.decoupling_reports[0].pad_geom_dist_mm == pytest.approx(1.7)


def test_alignment_rejects_even_passing_decoupling_regression():
    board, contract, start = _array(3)
    # HPWL decreases, yet the capacitor would move from 2 to 2.3 mm away.
    assert apply_tex_box_glue_alignment(board, start, contract) == start


def test_polish_rechecks_frozen_route_copper():
    board, contract, start = _array(7)
    routes = RoutingResultV2(tracks=[TrackV2(
        id="signal", net="data", layer_id=1, start_x_mm=5.5, end_x_mm=5.5,
        start_y_mm=4, end_y_mm=6, width_mm=.2,
    )])
    baseline = audit_board_v2(board, start, routes, contract)
    assert baseline.lexicographic_key()[0] == 0

    class Router:
        def describe(self):
            return EngineCapabilities(engine_name="test", engine_version="1", role="routing",
                                      supports_local_window=True, supports_typed_endpoints=True)

    result = coopt_v2.CounterfactualOrchestratorV2(Router(), rounds=0, polish=True).run(
        board, contract, start, initial_audit=baseline, initial_routing=RoutingOutputV2(result=routes),
    )
    assert result.placement == start
    assert result.trials[0]["action"] == "tex_box_glue"
    assert not result.trials[0]["accepted"]


def test_joint_window_retains_proven_blocking_poses(monkeypatch):
    board = BoardIRv2(board_outline_bbox=BBox2D.from_bounds((0, 0, 50, 20)), components=[
        ComponentV2(id=str(i), designator=f"R{i}", x_mm=x, y_mm=5)
        for i, x in enumerate((3, 5, 7, 9, 11, 13, 45))
    ])
    initial = PlacementPlanV2.from_board(board)
    proof = ConflictWitness(witness_id="cut", kind="channel_overflow", evidence_level="CAPACITY_CUT_PROOF",
                            object_refs=["n"], blocking_comp_ids=["0", "1"],
                            region_bbox=BBox2D.from_bounds((3, 4, 5, 6)))
    calls = []

    class Engine:
        def describe(self):
            return EngineCapabilities(engine_name="test", engine_version="1", role="both",
                                      supports_local_window=True, supports_benders_cuts=True)

        def place(self, request):
            calls.append(request)
            return translate(initial, {"0", "1"}, 0, 1)

    def evaluate(*args, **kwargs):
        return RoutingOutputV2(result=RoutingResultV2()), AuditReportV2()

    monkeypatch.setattr(coopt_v2, "route_and_audit", evaluate)
    result = coopt_v2.CounterfactualOrchestratorV2(Engine(), Engine(), rounds=1).run(
        board, Contractv2(), initial, target_nets=["n"], initial_audit=AuditReportV2(total_endpoints=1),
        initial_routing=RoutingOutputV2(result=RoutingResultV2(), feedback=Feedbackv2(witnesses=[proof])),
    )
    request, = calls
    assert request.local_window.min_x_mm <= 3
    assert 13 <= request.local_window.max_x_mm < 45
    assert request.benders_cuts[0].blocking_poses == {"0": (3, 5, 0), "1": (5, 5, 0)}
    assert result.trials[0]["action"] == "joint_window_cpsat"
    assert result.trials[0]["accepted"]
