from pathlib import Path

from coopt_v2.adapters import load_board_v2
from coopt_v2.eval import AuditReportV2, DecouplingAuditItem, audit_board_v2
from coopt_v2.eval.slice_benchmark import ARM_NAMES, build_boardc_vertical_slice, run_slice_benchmark
from coopt_v2.orchestrator.coopt_v2 import CounterfactualOrchestratorV2, accepts_trial, eligible_edge_passives
from coopt_v2.planner.placement import PlacementScorer, translate
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, ConflictWitness, Contractv2, EngineCapabilities, Feedbackv2,
    ModuleGroupV2, PlacementPlanV2, PlacementRequestV2, RoutingOutputV2, RoutingResultV2,
)
from cpco.eprj3.cli_bridge import LcedaCli


BOARDC = Path(__file__).resolve().parents[2] / "benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3"


def _decoupling(routed_pass=True):
    return DecouplingAuditItem(cap_ref="C1", target_ic="U1", target_pin="1", power_net="3V3_MCU",
                               pad_geom_dist_mm=1, max_dist_mm=2.5, max_routed_len_mm=3,
                               routed_path_len_mm=2 if routed_pass else None, geom_pass=True,
                               routed_pass=routed_pass)


def test_counterfactual_rejects_decoupling_regression():
    baseline = AuditReportV2(total_endpoints=8, connected_endpoints=4, endpoint_connectivity_ratio=0.5,
                             decoupling_reports=[_decoupling()], total_track_length_mm=20)
    regressed = baseline.model_copy(update={"connected_endpoints": 8, "endpoint_connectivity_ratio": 1,
                                            "decoupling_reports": [_decoupling(False)]})
    better = baseline.model_copy(update={"connected_endpoints": 8, "endpoint_connectivity_ratio": 1})
    assert regressed.lexicographic_key() < baseline.lexicographic_key()
    assert not accepts_trial(baseline, regressed)
    assert accepts_trial(baseline, better)
    assert not accepts_trial(better, better)


def test_same_witness_unlock_limits_passive_drift():
    board = BoardIRv2(components=[
        ComponentV2(id="a", designator="U1", x_mm=3, y_mm=3),
        ComponentV2(id="b", designator="C1", x_mm=6, y_mm=3),
        ComponentV2(id="c", designator="C2", x_mm=6, y_mm=5),
    ], board_outline_bbox=BBox2D.from_bounds((0, 0, 12, 12)))
    group = ModuleGroupV2(pack_id="module", members=["U1", "C1", "C2"], anchor_ref="U1",
                          core_locked_members=["C2"],
                          template_offsets_mm={"U1": (0, 0, 0), "C1": (3, 0, 0), "C2": (3, 2, 0)})
    contract = Contractv2(module_groups=[group])
    witness = ConflictWitness(witness_id="overflow", kind="channel_overflow", object_refs=["module"],
                              evidence_level="HEURISTIC_CONGESTION", region_bbox=BBox2D.from_bounds((5, 2, 7, 4)))
    assert not eligible_edge_passives(board, contract, witness, 1)
    unlock = eligible_edge_passives(board, contract, witness, 2)
    assert unlock == {"b"}
    start = PlacementPlanV2.from_board(board)
    grader = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
    assert not grader.legal(translate(start, {"b"}, 1.5, 0))
    assert grader.legal(translate(start, {"b"}, 2.0, 0), unlock)
    assert not grader.legal(translate(start, {"b"}, 2.01, 0), unlock)
    assert not grader.legal(translate(start, {"c"}, 1.5, 0), {"c"})
    group.allow_edge_fallback_elastic = False
    assert not eligible_edge_passives(board, contract, witness, 2)


def test_counterfactual_freezes_history_and_accepts_only_best(monkeypatch):
    from coopt_v2.orchestrator import coopt_v2

    board = BoardIRv2(components=[ComponentV2(id="c", designator="C1", x_mm=3, y_mm=3)])
    start = PlacementPlanV2.from_board(board)
    regresses = translate(start, {"c"}, 1, 0)
    improves = translate(start, {"c"}, 0, 1)
    witness = ConflictWitness(witness_id="congestion", kind="channel_overflow", object_refs=["n"],
                              evidence_level="HEURISTIC_CONGESTION", region_bbox=BBox2D.from_bounds((0, 0, 8, 8)))
    calls = []

    def evaluate(router, board, contract, plan, *args, previous=None, **kwargs):
        calls.append(previous)
        good = plan == improves
        audit = AuditReportV2(total_endpoints=8, connected_endpoints=8 if good or previous else 4,
                              endpoint_connectivity_ratio=1 if good or previous else 0.5,
                              decoupling_reports=[_decoupling(plan != regresses)],
                              total_track_length_mm=15 if good else 20)
        routes = RoutingResultV2(engine_name="improvement" if good else "start")
        return RoutingOutputV2(result=routes, feedback=Feedbackv2(witnesses=[witness])), audit

    def candidates(self, best, request, witness, counts, step, active):
        return [coopt_v2.Trial("bad", regresses, {"n"}), coopt_v2.Trial("good", improves, {"n"})]

    class Router:
        def describe(self):
            return EngineCapabilities(engine_name="test", engine_version="2.0", role="routing",
                                      supports_local_window=True)

    monkeypatch.setattr(coopt_v2, "route_and_audit", evaluate)
    monkeypatch.setattr(CounterfactualOrchestratorV2, "_candidates", candidates)
    result = CounterfactualOrchestratorV2(Router(), rounds=2).run(board, Contractv2(), start, target_nets=["n"])
    assert result.placement == improves
    assert result.routing.result.engine_name == "improvement"
    assert [trial["accepted"] for trial in result.trials] == [False, True]
    assert calls[0] is None and calls[1] == calls[2]
    assert not result.benders_cuts


def test_boardc_slice_original_and_perturbed_have_identical_pin_net_identity():
    baseline = load_board_v2(BOARDC)
    original = build_boardc_vertical_slice(baseline)
    stressed = build_boardc_vertical_slice(baseline, perturbed=True)
    assert original.placement != stressed.placement
    assert {"D1", "U1", "R1"} <= {a.designator for a, b in zip(original.placement.poses, stressed.placement.poses)
                                  if a != b}
    assert original.board.pin_net_identity() == stressed.board.pin_net_identity() == baseline.pin_net_identity()
    assert not stressed.contract.ambiguities
    for case in (original, stressed):
        assert audit_board_v2(case.board, case.placement, contract=case.contract).lexicographic_key()[0] == 0


def test_boardc_three_way_controlled_comparison(tmp_path):
    report = run_slice_benchmark(BOARDC, perturbed=True, out_dir=tmp_path, validate=bool(LcedaCli().executable))
    assert tuple(report["arms"]) == ARM_NAMES
    baseline, hpwl, coopt = report["arms"].values()
    assert coopt["pin_net_invariant"] and coopt["tier0"] == 0
    assert coopt["total_endpoints"] == baseline["total_endpoints"] == hpwl["total_endpoints"]
    assert coopt["score"] < min(baseline["score"], hpwl["score"])
    assert report["winner"] == ARM_NAMES[-1]
    if LcedaCli().executable:
        assert report["validation"]["error"] == 0
    assert (tmp_path / "winner.epcb2").exists()
