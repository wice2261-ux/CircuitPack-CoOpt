import json
from pathlib import Path

import pytest

from coopt_v2.adapters import load_board_v2
from coopt_v2.eval.auditor import AuditReportV2, audit_board_v2
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, EquityWaiver, NetClassV2, PadV2,
    PlacementPlanV2, RoutingResultV2,
)
from cpco.cli import main
from cpco.orchestrator import run_coopt_project
from cpco.llm.agent_loop import (
    compile_upstream_semantic_contract, create_shared_agent_client, review_downstream_audit,
)


def test_builtin_and_minimal_engine_selection():
    from cpco.engines import (
        CoOptV2PlacementEngine, CoOptV2RoutingEngine, MinimalPlacementEngine, MinimalRoutingEngine,
    )
    from cpco.spi import load_placement_engine, load_routing_engine

    assert isinstance(load_placement_engine("builtin"), CoOptV2PlacementEngine)
    assert isinstance(load_routing_engine("builtin"), CoOptV2RoutingEngine)
    assert isinstance(load_placement_engine("minimal"), MinimalPlacementEngine)
    assert isinstance(load_routing_engine("minimal"), MinimalRoutingEngine)


def test_keepout_feedback_steers_legalized_escape():
    from cpco.ir import BBox2D, BoardIR, ComponentInstance, ConstraintContract, KeepoutZone
    from cpco.orchestrator.metrics import evaluate_iteration
    from cpco.spi import (
        CongestionHotspot, PlacementRequest, RoutingFeedback, RoutingOutput, RoutingResult,
        load_placement_engine,
    )

    body = BBox2D(min_x_mm=-0.5, min_y_mm=-0.5, max_x_mm=0.5, max_y_mm=0.5)
    obstacle = BBox2D(min_x_mm=8, min_y_mm=8, max_x_mm=12, max_y_mm=12)
    board = BoardIR(
        project_name="Symmetric escape",
        board_outline_bbox=BBox2D(min_x_mm=0, min_y_mm=0, max_x_mm=20, max_y_mm=20),
        components=[
            ComponentInstance(id="free", designator="X1", x_mm=10, y_mm=10, courtyard_bbox=body),
            ComponentInstance(id="fixed", designator="X2", x_mm=3, y_mm=3, locked=True, courtyard_bbox=body),
        ],
        keepouts=[KeepoutZone(id="excluded", bbox=obstacle, prohibit_types=["COMPONENT"])],
    )
    contract = ConstraintContract()
    placer = load_placement_engine("builtin")
    baseline = placer.place(PlacementRequest(board=board, contract=contract))
    start = next(p for p in baseline.poses if p.comp_id == "free")
    # Request the opposite exit regardless of the solver's tie-breaking order.
    dx = -3.0 if start.x_mm >= 10 else 3.0
    feedback = RoutingFeedback(congestion_hotspots=[CongestionHotspot(
        bbox=obstacle, blocking_components=["X1"], push_vectors_mm={"X1": (dx, 0)},
    )])
    steered = placer.place(PlacementRequest(board=board, contract=contract, feedback=feedback))
    end = next(p for p in steered.poses if p.comp_id == "free")
    assert (end.x_mm - 10) * dx > 0
    empty = RoutingOutput(result=RoutingResult(engine_name="empty"), feedback=RoutingFeedback())
    for plan in (baseline, steered):
        metrics = evaluate_iteration(board, plan, empty, contract)
        assert metrics.keepout_violation_count == metrics.overlap_count == metrics.out_of_board_count == 0


def test_foreign_copper_observations_and_equity_docket():
    from coopt_v2.advisor import AdvisorConfig, TwoTierAdvisor, estimate_tokens
    from coopt_v2.advisor.engine import _EQUITY, _docket, blocking_nets_for_witness
    from coopt_v2.orchestrator.coopt_v2 import _observations
    from coopt_v2.protocol import (
        BoardIRv2, ComponentV2, Contractv2, NetClassV2, PadV2, PlacementPlanV2,
        RoutingOutputV2, RoutingResultV2, TrackV2, ViaV2,
    )

    board = BoardIRv2(components=[
        ComponentV2(id="chip", designator="U7", pads=[PadV2(pad_number="1", net="feed")])
    ])
    contract = Contractv2(net_classes=[
        NetClassV2(name="supply", nets=["feed"], width_mm=0.5, clearance_mm=0.2)
    ])
    track = TrackV2(id="crossing", net="clk", layer_id=1, width_mm=0.2,
                    start_x_mm=-5, start_y_mm=0, end_x_mm=5, end_y_mm=0)
    via = ViaV2(id="barrel", net="sense", x_mm=0.7, y_mm=0, drill_mm=0.3, diameter_mm=0.6)
    routing = RoutingResultV2(
        tracks=[track, track.model_copy(update={"id": "own", "net": "feed"})],
        vias=[via, via.model_copy(update={"id": "far", "net": "remote", "x_mm": 20})],
    )
    audit = AuditReportV2(unconnected_endpoints=["U7.1"], unrouted_nets=["feed"])
    witness, = _observations(board, contract, PlacementPlanV2.from_board(board),
                             RoutingOutputV2(result=routing), audit)
    ids, nets = blocking_nets_for_witness(board, routing, witness)
    assert witness.blocking_object_ids == ids == ["crossing", "barrel"]
    assert nets == ["clk", "sense"]
    other_layer = witness.model_copy(update={"layer_ids": [2]})
    assert blocking_nets_for_witness(board, routing, other_layer) == (["barrel"], ["sense"])
    docket = _docket(board, contract, witness, [], [], routing=routing, audit=audit)
    assert docket["blocking_nets"] == nets
    assert docket["unconnected"] == ["U7.1"]
    assert docket["allowed"]["allow_power_neck_down"] == ["supply"]
    assert estimate_tokens(docket) + estimate_tokens(_EQUITY) < 1000
    advisor = TwoTierAdvisor(AdvisorConfig(mode="rule"))
    waiver = advisor.issue_equity_waiver(board, contract, witness, [], routing=routing, audit=audit)
    assert waiver.waived_rule == "allow_power_neck_down" and not waiver.verified


def test_neck_down_preserves_clearance_and_rejects_unverified_or_unbounded_waivers():
    from coopt_v2.protocol import BoardIRv2, Contractv2, EquityWaiver, NetClassV2
    from coopt_v2.waivers import effective_contract

    board = BoardIRv2()
    nc = NetClassV2(name="wide", nets=["rail"], width_mm=0.6, clearance_mm=0.25)

    def compile_waiver(verified=True, **params):
        waiver = EquityWaiver(waiver_id="test", case_signature="cut", verified=verified,
                              target_refs=[nc.name], waived_rule="allow_power_neck_down",
                              parameters=params)
        contract = Contractv2(net_classes=[nc], equity_waivers=[waiver])
        return effective_contract(board, contract)

    compiled = compile_waiver(min_width_mm=0.18, max_length_mm=1.2, min_clearance_mm=0)
    assert Contractv2.model_validate(compiled.model_dump()) == compiled
    assert compiled.preserve_schematic_pins is True
    assert compiled.net_classes[0].clearance_mm == nc.clearance_mm
    profile = compiled.net_classes[0].width_profile
    assert profile.nominal_width_mm == nc.width_mm and profile.enforcement == "strict"
    neck = profile.neck_down
    assert (neck.min_width_mm, neck.max_length_mm) == (0.18, 1.2)
    assert neck.scope == "pad_entry" and neck.min_clearance_mm is None
    assert effective_contract(board, compiled) == compiled
    assert nc.width_profile is None
    for invalid in (dict(verified=False), dict(min_width_mm=0.14), dict(min_width_mm=0.51),
                    dict(max_length_mm=0.19), dict(max_length_mm=1.51), dict(max_length_mm=True)):
        assert compile_waiver(**invalid).net_classes == [nc]


def _agent_case(pitch=0.65):
    part = ComponentV2(id="chip", designator="X42", x_mm=3, y_mm=3, pads=[
        PadV2(pad_number="1", pad_id="a", net="arbitrary", width_mm=.2, height_mm=.2),
        PadV2(pad_number="2", pad_id="b", net="sense", width_mm=.2, height_mm=.2, rel_x_mm=pitch),
    ])
    return BoardIRv2(components=[part]), Contractv2(net_classes=[
        NetClassV2(name="feed", nets=["arbitrary"], width_mm=.4, clearance_mm=.15),
    ])


def test_rule_pitch_boundary():
    client, _ = create_shared_agent_client("rule")
    for pitch, expected in ((.5, True), (.65, True), (.6501, False)):
        board, base = _agent_case(pitch)
        contract, _, _, _ = compile_upstream_semantic_contract(board, base, mode="rule", client=client)
        profile = contract.net_classes[0].width_profile
        assert bool(profile and profile.neck_down) is expected
        assert base.net_classes[0].width_profile is None


def test_upstream_api_validates_targets_and_usage():
    patch = {
        "preserve_schematic_pins": False,
        "spatial_locks": [{"comp_ref": "ghost", "lock_type": "fixed"}],
        "decoupling_max_dist_mm": {"no_such_net": 2},
        "net_class_neck_down": [{"net_class_name": "feed", "min_width_mm": None}, "unknown", "feed"],
    }
    client, _ = create_shared_agent_client("api", responder=lambda payload: {
        "choices": [{"message": {"content": json.dumps(patch)}}],
        "usage": {"prompt_tokens": 103, "completion_tokens": 27, "total_tokens": 130},
    })
    contract, record, changes, warnings = compile_upstream_semantic_contract(
        *_agent_case(), mode="api", client=client,
    )
    assert record.estimated is False
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (103, 27, 130)
    assert contract.preserve_schematic_pins is True and not contract.spatial_locks
    assert len(changes) == 1 and contract.net_classes[0].width_profile.neck_down.min_width_mm == .2
    assert all(name in " ".join(warnings) for name in ("ghost", "no_such_net", "unknown"))


def test_upstream_harness_matches_digest(tmp_path):
    client, _ = create_shared_agent_client("harness")
    board, base = _agent_case()
    kwargs = dict(mode="harness", client=client, harness_dir=tmp_path)
    assert not compile_upstream_semantic_contract(board, base, **kwargs)[1].applied
    prompt, = tmp_path.glob("upstream_constraints-*.prompt.json")
    assert json.loads(prompt.read_text(encoding="utf-8"))["payload"]["components"][0]["ref"] == "X42"
    patch = prompt.with_name(prompt.name.replace(".prompt.", ".patch."))
    patch.write_text(json.dumps({"net_class_neck_down": ["feed"]}), encoding="utf-8")
    contract, record, _, _ = compile_upstream_semantic_contract(board, base, **kwargs)
    assert record.applied and contract.net_classes[0].width_profile.neck_down.max_length_mm == 1


def test_downstream_clean_and_validation_veto():
    board, base = _agent_case()
    client, _ = create_shared_agent_client("rule")
    audit = AuditReportV2(connected_endpoints=2, total_endpoints=2, manufacturing_status="resolved")
    for errors, expected in ((0, "approve"), (1, "escalate_to_human")):
        decision, _, revised = review_downstream_audit(
            board, PlacementPlanV2.from_board(board), RoutingResultV2(), base, audit,
            mode="rule", client=client, validation_errors=errors,
        )
        assert decision.verdict == expected and revised is None


def test_downstream_scopes_revisions_to_residual_pad():
    board, base = _agent_case()
    board.components[0].pads[1].pad_number = "1"
    audit = AuditReportV2(connected_endpoints=1, total_endpoints=2,
                          endpoint_connectivity_ratio=.5, unconnected_endpoints=["X42.1/a"])
    for mode in ("rule", "api"):
        client, _ = create_shared_agent_client(mode, responder=lambda payload: {
            "verdict": "revise_constraints", "net_class_neck_down": ["ghost", "feed"],
            "relax_rigid_groups": ["ghost"], "allow_extra_diff_vias": ["ghost"],
        })
        decision, record, revised = review_downstream_audit(
            board, PlacementPlanV2.from_board(board), RoutingResultV2(), base, audit, mode=mode, client=client,
        )
        assert decision.verdict == "revise_constraints" and record.applied
        assert decision.net_class_neck_down == ["feed"] and not base.equity_waivers
        waiver, = revised.equity_waivers
        assert isinstance(waiver, EquityWaiver) and waiver.verified
        assert waiver.waived_rule == "allow_power_neck_down" and waiver.target_refs == ["feed"]



_PROJECT = Path(__file__).resolve().parents[1] / "benchmarks/boards/BoardA_USB_Power/BoardA_USB_Power.eprj3"


def _assert_connected(report):
    assert report["engine_backend"] == "coopt_v2"
    assert report["tier0_violations"] == 0
    assert report["connected_endpoints"] == report["total_endpoints"] == 51
    assert report["pin_net_invariant"] is True


def test_real_board_off():
    report = run_coopt_project(_PROJECT, agent_mode="off", repour_mode="off")
    _assert_connected(report.model_dump())
    assert report.agent_loop is None


def test_real_board_api(tmp_path):
    calls = []

    def responder(payload):
        calls.append(payload)
        if "available_revisions" in payload:
            patch = {"verdict": "approve"}
        elif "choices" in payload:
            patch = {"case": payload["case"], "try_first": payload["choices"][0]["id"]}
        else:
            patch = {}
        return {"choices": [{"message": {"content": json.dumps(patch)}}],
                "usage": {"prompt_tokens": 83, "completion_tokens": 11, "total_tokens": 94}}

    report = run_coopt_project(_PROJECT, out_dir=tmp_path, agent_mode="api", repour_mode="off",
                               llm_responder=responder, emit_report_html=False)
    _assert_connected(report.model_dump())
    summary = report.agent_loop
    assert "unverified_manufacturing" in report.release_blocking_reasons
    assert summary["downstream_verdict"] == "escalate_to_human"
    assert summary["estimated"] is False
    # Upstream + downstream always run; midstream runs only when Stage 2 hits a conflict.
    assert summary["total_api_calls"] == len(calls) >= 2
    assert {s["stage"] for s in summary["stages"] if s["calls"]} >= {"upstream_constraints", "downstream_review"}
    assert all(not s["estimated"] for s in summary["stages"] if s["calls"])
    assert [summary[k] for k in ("total_prompt_tokens", "total_completion_tokens", "total_tokens")] == [
        len(calls) * n for n in (83, 11, 94)
    ]
    assert "components" in calls[0] and "available_revisions" in calls[-1]
    pcb = Path(report.writeback_pcb_path)
    assert pcb.parent == tmp_path and pcb.is_file()
    written = load_board_v2(pcb)
    assert any(t.id.startswith("cpco_t_") for t in written.tracks)
    assert {t.id for t in written.tracks} == {t.id for t in report.iterations[report.best_iteration].routing.tracks}
    audit = audit_board_v2(written, baseline_board=load_board_v2(_PROJECT))
    assert audit.pin_net_invariant and audit.connected_endpoints == audit.total_endpoints == 51


def test_real_board_cli_rule(tmp_path, capsys):
    assert main(["coopt", str(_PROJECT), "--agent-mode", "rule", "--repour", "off",
                 "--out-dir", str(tmp_path), "--no-report", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    _assert_connected(report)
    assert "unverified_manufacturing" in report["release_blocking_reasons"]
    assert report["agent_loop"]["downstream_verdict"] == "escalate_to_human"
    assert report["report_html_path"] is None and not (tmp_path / "report.html").exists()


@pytest.mark.parametrize("soft_hints", [False, True], ids=["unchanged", "soft-hints"])
def test_run_coopt_project_propagates_and_summarizes_midstream_advisor(monkeypatch, soft_hints):
    from coopt_v2.orchestrator import coopt_v2
    from coopt_v2.protocol import BBox2D, ConflictWitness

    calls = []

    def responder(payload):
        calls.append(payload)
        patch = {}
        if "choices" in payload:
            patch = {"case": payload["case"], "try_first": payload["choices"][0]["id"]}
        elif "available_revisions" in payload:
            patch = {"verdict": "approve"}
        elif soft_hints:
            group = next(g for g in payload["module_groups"] if g["mode"] == "rigid")
            patch = {
                "module_groups": [{"pack_id": group["pack_id"], "mode": "elastic"}],
                "zone_hints": [{"hint_id": "test-edge", "targets": [group["pack_id"]], "preferred_zone": "WEST"}],
            }
        prompt = 61 if "choices" in payload else 37
        return {"choices": [{"message": {"content": json.dumps(patch)}}],
                "usage": {"prompt_tokens": prompt, "completion_tokens": 13, "total_tokens": prompt + 13}}

    def run(self, board, contract, placement, *, initial_routing, initial_audit, advisor, **kwargs):
        assert advisor is not None
        assert initial_routing is not None and initial_audit is not None
        assert placement == PlacementPlanV2.from_board(board)
        if soft_hints:
            assert any(h.hint_id == "test-edge" for h in contract.zone_hints)
        witness = ConflictWitness(
            witness_id="terminal:R1.1", kind="unconnected_endpoint", object_refs=["R1.1"],
            evidence_level="OBSERVED_GEOM_VIOLATION", region_bbox=BBox2D.from_bounds((0, 0, 1, 1)),
        )
        choices = [{"id": "a", "action": "reroute_branch"}, {"id": "b", "action": "port_channel_preview"}]
        assert advisor.rank_stagnation_choices(witness, repeat_count=2, choices=choices) == "a"
        return coopt_v2.CoOptResult(placement, initial_routing, initial_audit, contract=contract)

    # Exercise BoardC baseline reuse without requiring native pour support.
    project = _PROJECT.parents[1] / "BoardC_IMU_4L/BoardC_IMU_4L.eprj3"
    monkeypatch.setattr(coopt_v2, "large_preview", lambda board, mode: True)
    monkeypatch.setattr(coopt_v2.CounterfactualOrchestratorV2, "run", run)
    report = run_coopt_project(project, agent_mode="api", repour_mode="off", time_budget_s=1,
                               llm_responder=responder, emit_report_html=False)
    summary = report.agent_loop
    if soft_hints:
        group_change, zone_change = summary["upstream_changes"]
        assert group_change.startswith("module_group:") and group_change.endswith("->elastic")
        assert zone_change == "zone_hint:test-edge(WEST)"
    else:
        assert not summary["upstream_changes"]
    mid, = [stage for stage in summary["stages"] if stage["stage"].startswith("midstream_")]
    assert mid["stage"] == "midstream_l1_rank" and mid["calls"] == 1
    assert mid["estimated"] is summary["estimated"] is False
    assert (mid["prompt_tokens"], mid["completion_tokens"], mid["total_tokens"]) == (61, 13, 74)
    assert summary["total_api_calls"] == len(calls) == 3
    assert summary["total_tokens"] == 50 + 74 + 50


def test_small_preview_keeps_better_derived_baseline(monkeypatch):
    from coopt_v2.orchestrator import coopt_v2
    from coopt_v2.protocol import RoutingOutputV2

    def worse_trial(self, board, contract, placement, **kwargs):
        assert "initial_routing" not in kwargs
        routing = RoutingOutputV2(result=RoutingResultV2())
        audit = audit_board_v2(board, placement, routing.result, contract)
        audit.pin_net_invariant = False
        return coopt_v2.CoOptResult(placement, routing, audit, contract=contract)

    project = _PROJECT.parents[1] / "BoardB_MCU_Base/BoardB_MCU_Base.eprj3"
    monkeypatch.setattr(coopt_v2.CounterfactualOrchestratorV2, "run", worse_trial)
    report = run_coopt_project(project, repour_mode="off", time_budget_s=2, emit_report_html=False)
    assert report.pin_net_invariant and report.tier0_violations == 0
    assert report.best_metrics.total_track_length_mm == report.baseline_metrics.total_track_length_mm


def test_midstream_api_conflict_invocation():
    from coopt_v2.eval.ablation import build_clock_escape
    from coopt_v2.orchestrator.coopt_v2 import CounterfactualOrchestratorV2
    from coopt_v2.router import resolve_routing_engine
    from cpco.llm.agent_loop import summarize_midstream_advisor

    calls = []

    def responder(payload):
        calls.append(payload)
        if "choices" in payload:
            patch = {"case": payload["case"], "try_first": payload["choices"][0]["id"]}
        else:
            patch = {
                "waive_rule": "allow_bottom_layer_escape",
                "target_refs": ["R1"],
                "rationale": "flex neck needs bottom escape",
            }
        return {"choices": [{"message": {"content": json.dumps(patch)}}],
                "usage": {"prompt_tokens": 61, "completion_tokens": 13, "total_tokens": 74}}

    _, advisor = create_shared_agent_client("api", responder=responder)
    req = build_clock_escape()
    loop = CounterfactualOrchestratorV2(resolve_routing_engine("rust"), rounds=1, candidate_limit=2)
    result = loop.run(req.board, req.contract, req.previous_placement,
                      target_nets=req.target_nets, advisor=advisor, trial_budget=3)
    stages, _ = summarize_midstream_advisor(advisor, "api")
    assert len(calls) >= 1 and result.advisor_decisions
    assert any(s.stage.startswith("midstream_") and s.calls >= 1 for s in stages)
    assert all(not s.estimated for s in stages if s.calls)
    assert sum(s.total_tokens for s in stages) == len(calls) * 74
