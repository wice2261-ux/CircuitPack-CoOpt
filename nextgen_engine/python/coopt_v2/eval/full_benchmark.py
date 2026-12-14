"""Full-board placement, routing and independent serialized-board acceptance checks."""

import hashlib
import json
from math import isfinite
from pathlib import Path
from time import monotonic

from .._timing import measure, profile_run
from ..adapters import load_board_v2, writeback_v2
from ..adapters.eprj3_v2 import resolve_project_files
from ..orchestrator.coopt_v2 import CounterfactualOrchestratorV2, complete as is_complete
from ..placer.alignment import apply_tex_box_glue_alignment
from ..planner.placement import HPWLOnlyPlacerV2, PlacementScorer, PortChannelPlacerV2
from ..protocol import Contractv2, assert_capabilities_compatible, resolve_effective_rules
from ..protocol.spi import ContractMode
from ..router import resolve_routing_engine
from ._benchmark import validate_output
from .auditor import audit_board_v2
from .place_benchmark import build_placement_request


def _placer(name):
    if name == "cpsat":
        from ..placer.cpsat_placer import CPSATPlacementEngineV2

        return CPSATPlacementEngineV2()
    if name == "hpwl":
        return HPWLOnlyPlacerV2()
    if name == "port_channel":
        return PortChannelPlacerV2()
    raise ValueError(f"Unknown placer {name!r}")


def _placement_region(region):
    """Avoid stranding terminals in track exclusions during placement only."""
    flags = set(map(str.upper, region.prohibit_types))
    if region.kind == "keepout" and "TRACK" in flags and "COMPONENT" not in flags:
        return region.model_copy(update={"prohibit_types": [*region.prohibit_types, "COMPONENT"]})
    return region


def run_full_benchmark(project, *, placer="cpsat", router="auto", mode="optimize", rounds=3,
                       time_budget_s=30.0, out_dir=None, validate=False, advisor="off", intents=(), emit_html=False,
                       contract_mode: ContractMode = "fixture_assisted", explicit_contract: Contractv2 | None = None):
    with profile_run() as timing:
        return _run(project, placer, router, mode, rounds, time_budget_s, out_dir,
                    validate, advisor, intents, emit_html, timing, contract_mode, explicit_contract)


def _run(project, placer, router, mode, rounds, time_budget_s, out_dir, validate, advisor, intents, emit_html, timing,
         contract_mode, explicit_contract):
    wall_start = monotonic()
    if rounds < 0 or not isfinite(time_budget_s) or time_budget_s <= 0:
        raise ValueError("Expected non-negative rounds and a positive finite time budget")
    project = Path(project)
    placement_engine, routing_engine = _placer(placer), resolve_routing_engine(router)
    with measure("source_load_ms"):
        source_board = load_board_v2(project)
    with measure("rule_resolve_ms"):
        request = build_placement_request(source_board, mode=mode, contract_mode=contract_mode,
                                          explicit_contract=explicit_contract)
        board, contract = request.board, request.contract
        rules = resolve_effective_rules(board, contract)
        if rules.rule_conflicts:
            raise ValueError(", ".join(rules.rule_conflicts))
    for engine in (placement_engine, routing_engine):
        assert_capabilities_compatible(engine.describe(), board, contract)

    source_audit = audit_board_v2(source_board, contract=contract)
    start = monotonic()
    request.time_budget_s = time_budget_s / 3
    regions = [_placement_region(region) for region in board.geometry_regions]
    request = request.model_copy(update={"board": board.model_copy(update={"geometry_regions": regions})})
    scorer = PlacementScorer(request)
    seed_warnings = []
    # Local search accepts only legal steps. Overlapping inputs (e.g. BoardA)
    # and fresh packing need a feasible starting point before these moves.
    try:
        if placer != "cpsat" and (mode == "fresh" or not scorer.legal(request.previous_placement)):
            seed = _placer("cpsat").place(request)
            request.previous_placement = seed
            seed_warnings = ["Used CP-SAT to produce a legal starting placement for local search.", *seed.warnings]
        try:
            placed = placement_engine.place(request)
        except ValueError:
            if regions == board.geometry_regions:
                raise
            request.board = board
            scorer = PlacementScorer(request)
            placed = placement_engine.place(request)
    except ValueError as exc:
        from ..placer.cpsat_placer import NoLegalPlacement

        if not isinstance(exc, NoLegalPlacement) or not source_audit.lexicographic_key()[0] or mode == "fresh":
            raise
        # Locked defects can make every globally clean placement infeasible.
        # All routing proposals still pass the full source-relative audit.
        request.board = board
        scorer = PlacementScorer(request)
        placed = request.previous_placement
        seed_warnings.append("No clean placement seed. Retaining the input under source defect isolation.")
    aligned = apply_tex_box_glue_alignment(board, placed, contract, scorer=scorer)
    timing["placement_ms"] = (monotonic() - start) * 1000
    loop = CounterfactualOrchestratorV2(routing_engine, placement_engine, rounds=rounds, polish=True)
    agent = None
    if advisor != "off":
        from ..advisor import AdvisorConfig, TwoTierAdvisor

        agent = TwoTierAdvisor(AdvisorConfig(mode=advisor, design_intents=list(intents)))
    winner = loop.run(board, contract, aligned, advisor=agent, capture_snapshots=emit_html, source_audit=source_audit,
                      time_budget_s=max(0.001, time_budget_s - (monotonic() - wall_start)))
    contract = winner.contract
    elapsed = round((monotonic() - wall_start) * 1000)
    # Compare against the retained source, before routing cleanup. A known
    # defect can survive a partial solution only at its original identity.
    changes = winner.audit.compare_defects(source_audit)
    if (changes.new or changes.worsened or not winner.audit.pin_net_invariant
            or winner.audit.preserved_feature_violations or winner.audit.locked_copper_violations):
        raise ValueError(f"Unsafe PCB writeback: {len(changes.new)} new, {len(changes.worsened)} worsened defects")

    folder = Path(out_dir or Path("outputs/coopt-v2") / project.stem)
    folder.mkdir(parents=True, exist_ok=True)
    source = resolve_project_files(project)["pcb_path"] if project.suffix.lower() == ".eprj3" else project
    output = folder / "winner.epcb2"
    candidate = folder / "winner.candidate.epcb2"
    if source.resolve() in {output.resolve(), candidate.resolve()} or candidate.is_symlink():
        raise ValueError("Choose a different output directory to preserve the input PCB")
    with measure("writeback_reload_ms"):
        writeback_v2(source, winner.placement, winner.routing.result, candidate, clear_unlocked_fills=True)
        reloaded = load_board_v2(candidate)
    audit = audit_board_v2(reloaded, contract=contract, baseline_board=board,
                           rigid_edge_unlocks=winner.rigid_edge_unlocks)
    score = audit.lexicographic_key()
    expected, observed = winner.audit.semantic_digest(), audit.semantic_digest()
    if expected != observed:
        changed = sorted(key for key in expected if expected[key] != observed.get(key))
        raise ValueError(f"Serialized PCB failed semantic verification: {changed}")
    complete = winner.best_complete is not None and is_complete(audit)
    if complete:
        winner.routing.feedback.solve_status = "feasible"
    candidate.replace(output)
    # The standalone adapter derives this display label from the file name.
    audit.project_name = output.stem

    contract_data = contract.model_dump(mode="json")
    contract_bytes = json.dumps(contract_data, sort_keys=True, separators=(",", ":")).encode()
    report = dict(
        project=board.project_name, components=len(board.components), nets=len(board.nets), contract_mode=contract_mode,
        effective_rule_digest=rules.effective_rule_digest, contract_digest=hashlib.sha256(contract_bytes).hexdigest(),
        layers=board.copper_layer_count, mode=mode, rounds=rounds, time_budget_s=time_budget_s,
        placer=placer, router=routing_engine.describe().engine_name, elapsed_ms=elapsed,
        defect_diff=changes.model_dump(mode="json"),
        solution_class="BestComplete" if complete else "BestSafePartial",
        solution_states=winner.solution_states(), hotspot_schedule=winner.scheduling,
        tier0=score[0], tier1=score[1], score=score, pin_net_invariant=audit.pin_net_invariant,
        connected_endpoints=audit.connected_endpoints, total_endpoints=audit.total_endpoints,
        net_routed_ratio=audit.net_routed_ratio, track_length_mm=audit.total_track_length_mm, vias=audit.via_count,
        written_pcb=str(output), audit=audit.model_dump(mode="json"), contract=contract_data,
        rigid_edge_unlocks=sorted(winner.rigid_edge_unlocks), counterfactual_trials=winner.trials,
        routing_metrics=winner.routing.result.metrics, feedback=winner.routing.feedback.model_dump(mode="json"),
        warnings=seed_warnings + winner.placement.warnings,
    )
    if agent:
        report.update(advisor=advisor, design_intents=list(intents),
                      advisor_decisions=[item.model_dump(mode="json") for item in winner.advisor_decisions],
                      equity_waivers=[item.model_dump(mode="json") for item in winner.equity_waivers])
    if emit_html:
        from ..viz import build_v2_report_payload, render_coopt_v2_report_html

        payload = build_v2_report_payload(board, contract, winner)
        (folder / "report_v2_payload.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        render_coopt_v2_report_html(payload, folder / "report_v2.html")
    if validate:
        validate_output(output, report)
    (folder / "audit.json").write_text(audit.model_dump_json(indent=2), encoding="utf-8")
    timing["total_wall_ms"] = (monotonic() - wall_start) * 1000
    report["timing_profile_ms"] = timing
    (folder / "coopt_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_full_benchmark(report):
    lines = [
        "{project} | {layers}L | {components} components | {nets} nets | {placer} + {router} | {elapsed_ms} ms",
        "Tier 0 {tier0} | Tier 1 {tier1} | pins invariant {pin_net_invariant} | "
        "endpoints {connected_endpoints}/{total_endpoints} | nets fully routed {net_routed_ratio:.2%} | "
        "{track_length_mm:.3f} mm | {vias} vias",
        "PCB {written_pcb}",
    ]
    lines = [line.format(**report) for line in lines] + report["contract"]["notes"] + report["warnings"]
    if "validation" in report:
        summary = report["validation"]
        lines.append(f"lceda-pro format validate --lenient · {summary['error']} errors, "
                     f"{summary.get('warning', 0)} warnings")
    if "validation_error" in report:
        lines.append(f"lceda-pro validation failed · {report['validation_error']}")
    return "\n".join(lines)

