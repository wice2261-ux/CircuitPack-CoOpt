"""Full-board placement benchmark with independent in-memory and writeback audits."""

import json
from pathlib import Path
from random import Random
from time import monotonic

from ..adapters import load_board_v2, resolve_contract_v2, writeback_v2
from ..adapters.eprj3_v2 import resolve_project_files
from ..planner.placement import PlacementScorer, movable_blocks, translate
from ..planner.topology import evaluate_port_inversions
from ..protocol import (
    BoardIRv2, Contractv2, PlacementPlanV2, PlacementRequestV2, RoutingResultV2, assert_capabilities_compatible,
)
from ..protocol.rules import RunPolicyV2
from ..protocol.spi import ContractMode
from ._benchmark import clear_unlocked_routing, usb_pair, validate_output
from .auditor import audit_board_v2


def build_placement_request(project, *, mode=None, scramble=False, run_policy=None, retention=None,
                            evidence_policy=None, contract_mode: ContractMode = "fixture_assisted",
                            explicit_contract: Contractv2 | None = None):
    """Resolve design intent and prepare the working board under the selected run policy."""
    if contract_mode not in ("fixture_assisted", "generic"):
        raise ValueError(f"Unknown contract mode {contract_mode!r}")
    source = project if isinstance(project, BoardIRv2) else load_board_v2(project)
    contract = explicit_contract if explicit_contract is not None else resolve_contract_v2(source)[0]
    defaults = RunPolicyV2.model_validate(run_policy) if run_policy is not None else contract.run_policy
    mode = defaults.placement_mode if mode is None else mode
    policy = RunPolicyV2(
        placement_mode=mode,
        routing_retention=defaults.routing_retention if retention is None else retention,
        evidence_policy=defaults.evidence_policy if evidence_policy is None else evidence_policy,
    )
    if scramble and mode != "fresh":
        raise ValueError("--scramble requires --mode fresh")
    board = clear_unlocked_routing(source, retention=policy.routing_retention, evidence_policy=policy.evidence_policy)
    if explicit_contract is not None:
        contract, _ = resolve_contract_v2(board, explicit_contract)
    contract.run_policy = policy
    if contract_mode == "fixture_assisted":
        contract = _fixture_contract(board, contract)
    start = PlacementPlanV2.from_board(board)
    if scramble:
        rng = Random(42)
        x0, y0, x1, y1 = board.board_outline_bbox.bounds
        for _, members in movable_blocks(board, contract):
            ref = next(p for p in start.poses if p.comp_id == min(members))
            start = translate(start, members, (x0 + x1) / 2 + rng.uniform(-0.5, 0.5) - ref.x_mm,
                              (y0 + y1) / 2 + rng.uniform(-0.5, 0.5) - ref.y_mm)
    return PlacementRequestV2(board=board, contract=contract, previous_placement=start, mode=mode)


def _fixture_contract(board, contract):
    # The legacy grouping heuristic puts all of BoardB in a single pack with H2
    # and groups overlapping USB1/U9 on BoardA. Only sensor packs are templates
    # in this benchmark. Retain the other groups for floorplanning hints.
    for group in contract.module_groups:
        if not group.pack_id.startswith("sensor-"):
            group.mode = "elastic"
    components = {c.designator: c for c in board.components}
    for i, pair in enumerate(contract.diff_pairs):
        if pair.flow_chain == ["USB1", "D1", "U9"] and {pair.positive_net, pair.negative_net} == {"USB_DP", "USB_DM"}:
            contract.diff_pairs[i] = usb_pair(components)
            contract.endpoint_refs = [e for e in contract.endpoint_refs if e.net not in ("USB_DP", "USB_DM")]
            contract.ambiguities = [a for a in contract.ambiguities if not a.startswith(f"Diff pair {pair.name}:")]
    for lock in contract.spatial_locks:
        if lock.lock_type == "board_edge" and lock.comp_ref == "USB1":
            lock.allow_courtyard_overhang = True
    return resolve_contract_v2(board, contract)[0]


def _verify(audit):
    if (audit.lexicographic_key()[0] or audit.layer_policy_violations or audit.board_edge_violations
            or audit.rigid_drift_violations):
        raise ValueError(f"Illegal benchmark placement: {audit.lexicographic_key()}")


def run_place_benchmark(project, *, mode="optimize", scramble=False, out_dir=None, validate=False):
    from ..placer.alignment import apply_tex_box_glue_alignment, optical_alignment_score
    from ..placer.cpsat_placer import CPSATPlacementEngineV2

    request = build_placement_request(project, mode=mode, scramble=scramble)
    board, contract = request.board, request.contract
    engine = CPSATPlacementEngineV2()
    assert_capabilities_compatible(engine.describe(), board, contract)
    scorer = PlacementScorer(request)
    start = monotonic()
    solved = engine.place(request)
    elapsed = round((monotonic() - start) * 1000)
    plan = apply_tex_box_glue_alignment(board, solved, contract, scorer=scorer)
    audit = audit_board_v2(board, plan, contract=contract)
    _verify(audit)
    ports = evaluate_port_inversions(board, plan, contract)
    report = dict(
        project=board.project_name, components=len(board.components), layers=board.copper_layer_count,
        mode=mode, scramble=scramble, engine=solved.engine_name, elapsed_ms=elapsed,
        tier0=audit.lexicographic_key()[0], pin_net_invariant=audit.pin_net_invariant,
        bottom_components=audit.bottom_component_count,
        decoupling_geom_pass=sum(d.geom_pass for d in audit.decoupling_reports),
        decoupling_total=len(audit.decoupling_reports), port_inversions=ports.inversions,
        polarity_crossings=ports.polarity_crossings, hpwl_mm=scorer.hpwl(scorer.positions(plan)),
        alignment_before=optical_alignment_score(board, solved, contract),
        alignment_after=optical_alignment_score(board, plan, contract),
        warnings=solved.warnings, endpoint_resolution_ambiguities=contract.ambiguities,
    )
    if out_dir is not None or validate:
        path = Path(out_dir or "work_temp/coopt-v2/p3_place_out")
        path.mkdir(parents=True, exist_ok=True)
        project = Path(project)
        source = resolve_project_files(project)["pcb_path"] if project.suffix.lower() == ".eprj3" else project
        output = writeback_v2(source, plan, RoutingResultV2.from_board(board), path / "placement.epcb2",
                              clear_unlocked_fills=True)
        reloaded = load_board_v2(output)
        written = audit_board_v2(reloaded, contract=contract, baseline_board=board)
        _verify(written)
        report["written_pcb"] = str(output)
        if validate:
            validate_output(output, report)
        (path / "audit.json").write_text(written.model_dump_json(indent=2), encoding="utf-8")
        (path / "placement.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        (path / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_place_benchmark(report):
    lines = [
        "{project} | {layers}L | {components} components | {mode} | scramble {scramble} | {elapsed_ms} ms".format(**report),
        "Tier 0 {tier0} | pins invariant {pin_net_invariant} | bottom {bottom_components} | "
        "decoupling geometry {decoupling_geom_pass}/{decoupling_total} | inversions {port_inversions} | "
        "polarity crossings {polarity_crossings} | HPWL {hpwl_mm:.6f} mm | "
        "alignment {alignment_before:.6f} -> {alignment_after:.6f}".format(**report),
        *report["warnings"],
    ]
    if "validation" in report:
        summary = report["validation"]
        lines.append(f"lceda-pro format validate --lenient · {summary['error']} errors, "
                     f"{summary.get('warning', 0)} warnings")
    if "validation_error" in report:
        lines.append(f"lceda-pro validation failed · {report['validation_error']}")
    return "\n".join(lines)
