"""Run the placement/routing feedback loop and publish its winning PCB."""

from __future__ import annotations

import json
import warnings
from itertools import combinations
from math import isfinite
from pathlib import Path
from shutil import copyfile
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from cpco.eprj3 import LcedaCli, RecordStream, apply_placement_to_epcb2, apply_routing_to_epcb2
from cpco.eprj3 import load_board, resolve_project_files
from cpco.engines.geometry import bbox_intersects, component_world_bbox
from cpco.ir import BoardIR, ConstraintContract, DiffPairConstraint, LayerPolicyConstraint
from cpco.pack.clustering import discover_modules
from cpco.spi import (
    IdentityPlacementEngine, PlacementEngine, PlacementPlan, PlacementRequest,
    RoutingEngine, RoutingFeedback, RoutingOutput, RoutingRequest, RoutingResult,
    load_placement_engine, load_routing_engine,
)
from cpco.viz import render_coopt_report_html

from .metrics import IterationMetrics, evaluate_iteration

if TYPE_CHECKING:
    from coopt_v2.protocol import Contractv2


class CoOptConfig(BaseModel):
    allow_partial_writeback: bool = False
    enable_teardrops: bool = True
    enable_stitch_vias: bool = True
    enable_crystal_guard: bool = True


class IterationSnapshot(BaseModel):
    teardrops: list[dict] = []
    iteration: int
    placement: PlacementPlan
    routing: RoutingResult
    feedback: RoutingFeedback
    metrics: IterationMetrics


class CoOptReport(BaseModel):
    schema_version: str = "1.0"
    project_name: str
    project_path: str
    placement_engine: str
    routing_engine: str
    best_iteration: int
    converged: bool
    total_elapsed_ms: float
    baseline_metrics: IterationMetrics
    best_metrics: IterationMetrics
    iterations: list[IterationSnapshot]
    writeback_pcb_path: str | None = None
    validation_summary: dict[str, Any] | None = None
    report_html_path: str | None = None
    history_json_path: str | None = None
    engine_backend: Literal["coopt_v2", "spi_v1"] = "spi_v1"
    tier0_violations: int | None = None
    pin_net_invariant: bool | None = None
    connected_endpoints: int | None = None
    total_endpoints: int | None = None
    endpoint_connectivity_ratio: float | None = None
    repour_summary: dict[str, Any] | None = None
    agent_loop: dict[str, Any] | None = None
    intent_receipts: list[dict[str, Any]] = []
    intent_evaluations: list[dict[str, Any]] = []
    release_tier: str | None = None
    release_eligible: bool | None = None
    release_status: str | None = None
    release_blocking_reasons: list[str] = []
    candidate_pcb_path: str | None = None
    native_drc_summary: dict[str, Any] | None = None
    eco_report: dict[str, Any] | None = None


def evaluate_release_gate(audit, val_summary, native_drc_summary, *,
                          run_validate: bool = False, run_native_drc: bool = False) -> dict[str, Any]:
    reasons = []
    if audit is None:
        reasons.append("physical_audit_missing")
    else:
        tier0, tier1 = audit.lexicographic_key()[:2]
        if tier0:
            reasons.append("tier0_violations")
        if not audit.pin_net_invariant:
            reasons.append("pin_net_invariant_failed")
        if audit.unconnected_endpoints or audit.connected_endpoints < audit.total_endpoints:
            reasons.append("unconnected_endpoints")
        if audit.unrouted_nets:
            reasons.append("unrouted_nets")
    if (val_summary or {}).get("error", 0):
        reasons.append("validation_errors")
    preview = bool(reasons)
    if run_validate and (val_summary or {}).get("error") is None:
        reasons.append("validation_not_verified")
    if audit is not None:
        from coopt_v2.orchestrator.coopt_v2 import complete as is_complete

        if tier1:
            reasons.append("tier1_violations")
        if audit.manufacturing_status not in {"resolved", "fallback_used"} or audit.unverified_manufacturing_checks:
            reasons.append("unverified_manufacturing")
        if any(d.length_uncertain for d in audit.decoupling_reports):
            reasons.append("decoupling_length_uncertain")
        if not is_complete(audit) and not reasons:
            reasons.append("incomplete_audit")
    if not run_native_drc or native_drc_summary is None:
        reasons.append("native_drc_not_verified")
    elif native_drc_summary.get("native_drc_available") is not True:
        reasons.append("native_drc_unavailable")
    elif native_drc_summary.get("error_count") is None:
        reasons.append("native_drc_not_verified")
    elif native_drc_summary["error_count"] != 0:
        reasons.append("native_drc_errors")
    return {
        "release_tier": "preview" if preview else "engineering_candidate" if reasons else "release",
        "release_eligible": not reasons,
        "release_status": "CANDIDATE_NOT_RELEASE_ELIGIBLE" if reasons else "RELEASE_ELIGIBLE",
        "blocking_reasons": reasons,
    }


def _publish_candidate(candidate: Path, pcb: Path, output: Path | None, write_back: bool,
                       gate: dict[str, Any], config: CoOptConfig) -> tuple[str | None, str | None]:
    if output is not None:
        diagnostic = output / f"{pcb.stem}_coopt.epcb2"
        if not write_back:
            candidate.replace(diagnostic)
            return str(diagnostic), None
        copyfile(candidate, diagnostic)
    if write_back and (gate["release_eligible"] or config.allow_partial_writeback):
        candidate.replace(pcb)
        return str(pcb), None
    return None, str(candidate)


def _check_written_pcb(project: Path, pcb: Path) -> dict[str, Any]:
    from cpco.eprj3.drc_bridge import run_pcb_drc, summarize_native_drc

    report = run_pcb_drc(project, pcb_override=pcb, attempt_native=True, allow_headless=True)
    return summarize_native_drc(report)


def _update_poses(board: BoardIR, placement: PlacementPlan, contract: ConstraintContract) -> None:
    components = {comp.id: comp for comp in board.components}
    fixed = {lock.comp_ref for lock in contract.spatial_locks if lock.lock_type == "fixed"}
    seen = set()
    for pose in placement.poses:
        if pose.comp_id in seen or pose.comp_id not in components:
            raise ValueError(f"Duplicate or unknown component in placement: {pose.comp_id!r}")
        seen.add(pose.comp_id)
        if not all(isfinite(value) for value in (pose.x_mm, pose.y_mm, pose.angle_deg)):
            raise ValueError(f"Non-finite placement for component {pose.comp_id!r}")
        comp = components[pose.comp_id]
        pose.designator = comp.designator
        if comp.locked or comp.designator in fixed or comp.id in fixed:
            pose.x_mm, pose.y_mm, pose.angle_deg, pose.layer = comp.x_mm, comp.y_mm, comp.angle_deg, comp.layer
            continue
        if pose.layer != comp.layer:
            for pad in comp.pads:
                if pad.layer_id in (1, 2):
                    pad.layer_id = 3 - pad.layer_id
            comp.layer = pose.layer
            comp.layer_id = 1 if pose.layer == "TOP" else 2
        comp.x_mm, comp.y_mm, comp.angle_deg = pose.x_mm, pose.y_mm, pose.angle_deg


class CoOptOrchestrator:
    def __init__(self, placement_engine: PlacementEngine, routing_engine: RoutingEngine,
                 max_iterations: int = 3):
        if max_iterations < 1:
            raise ValueError("iterations must be >= 1")
        self.placement_engine = placement_engine
        self.routing_engine = routing_engine
        self.max_iterations = max_iterations

    def run(self, board: BoardIR, contract: ConstraintContract) -> CoOptReport:
        started = perf_counter()
        contract = contract.model_copy(update={"preserve_schematic_pins": True}, deep=True)
        working = board.model_copy(deep=True)
        snapshots: list[IterationSnapshot] = []
        feedback = None
        for iteration in range(self.max_iterations + 1):
            iteration_start = perf_counter()
            engine = self.placement_engine if iteration else IdentityPlacementEngine()
            placement = engine.place(PlacementRequest(
                board=working, contract=contract, feedback=feedback, iteration=iteration,
            ).model_copy(deep=True)).model_copy(update={"iteration": iteration}, deep=True)
            if iteration:
                _update_poses(working, placement, contract)
            routed = self.routing_engine.route(RoutingRequest(
                board=working, placement=placement, contract=contract, iteration=iteration,
            ).model_copy(deep=True)).model_copy(deep=True)
            feedback = routed.feedback
            feedback.iteration = iteration
            metrics = evaluate_iteration(working, placement, routed, contract)
            metrics.elapsed_ms = (perf_counter() - iteration_start) * 1000
            snapshots.append(IterationSnapshot(
                iteration=iteration, placement=placement, routing=routed.result,
                feedback=feedback, metrics=metrics,
            ))
            if iteration and feedback.converged:
                break

        best = max(snapshots, key=lambda snapshot: (
            snapshot.metrics.composite_score, -snapshot.metrics.hard_violation_count, snapshot.iteration,
        ))
        return CoOptReport(
            project_name=board.project_name, project_path=board.project_path,
            placement_engine=self.placement_engine.name, routing_engine=self.routing_engine.name,
            best_iteration=best.iteration, converged=snapshots[-1].feedback.converged,
            total_elapsed_ms=(perf_counter() - started) * 1000,
            baseline_metrics=snapshots[0].metrics, best_metrics=best.metrics, iterations=snapshots,
        )


def derive_default_contract(board: BoardIR) -> ConstraintContract:
    contract = ConstraintContract(layer_policy=LayerPolicyConstraint(
        policy="prefer_top" if any(comp.layer == "BOTTOM" for comp in board.components) else "top_only",
    ))
    pairs: dict[tuple[str, str], DiffPairConstraint] = {}
    members = {ref: c for c in board.components for ref in (c.designator, c.id)}
    for candidate in discover_modules(board, for_placement=True):
        source = candidate.constraints
        for group in source.module_groups:
            # A rigid translation would preserve every internal overlap in the source.
            parts = [members[ref] for ref in group.members if ref in members]
            overlap = any(
                a.layer == b.layer and bbox_intersects(component_world_bbox(a, a), component_world_bbox(b, b))
                for a, b in combinations(parts, 2)
            )
            contract.module_groups.append(group.model_copy(update={"mode": "elastic" if overlap else group.mode}))
        contract.decoupling.extend(source.decoupling)
        contract.component_keepouts.extend(source.component_keepouts)
        contract.spatial_locks.extend(source.spatial_locks)
        for pair in source.diff_pairs:
            key = (pair.positive_net, pair.negative_net)
            if key in pairs:
                pairs[key].flow_chain = list(dict.fromkeys(pairs[key].flow_chain + pair.flow_chain))
            else:
                pairs[key] = pair
        for net_class in source.net_classes:
            previous = next((entry for entry in contract.net_classes if entry.name == net_class.name), None)
            if previous is None:
                contract.net_classes.append(net_class)
            else:
                previous.nets = sorted(set(previous.nets) | set(net_class.nets))
    for pair in board.diff_pairs:
        pairs.setdefault((pair.positive_net, pair.negative_net), DiffPairConstraint(
            name=pair.name, positive_net=pair.positive_net, negative_net=pair.negative_net,
        ))
    contract.diff_pairs = list(pairs.values())
    return contract


def _overlay_contract(board: BoardIR, contract: ConstraintContract | Contractv2):
    """Replace matching default entries while retaining unrelated board constraints."""
    defaults = derive_default_contract(board).model_dump(exclude={"schema_version"})
    data = contract.model_dump()
    keys = {
        "module_groups": ("pack_id",), "net_classes": ("name",),
        "diff_pairs": ("positive_net", "negative_net"),
        "decoupling": ("cap_ref", "target_ic", "target_pin", "power_net"),
        "component_keepouts": ("comp_ref",), "anchor_hints": ("comp_ref",),
        "spatial_locks": ("comp_ref", "lock_type"),
    }
    for field, attrs in keys.items():
        def identity(item):
            return tuple(item[attr] for attr in attrs)

        replaced = {identity(item) for item in data[field]}
        data[field] = [item for item in defaults[field] if identity(item) not in replaced] + data[field]
    data["layer_policy"] = defaults["layer_policy"] | contract.layer_policy.model_dump(exclude_unset=True)
    data["notes"] = defaults["notes"] + data["notes"]
    return type(contract).model_validate(data)


def _contract_views(board: BoardIR, contract: ConstraintContract | Contractv2, overlay: bool):
    if overlay:
        contract = _overlay_contract(board, contract)
    if isinstance(contract, ConstraintContract):
        if contract.schema_version != "1.0":
            raise ValueError("Expected a V1 contract or an unprojected Contractv2")
        return contract, None
    from coopt_v2.protocol import Contractv2
    from cpco.engines.coopt_v2_bridge import contract_v2_to_v1

    if not isinstance(contract, Contractv2):
        raise TypeError("Expected ConstraintContract or Contractv2")
    return contract_v2_to_v1(contract), contract


def load_contract_file(
    path: Path, board: BoardIR, *, contract_overlay: bool = False,
) -> tuple[ConstraintContract, Any | None, list[str]]:
    raw = json.loads(path.read_bytes())
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON contract object")
    mode = raw.pop("contract_mode", "full")
    if mode not in ("full", "overlay"):
        raise ValueError(f"Unsupported contract_mode: {mode!r}")
    version = raw.get("schema_version", "1.0")
    messages = []
    if isinstance(version, str) and version.startswith("2."):
        from coopt_v2.protocol import Contractv2

        unknown = sorted(set(raw) - set(Contractv2.model_fields))
        if unknown:
            raise ValueError(f"Unknown Contractv2 field(s): {', '.join(unknown)}")
        if version not in ("2.0", "2.1"):
            messages.append(f"Reading schema_version {version!r} as Contractv2 2.0")
            raw["schema_version"] = "2.0"
        contract = Contractv2.model_validate(raw)
    elif version == "1.0":
        unknown = sorted(set(raw) - set(ConstraintContract.model_fields))
        messages.extend(f"Ignored unknown ConstraintContract field: {key!r}" for key in unknown)
        contract = ConstraintContract.model_validate(raw)
    else:
        raise ValueError(f"Unsupported contract schema_version: {version!r}")
    v1, v2 = _contract_views(board, contract, contract_overlay or mode == "overlay")
    return v1, v2, messages


def build_coopt_report_payload(board: BoardIR, contract: ConstraintContract, report: CoOptReport) -> dict[str, Any]:
    data = board.model_dump(mode="json", include={
        "project_name": True, "project_path": True, "copper_layer_count": True,
        "board_outline_bbox": True, "layers": True, "keepouts": True,
        "components": {"__all__": {"id", "designator", "package", "value", "courtyard_bbox", "pads"}},
    })
    return data | {
        "schema_version": report.schema_version, "contract": contract.model_dump(mode="json"),
        "report": report.model_dump(mode="json"),
    }


_COOPT_V2_PLACERS = {"builtin", "default", "coopt_v2", "cpsat", "port_channel"}
_COOPT_V2_ROUTERS = {"builtin", "default", "coopt_v2", "rust"}


def _placement_region(region):
    flags = set(map(str.upper, region.prohibit_types))
    if not region.footprint and region.kind == "keepout" and "TRACK" in flags and "COMPONENT" not in flags:
        return region.model_copy(update={"prohibit_types": [*region.prohibit_types, "COMPONENT"]})
    return region


def _soft_only(contract, agent_summary) -> bool:
    """Only zoning and relaxed groups can reuse the original placement."""
    return not contract.anchor_hints and (agent_summary is None or all(
        change.startswith("zone_hint:") or (change.startswith("module_group:") and change.endswith("->elastic"))
        for change in agent_summary.upstream_changes
    ))


def _run_coopt_v2_pipeline(
    project_path: Path,
    files: dict[str, Any],
    board_v1: BoardIR,
    contract_v1: ConstraintContract,
    *,
    placement_engine_spec: str,
    routing_engine_spec: str,
    max_iterations: int,
    out_dir: Path | None,
    write_back: bool,
    replace_unlocked_routes: bool,
    emit_report_html: bool,
    run_validate: bool,
    time_budget_s: float,
    placer_mode: Literal["cpsat", "port_channel"],
    repour_mode: Literal["off", "auto", "native"],
    agent_mode: Literal["off", "rule", "api", "harness"],
    agent_intents: tuple[str, ...],
    review_rounds: int,
    agent_harness_dir: Path | None,
    llm_responder: Any,
    started: float,
    derived_contract: bool = False,
    explicit_contract_v2: Contractv2 | None = None,
    intent_patch_path: Path | str | None = None,
    config: CoOptConfig,
    run_native_drc: bool = False,
) -> CoOptReport:
    """Execute the full CoOpt-v2 Python/Rust engine + native re-pour + 3-stage Agent loop."""
    from cpco.engines.coopt_v2_bridge import (
        apply_feedback_push_seed,
        build_v1_feedback,
        contract_v1_to_v2,
        plan_v2_to_v1,
        routing_v2_to_v1,
    )
    from cpco.llm.agent_loop import (
        AgentClosedLoopSummary,
        compile_upstream_semantic_contract,
        create_shared_agent_client,
        review_downstream_audit,
        summarize_midstream_advisor,
    )
    from coopt_v2.adapters import load_board_v2, writeback_v2
    from coopt_v2.adapters.repour import can_native_repour, rebuild_pours_headless
    from coopt_v2.eval._benchmark import clear_unlocked_routing
    from coopt_v2.eval import audit_board_v2
    from coopt_v2.orchestrator.coopt_v2 import (
        CoOptResult, CounterfactualOrchestratorV2, _unsafe, complete as is_complete, large_preview,
    )
    from coopt_v2.placer.alignment import apply_tex_box_glue_alignment
    from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2, NoLegalPlacement
    from coopt_v2.planner.placement import PlacementScorer, PortChannelPlacerV2
    from coopt_v2.protocol import PlacementPlanV2, PlacementRequestV2, RoutingRequestV2, RoutingResultV2
    from coopt_v2.router import RustRoutingEngineV2, resolve_routing_engine

    wall_start = monotonic()
    resolved_placer = placement_engine_spec if placement_engine_spec in ("cpsat", "port_channel") else placer_mode
    placement_engine = PortChannelPlacerV2() if resolved_placer == "port_channel" else CPSATPlacementEngineV2()
    routing_engine = resolve_routing_engine("rust" if routing_engine_spec == "rust" else "auto")
    placer_name = placement_engine.describe().engine_name
    router_name = routing_engine.describe().engine_name

    source_v2 = load_board_v2(project_path)
    working_v2 = clear_unlocked_routing(
        source_v2, retention="replace_authorized" if replace_unlocked_routes else "preserve_existing",
    )
    if explicit_contract_v2 is not None:
        from coopt_v2.adapters.resolve import resolve_contract_v2

        contract_v2, _ = resolve_contract_v2(working_v2, explicit_contract_v2)
    else:
        # Derive widths from source copper before unlocked routing is discarded.
        contract_v2 = contract_v1_to_v2(source_v2 if derived_contract else working_v2, contract_v1,
                                        derived=derived_contract)

    intent_receipts = []
    if intent_patch_path is not None:
        from coopt_v2.adapters.intent_compiler import compile_intent_patch
        from coopt_v2.query.session import EngineeringSession, _digest

        # A draft identifies the original board snapshot, before clearing unlocked copper.
        result = compile_intent_patch(
            working_v2, contract_v2, json.loads(Path(intent_patch_path).read_bytes()),
            current_revision=EngineeringSession.revision, board_digest=_digest(source_v2),
            contract_digest=_digest(contract_v2),
        )
        conflicts = [r.intent_id for r in result.receipts if r.status == "CONFLICTED"]
        if result.errors or conflicts:
            raise ValueError("Intent patch failed: " + "; ".join(result.errors or conflicts))
        contract_v2 = result.resolved_v2
        intent_receipts = [r.model_dump(mode="json") for r in result.receipts]
        derived_contract = False
        policy = contract_v2.run_policy
        if policy.routing_retention != "replace_authorized" or policy.evidence_policy != "use_source_evidence":
            replace_unlocked_routes = replace_unlocked_routes and policy.routing_retention == "replace_authorized"
            working_v2 = clear_unlocked_routing(
                source_v2, retention="replace_authorized" if replace_unlocked_routes else "preserve_existing",
                evidence_policy=policy.evidence_policy,
            )

    has_pours = any(r.feature_role == "pour_intent" for r in working_v2.geometry_regions)
    native_available = (repour_mode == "native" or (repour_mode == "auto" and run_validate and has_pours)) and (
        can_native_repour(project_path)
    )
    if repour_mode == "native" and not native_available:
        raise ValueError("Native re-pour requires a .eprj3 project and available lceda-pro CLI")
    use_native_repour = has_pours and native_available and (
        repour_mode == "native" or (repour_mode == "auto" and run_validate)
    )
    pour_mode = "conservative_preview" if use_native_repour else "disabled"

    # Stage 1: Upstream Agent semantic constraint compilation
    derived_base_contract_v2 = contract_v2 if derived_contract else None
    agent_summary: AgentClosedLoopSummary | None = None
    shared_client = None
    advisor = None
    if agent_mode != "off":
        shared_client, advisor = create_shared_agent_client(
            agent_mode, intents=agent_intents, responder=llm_responder, harness_dir=agent_harness_dir,
        )
        agent_summary = AgentClosedLoopSummary(
            mode=agent_mode,
            provider=shared_client.provider if agent_mode == "api" else agent_mode,
            model=shared_client.model if agent_mode == "api" else agent_mode,
        )
        contract_v2, up_rec, up_changes, up_warnings = compile_upstream_semantic_contract(
            working_v2, contract_v2, mode=agent_mode, client=shared_client,
            schematic_summary=board_v1.schematic.model_dump(include={"sheet_count", "component_count", "wire_count"}),
            agent_intents=agent_intents, harness_dir=agent_harness_dir,
        )
        agent_summary.stages.append(up_rec)
        agent_summary.upstream_changes.extend(up_changes)
        agent_summary.warnings.extend(up_warnings)

    source_audit = audit_board_v2(source_v2, contract=contract_v2)

    # Iteration 0: Baseline snapshot on unmodified source placement
    iter0_start = perf_counter()
    base_plan_v2 = PlacementPlanV2.from_board(working_v2)
    # Soft layout hints can guide trials without displacing a legal incumbent.
    # Unknown changes and newly rigid groups require placement optimization.
    soft_only = _soft_only(contract_v2, agent_summary)
    baseline_scorer = PlacementScorer(PlacementRequestV2(board=working_v2, contract=contract_v2))
    blank_import = not source_v2.tracks and bool(source_audit.out_of_board_comps or source_audit.overlap_pairs)
    compare_baseline = (derived_contract and not contract_v2.anchor_hints and not blank_import
                        and not source_audit.overlap_pairs
                        and baseline_scorer.mating_legal({p.comp_id: p for p in base_plan_v2.poses}))
    reuse_baseline = compare_baseline and soft_only and large_preview(working_v2, pour_mode)
    baseline_budget = (min(.75 * time_budget_s, max(.001, time_budget_s - (monotonic() - wall_start)))
                       if reuse_baseline else min(5., max(1., time_budget_s * .12)))
    if blank_import:
        # Capture the invalid import for comparison but reserve search for legal sites.
        baseline_budget = min(.25, baseline_budget)
    base_plan_v1 = IdentityPlacementEngine().place(PlacementRequest(board=board_v1, contract=contract_v1, iteration=0))
    base_route_out = routing_engine.route(RoutingRequestV2(
        board=working_v2, placement=base_plan_v2,
        contract=derived_base_contract_v2 if reuse_baseline else contract_v2,
        iteration=0, time_budget_s=baseline_budget,
        pour_realization_mode=pour_mode,
    ))
    base_audit = audit_board_v2(working_v2, base_plan_v2, base_route_out.result, contract_v2,
                                pour_realization_mode=pour_mode)
    base_res_v1 = routing_v2_to_v1(base_route_out.result, engine_name=router_name)
    base_fb_v1 = build_v1_feedback(board_v1, base_plan_v1, contract_v1, base_audit, base_route_out, iteration=0)
    base_metrics = evaluate_iteration(
        board_v1, base_plan_v1, RoutingOutput(result=base_res_v1, feedback=base_fb_v1), contract_v1,
        elapsed_ms=(perf_counter() - iter0_start) * 1000.0, audit=base_audit,
    )
    snapshots: list[IterationSnapshot] = [
        IterationSnapshot(iteration=0, placement=base_plan_v1, routing=base_res_v1,
                          feedback=base_fb_v1, metrics=base_metrics)
    ]

    def _run_coopt_stage(active_contract, seed_plan_v2, stage_budget_s: float, stage_advisor):
        stage_start = monotonic()
        regions = [_placement_region(r) for r in working_v2.geometry_regions]
        place_req = PlacementRequestV2(
            board=working_v2.model_copy(update={"geometry_regions": regions}),
            contract=active_contract, previous_placement=seed_plan_v2,
            mode="optimize", time_budget_s=max(1.0, stage_budget_s * 0.30),
        )
        scorer = PlacementScorer(place_req)
        try:
            if resolved_placer != "cpsat" and not scorer.legal(place_req.previous_placement):
                place_req.previous_placement = CPSATPlacementEngineV2().place(place_req)
            try:
                placed_v2 = placement_engine.place(place_req)
            except ValueError:
                if regions == working_v2.geometry_regions:
                    raise
                place_req.board = working_v2
                scorer = PlacementScorer(place_req)
                placed_v2 = placement_engine.place(place_req)
        except ValueError as exc:
            if (not isinstance(exc, NoLegalPlacement) or not source_audit.lexicographic_key()[0]
                    or not scorer.mating_legal({p.comp_id: p for p in seed_plan_v2.poses}, rigid_fallback=True)):
                raise
            place_req.board = working_v2
            scorer = PlacementScorer(place_req)
            placed_v2 = seed_plan_v2
        aligned_v2 = apply_tex_box_glue_alignment(working_v2, placed_v2, active_contract, scorer=scorer)
        loop = CounterfactualOrchestratorV2(
            routing_engine, placement_engine, rounds=max_iterations, polish=True,
            pour_realization_mode=pour_mode,
        )
        remaining = max(2.0, stage_budget_s - (monotonic() - stage_start))
        return loop.run(
            working_v2, active_contract, aligned_v2, advisor=stage_advisor,
            source_audit=source_audit, time_budget_s=remaining,
        )

    def _published_routes(result):
        # Preserve trunk route namespaces without changing solver identities during search.
        reserved = {item.id for item in (*source_v2.tracks, *source_v2.vias, *result.tracks, *result.vias)}

        def published(item, kind):
            if item.ownership != "router_generated" or item.locked or item.mutation_policy == "preserve":
                return item
            name = f"cpco_{kind}_{item.id}"
            while name in reserved:
                name += "_"
            reserved.add(name)
            return item.model_copy(update={"id": name})

        return result.model_copy(update={
            "tracks": [published(t, "t") for t in result.tracks],
            "vias": [published(v, "v") for v in result.vias],
        })

    def _materialize_and_audit(winner_obj, final_dest: Path | None, active_contract):
        # Local repair trials protect their exterior. Recheck the selected
        # whole board once the window is gone, before native fill generation.
        routes = winner_obj.routing.result
        # A retained baseline in a read-only preview is already a full-board
        # route. Re-polishing it would change the incumbent after comparison.
        if ((final_dest is not None or winner_obj.routing is not base_route_out)
                and isinstance(routing_engine, RustRoutingEngineV2) and routes.tracks
                and not winner_obj.audit.unconnected_endpoints):
            # Final merging can expose a tapped bus that was split across
            # several objects during landing repair. Give the merged geometry
            # one more pass, independently auditing each accepted snapshot.
            for _ in range(2):
                candidate = routing_engine.route(RoutingRequestV2(
                    board=working_v2, placement=winner_obj.placement, contract=active_contract,
                    previous_routing=routes, cleanup_only=True, time_budget_s=5.,
                    pour_realization_mode=pour_mode,
                )).result
                if candidate.tracks == routes.tracks:
                    break
                polished = routes.model_copy(update={"tracks": candidate.tracks, "vias": candidate.vias})
                checked = audit_board_v2(
                    working_v2, winner_obj.placement, polished, active_contract,
                    rigid_edge_unlocks=winner_obj.rigid_edge_unlocks, pour_realization_mode=pour_mode)
                if (_unsafe(checked, checked.compare_defects(winner_obj.audit))
                        or checked.lexicographic_key()[:3] > winner_obj.audit.lexicographic_key()[:3]):
                    break
                routes = polished
                winner_obj.routing.result = polished
                winner_obj.audit = checked
        repour_info: dict[str, Any] = {"mode": repour_mode, "status": "off"}
        val_summary: dict[str, Any] | None = None
        cand_active = None
        materialized_board = working_v2
        materialized_routing = _published_routes(winner_obj.routing.result)
        final_audit = winner_obj.audit
        if final_dest is not None:
            final_dest.parent.mkdir(parents=True, exist_ok=True)
            source_pcb = files["pcb_path"]
            cand = final_dest.with_suffix(".candidate.epcb2")
            writeback_v2(source_pcb, winner_obj.placement, materialized_routing, cand,
                         replace_unlocked=replace_unlocked_routes, clear_unlocked_fills=True,
                         enable_teardrops=config.enable_teardrops, contract=active_contract,
                         enable_stitch_vias=config.enable_stitch_vias,
                         enable_crystal_guard=config.enable_crystal_guard)
            if use_native_repour:
                repoured = final_dest.with_suffix(".repoured.epcb2")
                repour_info = rebuild_pours_headless(project_path, cand, repoured)
                cand_active = repoured
            else:
                cand_active = cand
            reloaded = load_board_v2(cand_active)
            materialized_board = reloaded
            materialized_routing = RoutingResultV2.from_board(reloaded)
            final_audit = audit_board_v2(
                reloaded, contract=active_contract, baseline_board=working_v2,
                rigid_edge_unlocks=winner_obj.rigid_edge_unlocks, pour_realization_mode="disabled",
            )
            # Keep the placement trace across the native round trip. All measurements
            # and statuses remain those of the independently reloaded geometry.
            trace = {e.intent_id: e for e in winner_obj.audit.intent_evaluations}
            for evaluation in final_audit.intent_evaluations:
                if prior := trace.get(evaluation.intent_id):
                    evaluation.frozen_by_solver = prior.frozen_by_solver.copy()
                    evaluation.consumers = prior.consumers.copy()
            if use_native_repour:
                repour_info.update(
                    status="verified",
                    preview_connected=winner_obj.audit.connected_endpoints,
                    native_connected=final_audit.connected_endpoints,
                    native_tier0=final_audit.lexicographic_key()[0],
                    connectivity_agreement=(
                        winner_obj.audit.total_endpoints == final_audit.total_endpoints
                        and sorted(winner_obj.audit.unconnected_endpoints) == sorted(final_audit.unconnected_endpoints)
                    ),
                )
            if cand_active != cand:
                cand_active.replace(cand)
                cand_active = cand
            if run_validate:
                val_summary = LcedaCli().validate_file(cand_active, lenient=True)["summary"]
        return final_audit, repour_info, val_summary, cand_active, materialized_board, materialized_routing

    # Stage 2: Main CoOpt-v2 execution (+ Midstream TwoTierAdvisor when agent_mode != "off")
    iter1_start = perf_counter()
    stage2_budget = max(3.0, time_budget_s - (monotonic() - wall_start))
    if reuse_baseline:
        loop = CounterfactualOrchestratorV2(routing_engine, placement_engine, rounds=max_iterations,
                                          polish=True, pour_realization_mode=pour_mode)
        winner = loop.run(working_v2, contract_v2, base_plan_v2, initial_routing=base_route_out,
                          initial_audit=base_audit, source_audit=source_audit, time_budget_s=stage2_budget,
                          advisor=advisor)
    else:
        steered_seed = apply_feedback_push_seed(working_v2, contract_v2, base_plan_v2, base_fb_v1)
        winner = _run_coopt_stage(contract_v2, steered_seed, stage2_budget, advisor)
        if compare_baseline:
            # Score both under Stage 1 rules even if a trial negotiated a waiver.
            candidate_audit = winner.audit
            if winner.contract != contract_v2:
                candidate_audit = audit_board_v2(working_v2, winner.placement, winner.routing.result,
                                                 contract_v2, pour_realization_mode=pour_mode)
            if (base_audit.lexicographic_key() < candidate_audit.lexicographic_key()
                    and not _unsafe(base_audit, base_audit.compare_defects(source_audit))):
                winner = CoOptResult(base_plan_v2, base_route_out, base_audit, contract=contract_v2,
                                     source_audit=source_audit)
    contract_v2 = winner.contract

    output_dir = Path(out_dir) if out_dir is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    pcb_dest: Path | None = None
    if write_back or output_dir is not None:
        pcb = files["pcb_path"]
        pcb_dest = pcb if write_back else output_dir / f"{pcb.stem}_coopt.epcb2"

    final_audit, repour_info, val_summary, candidate, materialized_board, materialized_routing = _materialize_and_audit(
        winner, pcb_dest, contract_v2,
    )
    native_summary = _check_written_pcb(project_path, candidate) if run_native_drc and candidate else None

    if agent_summary is not None:
        mid_stages, mid_waivers = summarize_midstream_advisor(advisor, agent_mode)
        agent_summary.stages.extend(mid_stages)
        agent_summary.midstream_waivers_applied.extend(mid_waivers)

    def _snapshot_from(idx: int, win_obj, aud_obj, elapsed_ms_val: float) -> IterationSnapshot:
        plan = PlacementPlanV2.from_board(materialized_board) if candidate else win_obj.placement
        pl_v1 = plan_v2_to_v1(plan, engine_name=placer_name, iteration=idx)
        rt_v1 = routing_v2_to_v1(materialized_routing, engine_name=router_name)
        fb_v1 = build_v1_feedback(board_v1, pl_v1, contract_v1, aud_obj,
                                  win_obj.routing.model_copy(update={"result": materialized_routing}), iteration=idx)
        mt = evaluate_iteration(
            board_v1, pl_v1, RoutingOutput(result=rt_v1, feedback=fb_v1), contract_v1,
            elapsed_ms=elapsed_ms_val, audit=aud_obj,
        )
        return IterationSnapshot(iteration=idx, placement=pl_v1, routing=rt_v1, feedback=fb_v1, metrics=mt)

    snapshots.append(_snapshot_from(1, winner, final_audit, (perf_counter() - iter1_start) * 1000.0))

    # Stage 3: Downstream Agent Audit Review & optional targeted revision round
    for _ in range(review_rounds):
        if agent_summary is None or shared_client is None:
            break
        review_plan = PlacementPlanV2.from_board(materialized_board) if candidate else winner.placement
        decision, rev_rec, revised_contract = review_downstream_audit(
            materialized_board, review_plan, materialized_routing,
            contract_v2, final_audit, native_drc_summary=native_summary, agent_intents=agent_intents,
            mode=agent_mode, client=shared_client, repour_summary=repour_info,
            validation_errors=val_summary.get("error") if val_summary is not None else None,
            harness_dir=agent_harness_dir,
        )
        agent_summary.stages.append(rev_rec)
        agent_summary.downstream_verdict = decision.verdict
        agent_summary.downstream_rationale = decision.rationale
        if revised_contract is not None:
            agent_summary.downstream_revision_applied = True
            iter2_start = perf_counter()
            rev_budget = max(6.0, min(35.0, time_budget_s * 0.45))
            rev_winner = _run_coopt_stage(revised_contract, winner.placement, rev_budget, None)
            rev_dest = pcb_dest.with_suffix(".rev.epcb2") if pcb_dest is not None else None
            rev_audit, rev_repour, rev_val, rev_candidate, rev_board, rev_routing = _materialize_and_audit(
                rev_winner, rev_dest, revised_contract,
            )
            rev_changes = rev_audit.compare_defects(source_audit)
            rev_safe = not ((rev_val and rev_val.get("error")) or rev_changes.new or rev_changes.worsened
                            or not rev_audit.pin_net_invariant
                            or rev_audit.preserved_feature_violations or rev_audit.locked_copper_violations)
            rev_better = rev_safe and rev_audit.lexicographic_key() < final_audit.lexicographic_key()
            # Only spend a native check on a revision that passed the physical gate.
            if rev_better and run_native_drc and rev_candidate is not None:
                rev_native = _check_written_pcb(project_path, rev_candidate)
                rev_better = (rev_native and rev_native["native_drc_available"]
                              and rev_native["error_count"] <= (native_summary or {}).get("error_count", 0))
                if rev_better:
                    native_summary = rev_native
            if rev_better:
                agent_summary.downstream_revision_improved = True
                winner = rev_winner
                contract_v2 = revised_contract
                final_audit = rev_audit
                repour_info = rev_repour
                val_summary = rev_val
                materialized_board, materialized_routing = rev_board, rev_routing
                if rev_candidate is not None:
                    rev_candidate.replace(candidate)
                snapshots.append(_snapshot_from(len(snapshots), winner, final_audit, (perf_counter() - iter2_start) * 1000.0))
                continue
            elif rev_candidate is not None:
                rev_candidate.unlink(missing_ok=True)
        break
    if agent_summary is not None:
        agent_summary.finalize()

    # The published snapshot must describe the PCB that passed the v2 audit.
    best_snap = snapshots[-1]
    gate = evaluate_release_gate(final_audit, val_summary, native_summary,
                                 run_validate=run_validate, run_native_drc=run_native_drc)
    written_path = candidate_path = None
    if candidate is not None:
        from cpco.ir import mil_to_mm
        stream = RecordStream.load(candidate)
        for record in stream.active_records(next(stream.sections("PCB")).doc_index):
            if record.kind == "TEARDROP" and record.id.startswith("cpco_td_"):
                data = record.payload
                coords = [mil_to_mm(v) for v in data["path"] if isinstance(v, (int, float))]
                best_snap.teardrops.append(dict(layer_id=data["layerId"], net=data["netName"],
                                                points=list(zip(coords[::2], coords[1::2]))))

        written_path, candidate_path = _publish_candidate(
            candidate, pcb, output_dir, write_back, gate, config)

    compiled = {r["intent_id"] for r in intent_receipts if r["status"] in ("COMPILED", "PARTIALLY_COMPILED")}
    for evaluation in final_audit.intent_evaluations:
        if evaluation.intent_id in compiled and "intent_compiler" not in evaluation.consumers:
            evaluation.consumers.insert(0, "intent_compiler")
    report = CoOptReport(
        release_tier=gate["release_tier"], release_eligible=gate["release_eligible"],
        release_status=gate["release_status"], release_blocking_reasons=gate["blocking_reasons"],
        candidate_pcb_path=candidate_path,
        intent_receipts=intent_receipts,
        intent_evaluations=[e.model_dump(mode="json") for e in final_audit.intent_evaluations],
        project_name=board_v1.project_name, project_path=board_v1.project_path,
        placement_engine=placer_name, routing_engine=router_name,
        best_iteration=best_snap.iteration, converged=bool(
            is_complete(final_audit) and not (val_summary or {}).get("error")
            and not (native_summary or {}).get("error_count")),
        total_elapsed_ms=(perf_counter() - started) * 1000.0,
        baseline_metrics=snapshots[0].metrics, best_metrics=best_snap.metrics,
        iterations=snapshots, writeback_pcb_path=written_path,
        validation_summary=val_summary, engine_backend="coopt_v2",
        tier0_violations=final_audit.lexicographic_key()[0],
        pin_net_invariant=final_audit.pin_net_invariant,
        connected_endpoints=final_audit.connected_endpoints,
        total_endpoints=final_audit.total_endpoints,
        endpoint_connectivity_ratio=final_audit.endpoint_connectivity_ratio,
        repour_summary=repour_info,
        native_drc_summary=native_summary,
        agent_loop=agent_summary.model_dump(mode="json") if agent_summary is not None else None,
    )
    if output_dir is not None:
        history = output_dir / "coopt_history.json"
        report.history_json_path = str(history)
        if emit_report_html:
            html = output_dir / "report.html"
            report.report_html_path = str(html)
            render_coopt_report_html(build_coopt_report_payload(board_v1, contract_v1, report), output_path=html)
        history.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def run_eco_project(
    project_path: str | Path,
    eco_patch_path: str | Path,
    *,
    contract_path: str | Path | None = None,
    contract_overlay: bool = False,
    routing_engine_spec: str = "builtin",
    out_dir: str | Path | None = None,
    write_back: bool = False,
    allow_partial_writeback: bool = False,
    emit_report_html: bool = True,
    run_validate: bool = False,
    run_native_drc: bool = False,
    time_budget_s: float | None = None,
    config: CoOptConfig | None = None,
) -> CoOptReport:
    """Execute a controlled local ECO against a project snapshot with release-gate safety."""
    from cpco.engines.coopt_v2_bridge import (
        build_v1_feedback,
        contract_v2_to_v1,
        plan_v2_to_v1,
        routing_v2_to_v1,
    )
    from coopt_v2.adapters import load_board_v2, writeback_v2
    from coopt_v2.eval import audit_board_v2
    from coopt_v2.orchestrator.coopt_v2 import complete as is_complete
    from coopt_v2.orchestrator.eco import run_controlled_eco
    from coopt_v2.protocol import EcoRequest, PlacementPlanV2, RoutingOutputV2, RoutingResultV2
    from coopt_v2.query.session import EngineeringSession
    from coopt_v2.router import resolve_routing_engine

    started = perf_counter()
    if time_budget_s is not None and (not isfinite(time_budget_s) or time_budget_s <= 0):
        raise ValueError("time budget must be finite and positive")
    config = config or CoOptConfig()
    if allow_partial_writeback:
        config = config.model_copy(update={"allow_partial_writeback": True})

    project = Path(project_path)
    files = resolve_project_files(project)
    pcb = files["pcb_path"]
    board_v1 = load_board(project)
    session = EngineeringSession.from_path(
        project,
        contract_path=contract_path,
        contract_overlay=contract_overlay,
    )
    source_v2 = session.board
    base_contract_v2 = session.contract
    contract_v1 = contract_v2_to_v1(base_contract_v2).model_copy(update={"preserve_schematic_pins": True})

    raw_eco = json.loads(Path(eco_patch_path).read_text(encoding="utf-8-sig"))
    eco_request = EcoRequest.model_validate(raw_eco)
    if time_budget_s is not None:
        eco_request = EcoRequest.model_validate(eco_request.model_dump() | {"time_budget_s": time_budget_s})

    router_spec = (
        "rust" if routing_engine_spec == "rust"
        else "reference" if routing_engine_spec == "reference"
        else "auto"
    )
    routing_engine = resolve_routing_engine(router_spec)
    router_name = routing_engine.describe().engine_name
    placer_name = "cpsat_placer_v2"

    base_plan_v2 = PlacementPlanV2.from_board(source_v2)
    base_routing_v2 = RoutingResultV2.from_board(source_v2)
    base_audit = audit_board_v2(source_v2, base_plan_v2, base_routing_v2, base_contract_v2, baseline_board=source_v2)

    eco_result = run_controlled_eco(
        source_v2,
        base_contract_v2,
        eco_request,
        baseline_placement=base_plan_v2,
        baseline_routing=base_routing_v2,
        router=routing_engine,
        require_base_digest=True,
    )

    def _snapshot(idx: int, plan_v2, rt_v2, aud_v2, elapsed_ms: float) -> IterationSnapshot:
        pl_v1 = plan_v2_to_v1(plan_v2, engine_name=placer_name, iteration=idx)
        rt_v1 = routing_v2_to_v1(rt_v2, engine_name=router_name)
        fb_v1 = build_v1_feedback(
            board_v1, pl_v1, contract_v1, aud_v2, RoutingOutputV2(result=rt_v2), iteration=idx,
        )
        mt = evaluate_iteration(
            board_v1, pl_v1, RoutingOutput(result=rt_v1, feedback=fb_v1), contract_v1,
            elapsed_ms=elapsed_ms, audit=aud_v2,
        )
        return IterationSnapshot(iteration=idx, placement=pl_v1, routing=rt_v1, feedback=fb_v1, metrics=mt)

    base_snap = _snapshot(0, base_plan_v2, base_routing_v2, base_audit, 0.0)
    snapshots = [base_snap]
    output_dir = Path(out_dir) if out_dir is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    eco_dump = eco_result.report.model_dump(mode="json")
    if not eco_result.report.accepted:
        report = CoOptReport(
            project_name=board_v1.project_name,
            project_path=board_v1.project_path,
            placement_engine=placer_name,
            routing_engine=router_name,
            best_iteration=0,
            converged=False,
            total_elapsed_ms=(perf_counter() - started) * 1000.0,
            baseline_metrics=base_snap.metrics,
            best_metrics=base_snap.metrics,
            iterations=snapshots,
            writeback_pcb_path=None,
            candidate_pcb_path=None,
            engine_backend="coopt_v2",
            tier0_violations=base_audit.lexicographic_key()[0],
            pin_net_invariant=base_audit.pin_net_invariant,
            connected_endpoints=base_audit.connected_endpoints,
            total_endpoints=base_audit.total_endpoints,
            endpoint_connectivity_ratio=base_audit.endpoint_connectivity_ratio,
            intent_receipts=eco_dump["intent_receipts"],
            intent_evaluations=eco_dump["intent_evaluations"],
            release_tier="preview",
            release_eligible=False,
            release_status="ECO_ROLLED_BACK",
            release_blocking_reasons=list(eco_result.report.rejection_reasons),
            eco_report=eco_dump,
        )
        if output_dir is not None:
            history = output_dir / "eco_history.json"
            report.history_json_path = str(history)
            history.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report

    def _published_routes(result):
        reserved = {item.id for item in (*source_v2.tracks, *source_v2.vias, *result.tracks, *result.vias)}

        def published(item, kind):
            if item.ownership != "router_generated" or item.locked or item.mutation_policy == "preserve":
                return item
            name = f"cpco_{kind}_{item.id}"
            while name in reserved:
                name += "_"
            reserved.add(name)
            return item.model_copy(update={"id": name})

        return result.model_copy(update={
            "tracks": [published(t, "t") for t in result.tracks],
            "vias": [published(v, "v") for v in result.vias],
        })

    final_audit = eco_result.audit
    materialized_routing = _published_routes(eco_result.routing)
    val_summary: dict[str, Any] | None = None
    native_summary: dict[str, Any] | None = None
    written_path: str | None = None
    candidate_path: str | None = None

    if write_back or output_dir is not None:
        dest = pcb if write_back else output_dir / f"{pcb.stem}_coopt.epcb2"
        dest.parent.mkdir(parents=True, exist_ok=True)
        cand = dest.with_suffix(".candidate.epcb2")
        writeback_v2(
            pcb,
            eco_result.placement,
            materialized_routing,
            cand,
            replace_unlocked=True,
            clear_unlocked_fills=False,
            enable_teardrops=config.enable_teardrops,
            contract=eco_result.contract,
            enable_stitch_vias=config.enable_stitch_vias,
            enable_crystal_guard=config.enable_crystal_guard,
        )
        reloaded = load_board_v2(cand)
        materialized_routing = RoutingResultV2.from_board(reloaded)
        final_audit = audit_board_v2(
            reloaded, contract=eco_result.contract, baseline_board=source_v2, pour_realization_mode="disabled",
        )
        if run_validate:
            val_summary = LcedaCli().validate_file(cand, lenient=True)["summary"]
        if run_native_drc:
            native_summary = _check_written_pcb(project, cand)
        gate = evaluate_release_gate(
            final_audit, val_summary, native_summary,
            run_validate=run_validate, run_native_drc=run_native_drc,
        )
        written_path, candidate_path = _publish_candidate(cand, pcb, output_dir, write_back, gate, config)
    else:
        gate = evaluate_release_gate(
            final_audit, val_summary, native_summary,
            run_validate=run_validate, run_native_drc=run_native_drc,
        )

    after_snap = _snapshot(1, eco_result.placement, materialized_routing, final_audit, eco_result.report.elapsed_ms)
    snapshots.append(after_snap)
    report = CoOptReport(
        project_name=board_v1.project_name,
        project_path=board_v1.project_path,
        placement_engine=placer_name,
        routing_engine=router_name,
        best_iteration=1,
        converged=bool(
            is_complete(final_audit)
            and not (val_summary or {}).get("error")
            and not (native_summary or {}).get("error_count")
        ),
        total_elapsed_ms=(perf_counter() - started) * 1000.0,
        baseline_metrics=base_snap.metrics,
        best_metrics=after_snap.metrics,
        iterations=snapshots,
        writeback_pcb_path=written_path,
        candidate_pcb_path=candidate_path,
        validation_summary=val_summary,
        native_drc_summary=native_summary,
        engine_backend="coopt_v2",
        tier0_violations=final_audit.lexicographic_key()[0],
        pin_net_invariant=final_audit.pin_net_invariant,
        connected_endpoints=final_audit.connected_endpoints,
        total_endpoints=final_audit.total_endpoints,
        endpoint_connectivity_ratio=final_audit.endpoint_connectivity_ratio,
        intent_receipts=eco_dump["intent_receipts"],
        intent_evaluations=[e.model_dump(mode="json") for e in final_audit.intent_evaluations],
        release_tier=gate["release_tier"],
        release_eligible=gate["release_eligible"],
        release_status=gate["release_status"],
        release_blocking_reasons=gate["blocking_reasons"],
        eco_report=eco_dump,
    )
    if output_dir is not None:
        history = output_dir / "eco_history.json"
        report.history_json_path = str(history)
        if emit_report_html:
            html = output_dir / "report.html"
            report.report_html_path = str(html)
            render_coopt_report_html(build_coopt_report_payload(board_v1, contract_v1, report), output_path=html)
        history.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def run_coopt_project(
    project_path: str | Path, *, contract_path: str | Path | None = None,
    intent_patch_path: Path | str | None = None,
    contract: ConstraintContract | Contractv2 | None = None, contract_overlay: bool = False,
    placement_engine_spec: str = "builtin",
    routing_engine_spec: str = "builtin", max_iterations: int = 3, out_dir: str | Path | None = None,
    write_back: bool = False, allow_partial_writeback: bool = False,
    replace_unlocked_routes: bool = True, emit_report_html: bool = True,
    run_validate: bool = False, time_budget_s: float = 45.0,
    placer_mode: Literal["cpsat", "port_channel"] = "cpsat",
    repour_mode: Literal["off", "auto", "native"] = "auto",
    agent_mode: Literal["off", "rule", "api", "harness"] = "off",
    agent_intents: tuple[str, ...] = (),
    review_rounds: int = 1,
    agent_harness_dir: str | Path | None = None,
    llm_responder: Any = None,
    run_native_drc: bool = False,
    config: CoOptConfig | None = None,
) -> CoOptReport:
    started = perf_counter()
    if max_iterations < 1:
        raise ValueError("iterations must be >= 1")
    if not isfinite(time_budget_s) or time_budget_s <= 0:
        raise ValueError("time budget must be finite and positive")
    if review_rounds < 0:
        raise ValueError("review rounds must be nonnegative")
    config = config or CoOptConfig()
    if allow_partial_writeback:
        config = config.model_copy(update={"allow_partial_writeback": True})
    project = Path(project_path)
    files = resolve_project_files(project)
    board = load_board(project)
    derived_contract = False
    explicit_contract_v2 = None
    if contract is not None:
        contract, explicit_contract_v2 = _contract_views(board, contract, contract_overlay)
    else:
        default_path = files["root"] / "cpco_constraints.json"
        if contract_path is not None or default_path.is_file():
            contract, explicit_contract_v2, messages = load_contract_file(
                Path(contract_path) if contract_path is not None else default_path, board,
                contract_overlay=contract_overlay,
            )
            for message in messages:
                warnings.warn(message, stacklevel=2)
        else:
            contract = derive_default_contract(board)
            derived_contract = True
    contract = contract.model_copy(update={"preserve_schematic_pins": True})

    if (placement_engine_spec in _COOPT_V2_PLACERS and routing_engine_spec in _COOPT_V2_ROUTERS
            and len(board.components) > 0):
        return _run_coopt_v2_pipeline(
            project, files, board, contract,
            derived_contract=derived_contract,
            explicit_contract_v2=explicit_contract_v2,
            intent_patch_path=intent_patch_path,
            config=config,
            placement_engine_spec=placement_engine_spec, routing_engine_spec=routing_engine_spec,
            max_iterations=max_iterations, out_dir=Path(out_dir) if out_dir is not None else None,
            write_back=write_back, replace_unlocked_routes=replace_unlocked_routes,
            emit_report_html=emit_report_html, run_validate=run_validate, run_native_drc=run_native_drc,
            time_budget_s=time_budget_s, placer_mode=placer_mode, repour_mode=repour_mode,
            agent_mode=agent_mode, agent_intents=tuple(agent_intents),
            review_rounds=review_rounds,
            agent_harness_dir=Path(agent_harness_dir) if agent_harness_dir is not None else None,
            llm_responder=llm_responder, started=started,
        )

    if intent_patch_path is not None:
        raise ValueError("An intent patch requires a V2 pipeline and a non-empty board")
    if explicit_contract_v2 is not None:
        raise ValueError("Contractv2 requires a V2 pipeline and a non-empty board")
    report = CoOptOrchestrator(
        load_placement_engine(placement_engine_spec), load_routing_engine(routing_engine_spec), max_iterations,
    ).run(board, contract)

    output = Path(out_dir) if out_dir is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    if write_back or output is not None:
        pcb = files["pcb_path"]
        destination = (pcb if write_back else output / f"{pcb.stem}_coopt.epcb2").with_suffix(".candidate.epcb2")
        best = report.iterations[report.best_iteration]
        stream = RecordStream.load(pcb)
        apply_placement_to_epcb2(stream, best.placement)
        apply_routing_to_epcb2(stream, best.routing, destination, replace_unlocked=replace_unlocked_routes)
        if run_validate:
            report.validation_summary = LcedaCli().validate_file(destination, lenient=True)["summary"]
        if run_native_drc:
            report.native_drc_summary = _check_written_pcb(project, destination)
    gate = evaluate_release_gate(None, report.validation_summary, report.native_drc_summary,
                                 run_validate=run_validate, run_native_drc=run_native_drc)
    if (report.validation_summary or {}).get("error") or (report.native_drc_summary or {}).get("error_count"):
        report.converged = False
    report.release_tier = gate["release_tier"]
    report.release_eligible = gate["release_eligible"]
    report.release_status = gate["release_status"]
    report.release_blocking_reasons = gate["blocking_reasons"]
    if write_back or output is not None:
        report.writeback_pcb_path, report.candidate_pcb_path = _publish_candidate(
            destination, pcb, output, write_back, gate, config)
    report.total_elapsed_ms = (perf_counter() - started) * 1000

    if output is not None:
        history = output / "coopt_history.json"
        report.history_json_path = str(history)
        if emit_report_html:
            html = output / "report.html"
            report.report_html_path = str(html)
            render_coopt_report_html(build_coopt_report_payload(board, contract, report), output_path=html)
        history.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
