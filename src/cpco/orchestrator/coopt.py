"""Run the placement/routing feedback loop and publish its winning PCB."""

from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import BaseModel

from cpco.eprj3 import LcedaCli, RecordStream, apply_placement_to_epcb2, apply_routing_to_epcb2
from cpco.eprj3 import load_board, resolve_project_files
from cpco.ir import BoardIR, ConstraintContract, DiffPairConstraint, LayerPolicyConstraint
from cpco.pack.clustering import discover_modules
from cpco.spi import (
    IdentityPlacementEngine, PlacementEngine, PlacementPlan, PlacementRequest,
    RoutingEngine, RoutingFeedback, RoutingRequest, RoutingResult,
    load_placement_engine, load_routing_engine,
)
from cpco.viz import render_coopt_report_html

from .metrics import IterationMetrics, evaluate_iteration


class IterationSnapshot(BaseModel):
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
    for candidate in discover_modules(board):
        source = candidate.constraints
        contract.module_groups.extend(group.model_copy(update={"mode": "rigid"}) for group in source.module_groups)
        contract.decoupling.extend(source.decoupling)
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


def run_coopt_project(
    project_path: str | Path, *, contract_path: str | Path | None = None,
    contract: ConstraintContract | None = None, placement_engine_spec: str = "builtin",
    routing_engine_spec: str = "builtin", max_iterations: int = 3, out_dir: str | Path | None = None,
    write_back: bool = False, replace_unlocked_routes: bool = True, emit_report_html: bool = True,
    run_validate: bool = False,
) -> CoOptReport:
    started = perf_counter()
    files = resolve_project_files(project_path)
    board = load_board(project_path)
    if contract is None:
        default_path = files["root"] / "cpco_constraints.json"
        if contract_path is not None:
            contract = ConstraintContract.model_validate_json(Path(contract_path).read_bytes())
        elif default_path.is_file():
            contract = ConstraintContract.model_validate_json(default_path.read_bytes())
        else:
            contract = derive_default_contract(board)
    contract = contract.model_copy(update={"preserve_schematic_pins": True})
    report = CoOptOrchestrator(
        load_placement_engine(placement_engine_spec), load_routing_engine(routing_engine_spec), max_iterations,
    ).run(board, contract)

    output = Path(out_dir) if out_dir is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    if write_back or output is not None:
        pcb = files["pcb_path"]
        destination = pcb if write_back else output / f"{pcb.stem}_coopt.epcb2"
        best = report.iterations[report.best_iteration]
        stream = RecordStream.load(pcb)
        apply_placement_to_epcb2(stream, best.placement)
        apply_routing_to_epcb2(stream, best.routing, destination, replace_unlocked=replace_unlocked_routes)
        report.writeback_pcb_path = str(destination)
        if run_validate:
            report.validation_summary = LcedaCli().validate_file(destination, lenient=True)["summary"]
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
