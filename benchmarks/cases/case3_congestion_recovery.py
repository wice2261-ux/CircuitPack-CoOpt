"""Inject overlapping keepout placements and verify feedback-led recovery."""

from math import hypot
from pathlib import Path
from typing import Any

from cpco.eprj3 import apply_placement_to_epcb2, load_board, resolve_project_files
from cpco.llm import compile_constraints
from cpco.orchestrator import run_coopt_project
from cpco.spi import ComponentPose, PlacementPlan, PlacementRequest, load_placement_engine

from ._common import BOARD_A, copy_project, pcb_pin_nets, run_cli, validation_enabled, validation_errors


def run(out_dir: Path, *, validate: bool = True) -> dict[str, Any]:
    target = copy_project(BOARD_A, out_dir / "fault_board")
    board = load_board(target)
    keepout, = (zone.bbox for zone in board.keepouts if zone.bbox is not None
                and "COMPONENT" in zone.prohibit_types)
    x = (keepout.min_x_mm + keepout.max_x_mm) / 2
    y = (keepout.min_y_mm + keepout.max_y_mm) / 2
    refs = {"U9", "C22"}
    victims = [comp for comp in board.components if comp.designator in refs]
    assert len(victims) == len(refs) and all(not comp.locked for comp in victims)
    injected = PlacementPlan(engine_name="keepout-fault", poses=[
        ComponentPose(comp_id=comp.id, designator=comp.designator, x_mm=x, y_mm=y,
                      angle_deg=comp.angle_deg, layer=comp.layer)
        for comp in victims
    ])
    apply_placement_to_epcb2(resolve_project_files(target)["pcb_path"], injected)
    fault = load_board(target)
    assert pcb_pin_nets(fault) == pcb_pin_nets(board)

    contract, compilation = compile_constraints(fault, "ZZ99 锁定在顶层；单面贴片", mode="rule")
    warnings = compilation["warnings"]
    assert any("ZZ99" in warning and "Unknown designator" in warning for warning in warnings)
    assert "ZZ99" not in contract.layer_policy.locked_layers and contract.preserve_schematic_pins
    validate = validation_enabled(validate)
    report = run_coopt_project(target, contract=contract, max_iterations=3, out_dir=out_dir, run_validate=validate)
    baseline, best = report.baseline_metrics, report.best_metrics
    assert baseline.keepout_violation_count >= len(victims) and baseline.overlap_count > 0
    assert best.keepout_violation_count == 0 and best.composite_score > baseline.composite_score
    assert report.best_iteration > 0

    # Compare the first recovered placement with the same placer deprived of routing feedback.
    feedback = report.iterations[0].feedback
    pushed = {ref for hotspot in feedback.congestion_hotspots for ref in hotspot.push_vectors_mm}
    pushed.update(detour.cap_ref for detour in feedback.decoupling_detours)
    without = load_placement_engine("builtin").place(PlacementRequest(board=fault, contract=contract, iteration=1))
    without_feedback = {pose.comp_id: pose for pose in without.poses}
    affected = sorted(pose.designator for pose in report.iterations[1].placement.poses
                      if pose.designator in refs & pushed and hypot(
                          pose.x_mm - without_feedback[pose.comp_id].x_mm,
                          pose.y_mm - without_feedback[pose.comp_id].y_mm,
                      ) > 1e-6)
    assert affected, "Routing feedback did not change the escape placement of either faulted component"
    assert report.writeback_pcb_path and pcb_pin_nets(load_board(report.writeback_pcb_path)) == pcb_pin_nets(board)
    return {
        "baseline_keepout_violations": baseline.keepout_violation_count,
        "best_keepout_violations": best.keepout_violation_count,
        "baseline_score": baseline.composite_score,
        "best_score": best.composite_score,
        "feedback_moved_refs": affected,
        "constraint_warnings": warnings,
        "validation_errors": validation_errors(report.validation_summary, enabled=validate),
    }


if __name__ == "__main__":
    run_cli(run, __doc__, "case3")
