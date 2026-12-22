"""Compile natural-language constraints and co-optimize the four-layer IMU."""

from pathlib import Path
from typing import Any

from cpco.eprj3 import load_board, resolve_project_files
from cpco.llm import compile_constraints
from cpco.orchestrator import run_coopt_project

from ._common import BOARD_C, pcb_pin_nets, project, run_cli, validation_enabled, validation_errors

INSTRUCTIONS = (
    "单面贴片，背面禁放；USB1 锁定在板底边；3V3_SENS 去耦电容距离不超过 2.0mm；"
    "USB_DP/USB_DM 差分对按 USB1 -> D1 -> U9 顺序，最多 1 个过孔"
)


def run(out_dir: Path, *, validate: bool = True) -> dict[str, Any]:
    source = project(BOARD_C)
    board = load_board(source)
    sheets = resolve_project_files(source)["sheet_paths"]
    original_schematic = {sheet: sheet.read_bytes() for sheet in sheets}
    contract, compilation = compile_constraints(board, INSTRUCTIONS, mode="rule")
    assert contract.preserve_schematic_pins and contract.layer_policy.policy == "top_only"
    assert any(lock.comp_ref == "USB1" and lock.lock_type == "board_edge" and lock.edge == "BOTTOM"
               for lock in contract.spatial_locks)
    assert any(rule.power_net == "3V3_SENS" and rule.max_dist_mm == 2.0 for rule in contract.decoupling)
    assert any({pair.positive_net, pair.negative_net} == {"USB_DP", "USB_DM"}
               and pair.flow_chain == ["USB1", "D1", "U9"] and pair.max_vias == 1
               for pair in contract.diff_pairs)
    validate = validation_enabled(validate)
    # Use the full four-layer BoardC budget, as in ladder acceptance.
    report = run_coopt_project(source, contract=contract, max_iterations=3, time_budget_s=180,
                               out_dir=out_dir, run_validate=validate)
    assert report.writeback_pcb_path is not None
    result = load_board(report.writeback_pcb_path)
    assert board.copper_layer_count == result.copper_layer_count == 4
    assert len(board.components) == len(result.components) == 61
    assert pcb_pin_nets(board) == pcb_pin_nets(result), "PCB pin assignments changed"
    assert all(sheet.read_bytes() == content for sheet, content in original_schematic.items())
    assert report.best_metrics.composite_score > report.baseline_metrics.composite_score
    assert report.best_metrics.bottom_component_count == 0
    assert all(comp.layer == "TOP" for comp in result.components)
    assert report.report_html_path is not None and Path(report.report_html_path).is_file()
    return {
        "component_count": len(result.components),
        "baseline_score": report.baseline_metrics.composite_score,
        "best_score": report.best_metrics.composite_score,
        "bottom_component_count": report.best_metrics.bottom_component_count,
        "constraint_warnings": compilation["warnings"],
        "report_html_path": report.report_html_path,
        "validation_errors": validation_errors(report.validation_summary, enabled=validate),
    }


if __name__ == "__main__":
    run_cli(run, __doc__, "case1")
