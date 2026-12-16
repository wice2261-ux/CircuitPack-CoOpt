"""Run independent co-optimization trials and publish their comparison."""

import re
from collections.abc import Sequence
from html import escape
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from pydantic import BaseModel

from cpco.ir import ConstraintContract
from cpco.orchestrator import run_coopt_project
from cpco.viz import render_benchmark_report_html


class EngineCandidate(BaseModel):
    label: str
    placement_engine: str
    routing_engine: str
    description: str = ""


class BenchmarkEntry(BaseModel):
    label: str
    placement_engine: str
    routing_engine: str
    placement_engine_name: str
    routing_engine_name: str
    best_iteration: int
    converged: bool
    total_elapsed_ms: float
    baseline_score: float
    best_score: float
    score_delta: float
    routed_ratio: float
    unrouted_net_count: int
    hard_violation_count: int
    overlap_count: int
    keepout_violation_count: int
    out_of_board_count: int
    layer_policy_violation_count: int
    decoupling_pass_ratio: float
    diff_pair_violation_count: int
    congestion_hotspot_count: int
    total_track_length_mm: float
    via_count: int
    validation_errors: int | None = None
    report_html_path: str | None = None
    writeback_pcb_path: str | None = None
    history_json_path: str | None = None


class BenchmarkReport(BaseModel):
    schema_version: str = "1.0"
    project_name: str
    project_path: str
    iterations: int
    entries: list[BenchmarkEntry]
    winner_label: str
    benchmark_json_path: str | None = None
    benchmark_md_path: str | None = None
    benchmark_html_path: str | None = None


def default_benchmark_candidates() -> list[EngineCandidate]:
    return [
        EngineCandidate(label="identity-baseline", placement_engine="identity", routing_engine="builtin",
                        description="原布局基线 + CoOpt-v2 Rust 布线核"),
        EngineCandidate(label="builtin-mvp", placement_engine="builtin", routing_engine="builtin",
                        description="内置 CoOpt-v2 Python/Rust 摆布协同主力引擎"),
    ]


def _markdown_cell(value: str) -> str:
    return escape(" ".join(value.splitlines())).replace("|", "&#124;").replace("`", "&#96;")


def render_benchmark_markdown(report: BenchmarkReport) -> str:
    columns = ("方案", "Placement", "Routing", "基线分", "最优分", "增量", "布通率", "硬违例",
               "去耦达标", "走线(mm)", "过孔", "耗时(ms)", "校验")
    lines = [
        f"# {_markdown_cell(report.project_name)} 引擎基准测试",
        "",
        f"> 优胜方案 **{_markdown_cell(report.winner_label)}**",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for entry in report.entries:
        validation = str(entry.validation_errors) if entry.validation_errors is not None else "未校验"
        cells = (
            _markdown_cell(entry.label), _markdown_cell(entry.placement_engine_name),
            _markdown_cell(entry.routing_engine_name), f"{entry.baseline_score:.2f}",
            f"{entry.best_score:.2f}", f"{entry.score_delta:+.2f}", f"{entry.routed_ratio:.1%}",
            str(entry.hard_violation_count), f"{entry.decoupling_pass_ratio:.1%}",
            f"{entry.total_track_length_mm:.2f}", str(entry.via_count), f"{entry.total_elapsed_ms:.1f}",
            validation,
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _run_directory(label: str, used: set[str]) -> str:
    base = re.sub(r"[^\w-]+", "-", label).strip("-_")[:100] or "candidate"
    if PureWindowsPath(base).is_reserved():
        base = f"candidate-{base}"
    name = base
    suffix = 2
    while name.casefold() in used:
        name = f"{base}-{suffix}"
        suffix += 1
    used.add(name.casefold())
    return name


def run_benchmark(
    project_path: str | Path,
    candidates: Sequence[EngineCandidate] | None = None,
    *,
    contract_path: str | Path | None = None,
    contract: ConstraintContract | None = None,
    max_iterations: int = 3,
    out_dir: str | Path | None = None,
    run_validate: bool = False,
    emit_html: bool = True,
) -> BenchmarkReport:
    """Run every candidate from the same source board and rank the resulting scores."""
    candidates = list(candidates) if candidates is not None else default_benchmark_candidates()
    labels = [candidate.label.strip() for candidate in candidates]
    if not labels or not all(labels) or len(labels) != len(set(labels)):
        raise ValueError("Benchmark requires unique, non-empty candidate labels")
    if max_iterations < 1:
        raise ValueError("iterations must be >= 1")

    output = Path(out_dir) if out_dir is not None else None
    used: set[str] = set()
    entries = []
    for candidate in candidates:
        options = dict(
            contract_path=contract_path, contract=contract, max_iterations=max_iterations,
            placement_engine_spec=candidate.placement_engine, routing_engine_spec=candidate.routing_engine,
            run_validate=run_validate, emit_report_html=emit_html,
        )
        if output is None and run_validate:
            with TemporaryDirectory(prefix="cpco-benchmark-") as scratch:
                trial = run_coopt_project(project_path, out_dir=scratch, **(options | {"emit_report_html": False}))
        else:
            run_dir = output / "runs" / _run_directory(candidate.label, used) if output is not None else None
            trial = run_coopt_project(project_path, out_dir=run_dir, **options)

        best = trial.best_metrics
        # Iteration zero is the identity baseline, even when the candidate loses to it.
        candidate_placement = trial.iterations[max(1, trial.best_iteration)].placement
        baseline_score = trial.baseline_metrics.composite_score
        entries.append(BenchmarkEntry(
            label=candidate.label, placement_engine=candidate.placement_engine, routing_engine=candidate.routing_engine,
            placement_engine_name=candidate_placement.engine_name, routing_engine_name=best.routing_engine,
            best_iteration=trial.best_iteration, converged=trial.converged, total_elapsed_ms=trial.total_elapsed_ms,
            baseline_score=baseline_score, best_score=best.composite_score,
            score_delta=round(best.composite_score - baseline_score, 2),
            hard_violation_count=best.hard_violation_count,
            validation_errors=trial.validation_summary["error"] if trial.validation_summary is not None else None,
            report_html_path=trial.report_html_path if output is not None else None,
            history_json_path=trial.history_json_path if output is not None else None,
            writeback_pcb_path=trial.writeback_pcb_path if output is not None else None,
            **best.model_dump(include={
                "routed_ratio", "unrouted_net_count", "overlap_count", "keepout_violation_count",
                "out_of_board_count", "layer_policy_violation_count", "decoupling_pass_ratio",
                "diff_pair_violation_count", "congestion_hotspot_count", "total_track_length_mm", "via_count",
            }),
        ))

    winner = max(entries, key=lambda entry: (
        entry.best_score, -entry.hard_violation_count, entry.routed_ratio, -entry.total_elapsed_ms,
    ))
    report = BenchmarkReport(
        project_name=trial.project_name, project_path=trial.project_path, iterations=max_iterations,
        entries=entries, winner_label=winner.label,
    )
    if output is not None:
        json_path = output / "benchmark_results.json"
        md_path = output / "BENCHMARK_SUMMARY.md"
        report.benchmark_json_path = str(json_path)
        report.benchmark_md_path = str(md_path)
        if emit_html:
            html_path = output / "benchmark.html"
            report.benchmark_html_path = str(html_path)
            render_benchmark_report_html(report.model_dump(mode="json"), output_path=html_path)
        md_path.write_text(render_benchmark_markdown(report), encoding="utf-8")
        json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report
