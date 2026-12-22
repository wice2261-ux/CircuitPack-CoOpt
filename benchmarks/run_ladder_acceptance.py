"""Route A acceptance ladder."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "nextgen_engine/python")]
BOARDS = ("BoardA_USB_Power", "BoardB_MCU_Base", "BoardC_IMU_4L")
CASES = {0: (2, 3), 2: (1, 4, 5, 6), 3: (7, 8), 4: (9,), 6: ()}
A3_CASES = (
    "test_t10_three_way_cyclic_swap_deadlock", "test_t10_swap_chains_ablation",
    "test_t11_force_driven_component_push", "test_t11_force_push_ablation",
    "test_t12_cage_placement_density_field", "test_t12_density_cuts_ablation",
    "test_local_exact_coupled_solve_and_ablation",
)


def run_l1(name):
    from coopt_v2.adapters.eprj3_v2 import load_board_v2
    from coopt_v2.adapters.resolve import _legacy_board, resolve_contract_v2
    from coopt_v2.eval.auditor import audit_board_v2
    from cpco.engines.coopt_v2_bridge import contract_v1_to_v2
    from cpco.orchestrator.coopt import derive_default_contract

    board = load_board_v2(ROOT / "benchmarks" / "boards" / name / f"{name}.eprj3")
    legacy = derive_default_contract(_legacy_board(board))
    converted = contract_v1_to_v2(board, legacy)
    resolved, _ = resolve_contract_v2(board)

    def profiles(contract):
        return [dict(nets=sorted(rule.nets), width_mm=rule.width_mm,
                     width_profile=rule.width_profile.model_dump() if rule.width_profile else None)
                for rule in contract.net_classes]

    rules = profiles(legacy)
    preserved = rules == profiles(converted) == profiles(resolved)
    nets = {net for rule in legacy.net_classes for net in rule.nets}
    count = sum(track.net in nets for track in board.tracks)
    audit = audit_board_v2(board, contract=converted)
    errors = len(audit.track_width_violations)
    return dict(board=name, passed=preserved and bool(nets) and errors == 0,
                width_profile_preserved=preserved, source_tracks_checked=count, source_tracks_total=len(board.tracks),
                track_width_violations=errors, rules=rules)


def run_cases(levels):
    import pytest

    selected = {f"test_t{i:02d}_": level for level in levels for i in CASES.get(level, ())}
    if 6 in levels:
        selected.update(dict.fromkeys(A3_CASES, 6))
    outcomes = {}

    class Recorder:
        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.failed or report.skipped:
                status = report.outcome
                if hasattr(report, "wasxfail"):
                    status = "xfail" if report.skipped else "xpass"
                outcomes[report.nodeid.split("::")[-1]] = status

    code = pytest.main([str(ROOT / "tests/test_route_a_counterexamples.py"),
                        "-p", "no:cacheprovider",
                        "-q", "-rxX", "-k", " or ".join(selected)], plugins=[Recorder()])
    results = {}
    for level in levels:
        prefixes = tuple(key for key, value in selected.items() if value == level)
        cases = {k: v for k, v in outcomes.items() if k.startswith(prefixes)}
        complete = all(any(k.startswith(prefix) for k in cases) for prefix in prefixes)
        allowed = {"passed"} if level == 6 else {"passed", "xpass"}
        results[level] = dict(passed=complete and code in (0, 1) and set(cases.values()) <= allowed,
                              diagnostic=False, cases=cases,
                              pass_count=sum(v in ("passed", "xpass") for v in cases.values()),
                              xfail_count=list(cases.values()).count("xfail"))
    return results


def save_summary(out_dir, results):
    summary = {"passed": all(row["passed"] for row in results.values()), "levels": results}
    (out_dir / "ladder_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    lines = ["# Route A acceptance ladder", ""]
    for key, row in results.items():
        status = "PASS" if row["passed"] else "FAIL"
        lines.extend([f"## {key} — {status}", ""])
        if "cases" in row:
            lines.append(f"{row['pass_count']} passed (including XPASS), {row['xfail_count']} xfailed")
            lines.extend(f"- `{case}` — {value}" for case, value in row["cases"].items())
        if "recovery" in row:
            lines.extend(["", "### BoardA congestion recovery", ""])
            for field, value in row["recovery"].items():
                lines.append(f"- **{field}**  `{json.dumps(value, ensure_ascii=False)}`")
        if "boards" in row:
            for board in row["boards"]:
                lines.extend([f"### {board['board']}", ""])
                for field, value in board.items():
                    if field != "board":
                        lines.append(f"- **{field}**  `{json.dumps(value, ensure_ascii=False)}`")
                lines.append("")
        lines.append("")
    (out_dir / "ladder_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if summary["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--boards", default=",".join(BOARDS))
    parser.add_argument("--out-dir", type=Path, default=Path("work_temp/route_a_a1/ladder"))
    for letter, seconds in zip("abc", (30., 30., 180.)):
        parser.add_argument(f"--budget-{letter}", type=float, default=seconds)
    parser.add_argument("--repour", choices=["auto", "native", "off"], default="auto")
    for letter, seconds in zip("abc", (45., 45., 180.)):
        parser.add_argument(f"--l7-budget-{letter}", type=float, default=seconds)
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args()
    boards = list(dict.fromkeys(n.strip() for n in args.boards.split(",")))
    if not set(boards) <= set(BOARDS):
        parser.error("Unknown board. Choose from " + ", ".join(BOARDS))
    tokens = [s.strip() for s in args.levels.split(",")]
    if not set(tokens) <= set("01234567"):
        parser.error("Expected comma-separated levels 0 through 7")
    levels = sorted(set(map(int, tokens)))
    budgets = dict(zip(BOARDS, (args.budget_a, args.budget_b, args.budget_c)))
    joint = dict(zip(BOARDS, (args.l7_budget_a, args.l7_budget_b, args.l7_budget_c)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    micro = set(levels).intersection(CASES)
    tests = run_cases(micro) if micro else {}
    results = {}
    for level in levels:
        key = f"L{level}"
        if level in tests:
            results[key] = tests[level]
            if level == 6:
                recovery = run_recovery(args.out_dir, not args.no_validate)
                results[key]["recovery"] = recovery
                results[key]["passed"] &= recovery["passed"]
        else:
            rows = []
            for name in boards:
                try:
                    if level == 1:
                        rows.append(run_l1(name))
                    else:
                        runner, limits = (run_l7, joint) if level == 7 else (run_l5, budgets)
                        rows.append(runner(name, limits[name], args.out_dir, args.repour, not args.no_validate))
                except Exception as exc:
                    rows.append(dict(board=name, passed=False, error=f"{type(exc).__name__}: {exc}"))
            results[key] = dict(passed=all(r["passed"] for r in rows), boards=rows)
        print(key, "PASS" if results[key]["passed"] else "FAIL", flush=True)
    return save_summary(args.out_dir, results)


def run_recovery(out_dir, validate):
    try:
        from benchmarks.cases.case3_congestion_recovery import run

        row = run(out_dir / "L6" / "case3", validate=validate)
        row["passed"] = row["best_keepout_violations"] == 0 and row["validation_errors"] in (None, 0)
        return row
    except Exception as exc:
        return dict(passed=False, error=f"{type(exc).__name__}: {exc}")


def reset_before_board_c(name, check):
    import subprocess
    from cpco.eprj3 import LcedaCli

    if check and name == "BoardC_IMU_4L":
        exe = LcedaCli().executable
        if exe:
            subprocess.run([str(exe), "stop"], capture_output=True, timeout=30, check=False)


def run_l7(name, budget, out_dir, repour, validate):
    from cpco.orchestrator import run_coopt_project

    check = validate and repour != "off"
    reset_before_board_c(name, check)
    report = run_coopt_project(
        ROOT / "benchmarks" / "boards" / name / f"{name}.eprj3",
        out_dir=out_dir / "L7" / name, agent_mode="off", placer_mode="cpsat",
        repour_mode=repour, max_iterations=3, run_validate=check,
        emit_report_html=False, time_budget_s=budget,
    )
    connected, total = report.connected_endpoints, report.total_endpoints
    errors = (report.validation_summary or {}).get("error")
    info = report.repour_summary or {}
    status, agree = info.get("status", "off"), info.get("connectivity_agreement")
    passed = (connected == total and report.tier0_violations == 0 and errors in (None, 0)
              and agree is not False and (repour != "native" or status == "verified"))
    return dict(board=name, budget_s=budget, connected_endpoints=connected, total_endpoints=total,
                connectivity_pct=round(100 * connected / total, 2) if total else 100.0,
                tier0_violations=report.tier0_violations, via_count=report.best_metrics.via_count,
                track_length_mm=report.best_metrics.total_track_length_mm,
                elapsed_s=report.total_elapsed_ms / 1000, validation_errors=errors,
                repour_status=status, repour_agree=agree, passed=passed)


def run_l5(name: str, budget: float, out_dir: Path, repour: str, validate: bool,
           *, ablation=None) -> dict:
    """Route once at fixed poses. Native results supersede preview metrics."""
    import shutil
    from tempfile import mkdtemp
    from time import monotonic

    from cpco.eprj3 import LcedaCli
    from coopt_v2.adapters.eprj3_v2 import load_board_v2, resolve_project_files, writeback_v2
    from coopt_v2.adapters.repour import can_native_repour, rebuild_pours_headless
    from coopt_v2.adapters.resolve import _legacy_board, resolve_contract_v2
    from cpco.engines.coopt_v2_bridge import contract_v1_to_v2
    from cpco.orchestrator.coopt import derive_default_contract
    from coopt_v2.eval._benchmark import clear_unlocked_routing, validate_output
    from coopt_v2.eval.auditor import audit_board_v2
    from coopt_v2.protocol.spi import PlacementRequestV2, PlacementPlanV2, RoutingRequestV2
    from coopt_v2.router import resolve_routing_engine

    project = ROOT / "benchmarks" / "boards" / name / f"{name}.eprj3"
    source = load_board_v2(project)
    contract, warnings = resolve_contract_v2(source)
    # Keep the resolver's rule provenance while sharing the bridge's edge allowances.
    contract.spatial_locks = contract_v1_to_v2(source, derive_default_contract(_legacy_board(source))).spatial_locks
    source_overlap_pairs = audit_board_v2(source, contract=contract).overlap_pairs
    if len(source.tracks) == 0 and bool(source_overlap_pairs):
        from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2

        placement = CPSATPlacementEngineV2().place(PlacementRequestV2(board=source, contract=contract))
        if audit_board_v2(source, placement, contract=contract).overlap_pairs:
            raise ValueError("Fixed reference placement still contains overlaps")
        placement_mode = "legalized_fixed_reference"
    else:
        placement = PlacementPlanV2.from_board(source)
        placement_mode = "original_fixed"
    board = clear_unlocked_routing(source)
    check = validate and repour != "off"
    reset_before_board_c(name, check)
    native = check and can_native_repour(project)
    mode = "conservative_preview" if native else "disabled"
    request = RoutingRequestV2(board=board, contract=contract, placement=placement,
                               time_budget_s=budget, pour_realization_mode=mode, ablation=ablation or {})
    engine = resolve_routing_engine("rust")
    start = monotonic()
    output = engine.route(request)
    elapsed = monotonic() - start
    audit = audit_board_v2(board, placement, output.result, contract, pour_realization_mode=mode)
    feedback = output.feedback
    row = dict(board=name, placement_mode=placement_mode, budget_s=budget, elapsed_s=elapsed, contract_warnings=warnings,
               validation_errors=None, repour_status="off", repour_agree=None,
               failure_counts_by_code=feedback.failure_counts_by_code,
               shove_commits=feedback.shove_commits, swap_chain_commits=feedback.swap_chain_commits,
               density_anchors_injected=feedback.density_anchors_injected,
               phase2_vias_removed=feedback.phase2_vias_removed,
               phase2_length_saved_mm=feedback.phase2_length_saved_mm,
               budget_escalations=feedback.budget_escalations, solve_status=feedback.solve_status)
    if check:
        # An eprj3 project references a sibling PCB stream. Keep the whole
        # project together and isolate each invocation from earlier outputs.
        folder = out_dir / "L5" / name
        folder.mkdir(parents=True, exist_ok=True)
        run = Path(mkdtemp(prefix="run-", dir=folder))
        copy = run / "project" / project.name
        shutil.copytree(project.parent, copy.parent)
        row["project"] = str(copy)
        pcb = resolve_project_files(copy)["pcb_path"]
        candidate = run / "routed.epcb2"
        row["repour_status"] = "failed" if native else "unavailable"
        try:
            writeback_v2(pcb, placement, output.result, candidate, clear_unlocked_fills=True)
            shutil.copyfile(candidate, pcb)
            if native:
                rebuilt = run / "repoured.epcb2"
                info = rebuild_pours_headless(copy, candidate, rebuilt)
                row["validation_errors"] = info["validation"]["summary"]["error"]
                shutil.copyfile(rebuilt, pcb)
                final = audit_board_v2(load_board_v2(copy), contract=contract, baseline_board=board,
                                       pour_realization_mode="native_verified")
                row.update(repour_status="verified", preview_connected=audit.connected_endpoints,
                           repour_agree=(audit.total_endpoints == final.total_endpoints and
                                         sorted(audit.unconnected_endpoints) == sorted(final.unconnected_endpoints)))
                audit = final
            elif LcedaCli().executable:
                validate_output(pcb, row)
                row["validation_errors"] = row.get("validation", {}).get("error")
        except Exception as exc:
            row.update(repour_status="failed", validation_error=str(exc))

    connected, total = audit.connected_endpoints, audit.total_endpoints
    tier0 = audit.lexicographic_key()[0]
    row.update(connected_endpoints=connected, total_endpoints=total,
               connectivity_pct=round(100 * connected / total, 2) if total else 100.0,
               tier0_violations=tier0, via_count=audit.via_count,
               track_length_mm=audit.total_track_length_mm, unconnected_endpoints=audit.unconnected_endpoints)
    row["passed"] = (connected == total and tier0 == 0 and not audit.unconnected_endpoints
                     and row["validation_errors"] in (None, 0) and "validation_error" not in row
                     and row["repour_agree"] is not False
                     and not (check and repour == "native" and not native))
    return row


if __name__ == "__main__":
    raise SystemExit(main())
