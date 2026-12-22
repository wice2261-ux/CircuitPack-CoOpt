"""Three-board comparison: pure deterministic CoOpt-v2 (0 Token) vs 3-stage Agent closed-loop.

Usage:
    # Offline deterministic comparison (0-token pure engine vs rule closed-loop):
    python benchmarks/run_agent_closed_loop_benchmark.py --modes off,rule --out-dir outputs/agent-benchmark

    # Live OpenAI-compatible API real-Token comparison (requires CPCO_LLM_* env vars):
    #   $env:CPCO_LLM_PROVIDER = "deepseek"   # or openai / qwen / glm / kimi / ollama
    #   $env:CPCO_LLM_MODEL    = "deepseek-chat"
    #   $env:CPCO_LLM_API_KEY  = "<your-key>"
    python benchmarks/run_agent_closed_loop_benchmark.py --modes off,rule,api --out-dir outputs/agent-benchmark
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from cpco.eprj3 import LcedaCli
from cpco.llm import LLMConfig, OpenAICompatibleClient
from cpco.orchestrator import run_coopt_project

ROOT = Path(__file__).resolve().parents[1]
BOARDS = (
    ("BoardA_USB_Power", 45.0),
    ("BoardB_MCU_Base", 45.0),
    ("BoardC_IMU_4L", 180.0),
)


def _reset_lceda() -> None:
    exe = LcedaCli().executable
    if exe:
        subprocess.run([str(exe), "stop"], capture_output=True, text=True, timeout=30, check=False)


def _render_markdown(rows: list[dict]) -> str:
    header = (
        "| Board | Mode | Backend | Endpoints | Tier-0 | Vias | Length(mm) | "
        "ValErr | Re-Pour | Calls | Prompt Tok | Comp Tok | Total Tok | Est? | Verdict |"
    )
    sep = "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
    lines = ["# Three-Board CoOpt-v2 & 3-Stage Agent Closed-Loop Comparison", "", header, sep]
    for r in rows:
        lines.append(
            f"| {r['board']} | {r['mode']} | {r['engine_backend']} | "
            f"{r['connected_endpoints']}/{r['total_endpoints']} ({r['connectivity_pct']:.2f}%) | "
            f"{r['tier0_violations']} | {r['via_count']} | {r['track_length_mm']:.1f} | "
            f"{r['validation_errors']} | {r['repour_status']}({r['repour_agree']}) | "
            f"{r['api_calls']} | {r['prompt_tokens']} | {r['completion_tokens']} | "
            f"{r['total_tokens']} | {r['tokens_estimated']} | {r['downstream_verdict']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", default="off,rule", help="Comma-separated agent modes (off,rule,api,harness)")
    parser.add_argument("--placer", choices=("cpsat", "port_channel"), default="cpsat")
    parser.add_argument("--repour", choices=("auto", "native", "off"), default="auto")
    parser.add_argument("--review-rounds", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "agent-closed-loop-benchmark")
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if "api" in modes:
        cfg = LLMConfig.from_env()
        if not OpenAICompatibleClient(cfg).is_configured():
            raise SystemExit(
                "Error: --modes includes 'api', but CPCO_LLM_* endpoint is not configured.\n"
                "Set CPCO_LLM_PROVIDER (or CPCO_LLM_BASE_URL), CPCO_LLM_MODEL, and CPCO_LLM_API_KEY."
            )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    validate = (not args.no_validate) and bool(LcedaCli().executable)

    rows: list[dict] = []
    native_runs = 0
    for board_name, budget_s in BOARDS:
        project = ROOT / "benchmarks" / "boards" / board_name / f"{board_name}.eprj3"
        for mode in modes:
            if board_name == "BoardC_IMU_4L" and (native_runs == 0 or native_runs % 3 == 0):
                _reset_lceda()
            run_dir = out_dir / f"{board_name}__{mode}"
            report = run_coopt_project(
                project,
                out_dir=run_dir,
                max_iterations=3,
                time_budget_s=budget_s,
                placer_mode=args.placer,
                repour_mode=args.repour,
                agent_mode=mode,
                review_rounds=args.review_rounds,
                run_validate=validate,
                emit_report_html=True,
            )
            if (report.repour_summary or {}).get("status") == "verified":
                native_runs += 1
            al = report.agent_loop or {}
            rp = report.repour_summary or {}
            conn = report.connected_endpoints if report.connected_endpoints is not None else 0
            tot = report.total_endpoints if report.total_endpoints is not None else 0
            row = {
                "board": board_name,
                "mode": mode,
                "engine_backend": report.engine_backend,
                "connected_endpoints": conn,
                "total_endpoints": tot,
                "connectivity_pct": round(100.0 * conn / max(1, tot), 2),
                "tier0_violations": report.tier0_violations,
                "via_count": report.best_metrics.via_count,
                "track_length_mm": round(report.best_metrics.total_track_length_mm, 1),
                "elapsed_ms": round(report.total_elapsed_ms, 1),
                "validation_errors": (report.validation_summary or {}).get("error"),
                "repour_status": rp.get("status", "off"),
                "repour_agree": rp.get("connectivity_agreement"),
                "provider": al.get("provider", ""),
                "model": al.get("model", ""),
                "api_calls": al.get("total_api_calls", 0),
                "prompt_tokens": al.get("total_prompt_tokens", 0),
                "completion_tokens": al.get("total_completion_tokens", 0),
                "total_tokens": al.get("total_tokens", 0),
                "tokens_estimated": al.get("estimated", True),
                "upstream_changes": al.get("upstream_changes", []),
                "midstream_waivers": al.get("midstream_waivers_applied", []),
                "downstream_verdict": al.get("downstream_verdict", "-"),
                "downstream_revision_improved": al.get("downstream_revision_improved", False),
            }
            rows.append(row)
            print(
                f"[{board_name} | {mode:4s}] {conn}/{tot} ({row['connectivity_pct']:.2f}%) | "
                f"t0={row['tier0_violations']} val={row['validation_errors']} "
                f"repour={row['repour_status']}({row['repour_agree']}) | "
                f"vias={row['via_count']} len={row['track_length_mm']}mm | "
                f"tok={row['total_tokens']}(calls={row['api_calls']},est={row['tokens_estimated']}) "
                f"verdict={row['downstream_verdict']} | {row['elapsed_ms']/1000:.1f}s",
                flush=True,
            )

    _reset_lceda()
    md = _render_markdown(rows)
    (out_dir / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "SUMMARY.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
