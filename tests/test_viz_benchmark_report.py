"""Tests for the single-file interactive HTML benchmark leaderboard."""

import json
import re
import shutil
import subprocess
from pathlib import Path

from cpco.viz import render_benchmark_report_html


def test_render_benchmark_report_uses_template_and_escapes_payload(tmp_path: Path) -> None:
    payload = {
        "schema_version": "1.0",
        "project_name": "BoardA</script>&Test",
        "project_path": "benchmarks/boards/BoardA_USB_Power/BoardA_USB_Power.eprj3",
        "iterations": 3,
        "winner_label": "builtin-mvp",
        "entries": [
            {
                "label": "identity-baseline",
                "placement_engine": "identity",
                "routing_engine": "builtin",
                "placement_engine_name": "identity",
                "routing_engine_name": "minimal-router",
                "best_iteration": 0,
                "converged": False,
                "total_elapsed_ms": 110.5,
                "baseline_score": 70.0,
                "best_score": 70.0,
                "score_delta": 0.0,
                "routed_ratio": 0.85,
                "unrouted_net_count": 1,
                "hard_violation_count": 1,
                "overlap_count": 1,
                "keepout_violation_count": 0,
                "out_of_board_count": 0,
                "layer_policy_violation_count": 0,
                "decoupling_pass_ratio": 0.8,
                "diff_pair_violation_count": 0,
                "congestion_hotspot_count": 1,
                "total_track_length_mm": 82.0,
                "via_count": 4,
                "validation_errors": 0,
            },
            {
                "label": "builtin-mvp",
                "placement_engine": "builtin",
                "routing_engine": "builtin",
                "placement_engine_name": "minimal-placer",
                "routing_engine_name": "minimal-router",
                "best_iteration": 2,
                "converged": True,
                "total_elapsed_ms": 185.2,
                "baseline_score": 70.0,
                "best_score": 92.4,
                "score_delta": 22.4,
                "routed_ratio": 1.0,
                "unrouted_net_count": 0,
                "hard_violation_count": 0,
                "overlap_count": 0,
                "keepout_violation_count": 0,
                "out_of_board_count": 0,
                "layer_policy_violation_count": 0,
                "decoupling_pass_ratio": 1.0,
                "diff_pair_violation_count": 0,
                "congestion_hotspot_count": 0,
                "total_track_length_mm": 74.3,
                "via_count": 2,
                "validation_errors": 0,
            },
        ],
    }

    out_html = tmp_path / "benchmark.html"
    html = render_benchmark_report_html(payload, output_path=out_html)

    assert out_html.is_file()
    assert "CircuitPack-CoOpt · 开放引擎横向评测榜单" in html
    assert '<meta name="color-scheme" content="light dark">' in html
    assert '<dialog id="json-dialog"' in html
    assert "__CPCO_BENCHMARK_DATA__" not in html
    assert "BoardA</script>" not in html

    match = re.search(r'<script id="cpco-benchmark-data" type="application/json">(.*?)</script>', html, re.S)
    assert match is not None
    parsed = json.loads(match.group(1))
    assert parsed["project_name"] == "BoardA</script>&Test"

    if shutil.which("node"):
        scripts = re.findall(r"<script(?![^>]*application/json)[^>]*>(.*?)</script>", html, re.S)
        assert len(scripts) == 1
        js_file = tmp_path / "bench_check.js"
        js_file.write_text(scripts[0], encoding="utf-8")
        result = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
