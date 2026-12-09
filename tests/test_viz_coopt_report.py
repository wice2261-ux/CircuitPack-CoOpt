"""Tests for the single-file interactive HTML co-optimization dashboard."""

import json
import re
import shutil
import subprocess
from pathlib import Path

from cpco.viz import render_coopt_report_html


def test_render_coopt_report_uses_template_and_escapes_payload(tmp_path: Path) -> None:
    payload = {
        "schema_version": "1.0",
        "project_name": "IMU</script>&Demo",
        "project_path": "demo/IMU.eprj3",
        "copper_layer_count": 4,
        "board_outline_bbox": {"min_x_mm": 0.0, "min_y_mm": 0.0, "max_x_mm": 50.0, "max_y_mm": 36.0},
        "layers": [{"layer_id": 1, "name": "TopLayer", "layer_type": "TOP", "is_copper": True}],
        "keepouts": [],
        "components": [
            {
                "id": "u1",
                "designator": "U1",
                "package": "LGA-14",
                "value": "LSM6DSOTR",
                "courtyard_bbox": {"min_x_mm": -1.5, "min_y_mm": -1.25, "max_x_mm": 1.5, "max_y_mm": 1.25},
                "pads": [],
            }
        ],
        "contract": {"module_groups": [], "diff_pairs": [], "decoupling": [], "spatial_locks": [], "net_classes": []},
        "report": {
            "project_name": "IMU</script>&Demo",
            "placement_engine": "minimal-placer",
            "routing_engine": "minimal-router",
            "best_iteration": 1,
            "converged": False,
            "total_elapsed_ms": 120.0,
            "validation_summary": {"error": 0, "warning": 0, "info": 0},
            "baseline_metrics": {
                "iteration": 0, "placement_engine": "identity", "routing_engine": "minimal-router",
                "elapsed_ms": 50.0, "routed_ratio": 0.7, "unrouted_net_count": 2,
                "total_track_length_mm": 100.0, "via_count": 4, "overlap_count": 1,
                "keepout_violation_count": 0, "out_of_board_count": 0, "bottom_component_count": 0,
                "layer_policy_violation_count": 0, "decoupling_pass_count": 1, "decoupling_total_count": 1,
                "decoupling_pass_ratio": 1.0, "diff_pair_violation_count": 0, "congestion_hotspot_count": 1,
                "composite_score": 78.0,
            },
            "best_metrics": {
                "iteration": 1, "placement_engine": "minimal-placer", "routing_engine": "minimal-router",
                "elapsed_ms": 60.0, "routed_ratio": 1.0, "unrouted_net_count": 0,
                "total_track_length_mm": 90.0, "via_count": 2, "overlap_count": 0,
                "keepout_violation_count": 0, "out_of_board_count": 0, "bottom_component_count": 0,
                "layer_policy_violation_count": 0, "decoupling_pass_count": 1, "decoupling_total_count": 1,
                "decoupling_pass_ratio": 1.0, "diff_pair_violation_count": 0, "congestion_hotspot_count": 0,
                "composite_score": 98.5,
            },
            "iterations": [
                {
                    "iteration": 0,
                    "placement": {"engine_name": "identity", "iteration": 0, "poses": [{"comp_id": "u1", "designator": "U1", "x_mm": 10.0, "y_mm": 10.0, "angle_deg": 0.0, "layer": "TOP"}]},
                    "routing": {"engine_name": "minimal-router", "tracks": [], "vias": [], "metrics": {}},
                    "feedback": {"iteration": 0, "converged": False, "routed_ratio": 0.7, "unrouted_nets": ["SIG1"], "congestion_hotspots": [], "diff_pair_violations": [], "decoupling_detours": [], "notes": []},
                    "metrics": {
                        "iteration": 0, "placement_engine": "identity", "routing_engine": "minimal-router",
                        "elapsed_ms": 50.0, "routed_ratio": 0.7, "unrouted_net_count": 2,
                        "total_track_length_mm": 100.0, "via_count": 4, "overlap_count": 1,
                        "keepout_violation_count": 0, "out_of_board_count": 0, "bottom_component_count": 0,
                        "layer_policy_violation_count": 0, "decoupling_pass_count": 1, "decoupling_total_count": 1,
                        "decoupling_pass_ratio": 1.0, "diff_pair_violation_count": 0, "congestion_hotspot_count": 1,
                        "composite_score": 78.0,
                    },
                }
            ],
        },
    }

    out_html = tmp_path / "report.html"
    html = render_coopt_report_html(payload, output_path=out_html)

    assert out_html.is_file()
    assert "CircuitPack-CoOpt · 摆布双向协同迭代看板" in html
    assert '<meta name="color-scheme" content="light dark">' in html
    assert '<dialog id="json-dialog"' in html
    assert "__CPCO_REPORT_DATA__" not in html
    assert "IMU</script>" not in html

    match = re.search(r'<script id="cpco-report-data" type="application/json">(.*?)</script>', html, re.S)
    assert match is not None
    parsed = json.loads(match.group(1))
    assert parsed["project_name"] == "IMU</script>&Demo"

    if shutil.which("node"):
        scripts = re.findall(r"<script(?![^>]*application/json)[^>]*>(.*?)</script>", html, re.S)
        assert len(scripts) == 1
        js_file = tmp_path / "coopt_report_check.js"
        js_file.write_text(scripts[0], encoding="utf-8")
        result = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
