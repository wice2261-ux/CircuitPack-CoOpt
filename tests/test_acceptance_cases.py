import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from cpco.eprj3 import LcedaCli, load_board, resolve_project_files


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("case1_imu_coopt", "report.html"),
    ("case2_hwpack_roundtrip", "release/HWPACK_INDEX.json"),
    ("case3_congestion_recovery", "coopt_history.json"),
    ("case4_spi_plugin_benchmark", "benchmark_results.json"),
)


@pytest.mark.parametrize("name, artifact", CASES)
def test_acceptance_case(name, artifact, tmp_path, monkeypatch):
    # Keep invocation independent of the directory from which pytest was started.
    monkeypatch.syspath_prepend(str(ROOT))
    case = importlib.import_module(f"benchmarks.cases.{name}")
    result = case.run(tmp_path)
    assert (tmp_path / artifact).is_file()
    expected_errors = 0 if LcedaCli().executable else None
    if name == "case1_imu_coopt":
        assert result["component_count"] == 61
        assert result["best_score"] > result["baseline_score"]
    elif name == "case2_hwpack_roundtrip":
        assert [entry["mode"] for entry in result["installs"]] == ["rigid", "rigid", "elastic"]
        assert result["installs"][-1]["net_map"]["3V3_SENS"] == "3V3_AUX"
    elif name == "case3_congestion_recovery":
        assert result["baseline_keepout_violations"] > result["best_keepout_violations"] == 0
        assert result["feedback_moved_refs"]
    else:
        assert set(result["candidates"]) == {"identity-baseline", "builtin-mvp", "custom-spi-plugins"}
        assert result["validation_errors"] == dict.fromkeys(result["candidates"], expected_errors)
        return
    assert result["validation_errors"] == expected_errors


@pytest.mark.parametrize("name, layers, components", (
    ("BoardA_USB_Power", 2, 12),
    ("BoardB_MCU_Base", 2, 11),
    ("BoardC_IMU_4L", 4, 61),
))
def test_benchmark_board_loads_and_validates(name, layers, components):
    project = ROOT / "benchmarks" / "boards" / name / f"{name}.eprj3"
    board = load_board(project)
    assert (board.copper_layer_count, len(board.components)) == (layers, components)
    if name == "BoardC_IMU_4L":
        assert (board.schematic.component_count, board.schematic.wire_count, len(board.nets), len(board.diff_pairs)) == (
            103, 157, 41, 3,
        )
    cli = LcedaCli()
    if cli.executable:
        files = resolve_project_files(project)
        sheet, = files["sheet_paths"]
        for path in (files["pcb_path"], sheet):
            result = cli.validate_file(path, lenient=True)
            assert result["summary"]["error"] == 0, result["problems"]


def test_acceptance_runner_selects_case_and_writes_summary(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "run_acceptance.py"), "--cases", "3", "--out-dir", str(tmp_path),
         "--no-validate", "--json"],
        cwd=tmp_path, capture_output=True, encoding="utf-8", check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "acceptance_summary.json").read_text(encoding="utf-8"))
    assert summary == json.loads(result.stdout)
    assert summary["passed"] is True
    case, = summary["cases"]
    assert case["case"] == 3
    assert case["result"]["validation_errors"] is None
