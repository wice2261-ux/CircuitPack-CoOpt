"""Project and CLI helpers shared by the acceptance cases."""

import argparse
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cpco.eprj3 import LcedaCli
from cpco.ir import BoardIR

ROOT = Path(__file__).resolve().parents[2]
BOARD_A = "BoardA_USB_Power"
BOARD_B = "BoardB_MCU_Base"
BOARD_C = "BoardC_IMU_4L"


def project(name: str) -> Path:
    return ROOT / "benchmarks" / "boards" / name / f"{name}.eprj3"


def copy_project(name: str, destination: Path) -> Path:
    source = project(name)
    shutil.copytree(source.parent, destination, dirs_exist_ok=True)
    return destination / source.name


def pcb_pin_nets(board: BoardIR) -> dict[tuple[str, str, str], str]:
    return {(comp.designator, pad.pad_id, pad.pad_number): pad.net
            for comp in board.components for pad in comp.pads}


def validation_enabled(requested: bool) -> bool:
    return requested and bool(LcedaCli().executable)


def validate_streams(paths: list[Path], *, enabled: bool) -> None:
    if enabled:
        cli = LcedaCli()
        for path in paths:
            result = cli.validate_file(path, lenient=True)
            assert result["summary"]["error"] == 0, f"{path}: {result['problems']}"


def validation_errors(summary: dict[str, Any] | None, *, enabled: bool) -> int | None:
    if enabled:
        assert summary is not None and summary["error"] == 0, f"PCB validation failed: {summary}"
    return None if summary is None else summary["error"]


def run_cli(run: Callable[..., dict[str, Any]], description: str, default_dir: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "work_temp" / "acceptance" / default_dir)
    parser.add_argument("--no-validate", action="store_true", help="Skip JLCEDA Pro format validation")
    args = parser.parse_args()
    print(json.dumps(run(args.out_dir.resolve(), validate=not args.no_validate), indent=2))
