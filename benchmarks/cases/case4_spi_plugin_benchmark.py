"""Compare both example SPI plugins against the built-in benchmark candidates."""

import sys
from pathlib import Path
from typing import Any

from cpco.benchmark import EngineCandidate, default_benchmark_candidates, run_benchmark
from cpco.eprj3 import load_board

from ._common import BOARD_A, ROOT, pcb_pin_nets, project, run_cli, validation_enabled


def run(out_dir: Path, *, validate: bool = True) -> dict[str, Any]:
    router = ROOT / "plugins_examples" / "cli_json_router.py"
    command = f'cmd:"{Path(sys.executable).as_posix()}" "{router.as_posix()}" --input {{input}} --output {{output}}'
    candidates = [*default_benchmark_candidates(), EngineCandidate(
        label="custom-spi-plugins",
        placement_engine="plugins_examples.python_spread_placer:SpreadPlacementEngine",
        routing_engine=command,
    )]
    validate = validation_enabled(validate)
    source = project(BOARD_A)
    original_pins = pcb_pin_nets(load_board(source))
    report = run_benchmark(source, candidates, out_dir=out_dir, run_validate=validate)
    assert {entry.label for entry in report.entries} == {candidate.label for candidate in candidates}
    plugin, = (entry for entry in report.entries if entry.label == "custom-spi-plugins")
    assert plugin.placement_engine_name == "example-spread-placer"
    assert plugin.routing_engine_name == "example-hv-cli-router"
    assert plugin.total_track_length_mm > 0 and plugin.via_count > 0
    for name in ("benchmark_results.json", "BENCHMARK_SUMMARY.md", "benchmark.html"):
        assert (out_dir / name).is_file(), name
    for entry in report.entries:
        assert entry.writeback_pcb_path is not None and Path(entry.writeback_pcb_path).is_file(), entry.label
        assert pcb_pin_nets(load_board(entry.writeback_pcb_path)) == original_pins, entry.label
        if validate:
            assert entry.validation_errors == 0, entry.label
    return {
        "candidates": [entry.label for entry in report.entries],
        "winner_label": report.winner_label,
        "validation_errors": {entry.label: entry.validation_errors for entry in report.entries},
        "benchmark_json_path": report.benchmark_json_path,
    }


if __name__ == "__main__":
    run_cli(run, __doc__, "case4")
