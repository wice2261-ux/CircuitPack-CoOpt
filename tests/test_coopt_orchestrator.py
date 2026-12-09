import sys
from pathlib import Path

import pytest

from cpco.eprj3 import LcedaCli, load_board, resolve_project_files
from cpco.ir import BBox2D, BoardIR, ComponentInstance, ConstraintContract, KeepoutZone, PadInstance
from cpco.orchestrator import CoOptOrchestrator, run_coopt_project
from cpco.spi import IdentityPlacementEngine, load_placement_engine, load_routing_engine


REFERENCE = Path(__file__).resolve().parents[1] / "work_temp/cli-probe/imu_out/IMU/IMU.eprj3"


def _pins(board):
    return {comp.id: [(pad.pad_number, pad.pad_id, pad.net) for pad in comp.pads]
            for comp in board.components}


def test_feedback_improves_placement_around_keepout():
    board = BoardIR(
        project_name="Obstacle",
        board_outline_bbox=BBox2D(min_x_mm=0, min_y_mm=0, max_x_mm=25, max_y_mm=20),
        components=[
            ComponentInstance(id="a", designator="U1", x_mm=5, y_mm=5,
                              pads=[PadInstance(pad_number="1", net="SIG")]),
            ComponentInstance(id="b", designator="U2", x_mm=19, y_mm=12,
                              pads=[PadInstance(pad_number="1", net="SIG")]),
        ],
        keepouts=[KeepoutZone(id="obstacle", bbox=BBox2D(
            min_x_mm=3, min_y_mm=3, max_x_mm=7, max_y_mm=7,
        ))],
    )
    original = board.model_copy(deep=True)

    class CheckingRouter(type(load_routing_engine("builtin"))):
        def route(self, request):
            assert _pins(request.board) == _pins(original)
            return super().route(request)

    report = CoOptOrchestrator(load_placement_engine("builtin"), CheckingRouter()).run(
        board, ConstraintContract(),
    )
    baseline, improved = report.iterations[:2]
    assert baseline.feedback.congestion_hotspots
    assert baseline.metrics.keepout_violation_count > 0
    assert improved.placement.poses[0] != baseline.placement.poses[0]
    assert improved.metrics.composite_score > baseline.metrics.composite_score
    assert improved.metrics.keepout_violation_count == 0
    assert board == original


def test_python_and_command_plugins(tmp_path, monkeypatch):
    (tmp_path / "test_placer_plugin.py").write_text(
        "from cpco.spi import IdentityPlacementEngine\n"
        "class DemoPlacer(IdentityPlacementEngine):\n"
        "    name = 'python-demo'\n", encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    router = tmp_path / "demo_router.py"
    router.write_text(
        "import json, sys\n"
        "request = json.load(sys.stdin)\n"
        "print(json.dumps({'result': {'engine_name': 'cmd-demo'}, 'feedback': "
        "{'iteration': request['iteration'], 'converged': True, 'routed_ratio': 1.0}}))\n",
        encoding="utf-8",
    )
    project = tmp_path / "Demo.eprj3"
    project.write_text('{"format":"folder"}', encoding="utf-8")
    pcb = tmp_path / "pcb" / "Test.epcb2"
    pcb.parent.mkdir()
    pcb.write_text('{"type":"DOCHEAD","ticket":1}||{"docType":"PCB"}|', encoding="utf-8")
    report = run_coopt_project(
        project, placement_engine_spec="test_placer_plugin:DemoPlacer",
        routing_engine_spec=f'cmd:"{Path(sys.executable).as_posix()}" "{router.as_posix()}"',
    )
    assert report.converged
    assert len(report.iterations) == 2
    assert report.iterations[0].placement.engine_name == IdentityPlacementEngine.name
    assert report.iterations[1].placement.engine_name == "python-demo"
    assert report.iterations[1].routing.engine_name == "cmd-demo"


@pytest.mark.skipif(not REFERENCE.is_file() or not LcedaCli().executable,
                    reason="local IMU project and lceda-pro are required")
def test_live_imu_copies_valid_pcb_and_preserves_pins(tmp_path):
    source = resolve_project_files(REFERENCE)["pcb_path"]
    original = source.read_bytes()
    before = load_board(source)
    report = run_coopt_project(REFERENCE, max_iterations=2, out_dir=tmp_path, run_validate=True)
    assert report.validation_summary["error"] == 0
    after = load_board(report.writeback_pcb_path)
    assert len(after.components) == 61
    assert _pins(after) == _pins(before)
    assert {net.name for net in after.nets} == {net.name for net in before.nets}
    assert any(track.id.startswith("cpco_t_") for track in after.tracks)
    assert source.read_bytes() == original
