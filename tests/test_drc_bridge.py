from pathlib import Path

import pytest

from cpco.eprj3 import run_pcb_drc


@pytest.fixture
def pcb(tmp_path):
    path = tmp_path / "PCB1.epcb2"
    path.write_text(
        '{"type":"DOCHEAD","ticket":1}||{"docType":"PCB","uuid":"pcb-1"}|',
        encoding="utf-8",
    )
    return path


class EditorCli:
    executable = "lceda-pro"

    def __init__(self, pcb: Path, *, connected=False, result=None, errors=0):
        self.pcb = pcb
        self.connected = connected
        self.result = result
        self.errors = errors
        self.invoked = False

    def validate_file(self, path, *, lenient):
        assert path == self.pcb and lenient
        return {
            "summary": {"error": self.errors, "warning": 1},
            "problems": [{"severity": "warning", "code": "PCB_WARNING", "message": "Sample warning"}],
        }

    def doctor(self):
        return {"available": True, "doctor": {"connected": self.connected}}

    def _value(self, *args):
        if args == ("session", "list"):
            return [
                {"path": str(self.pcb), "sessionId": "hidden", "headless": True, "status": "alive"},
                {"path": str(self.pcb), "sessionId": "visible", "headless": False, "status": "alive"},
            ]
        assert args[:4] == ("invoke", "--session", "visible", "--code")
        assert 'doc.uuid !== "pcb-1"' in args[4]
        assert "pcb_Drc.check(false, false, true)" in args[4]
        self.invoked = True
        return self.result


def test_editor_disconnected_preserves_format_and_geometry(pcb):
    cli = EditorCli(pcb)
    report = run_pcb_drc(pcb, cli=cli)
    assert report.native_drc_status == "editor_disconnected"
    assert not report.native_drc_available
    assert "JLCEDA Pro" in report.native_drc_note
    assert report.format_validate_errors == 0
    assert report.format_validate_warnings == 1
    assert report.pre_drc_summary["hard_violations"] == 0
    assert [(v.source, v.severity) for v in report.violations] == [("format_validate", "warning")]
    assert not cli.invoked
    assert report.passed


def test_native_error_is_reported_with_real_object_refs(pcb):
    cli = EditorCli(pcb, connected=True, result={
        "state": "failed", "failedItems": 0, "totalCount": 1,
        "violations": [{
            "errorType": "Clearance", "explanation": "Copper clearance below rule",
            "obj1": "line1", "obj2": "via2",
        }],
    })
    report = run_pcb_drc(pcb, cli=cli)
    assert cli.invoked
    assert report.native_drc_available and report.native_drc_status == "executed"
    native, = [v for v in report.violations if v.source == "native_pcb_drc"]
    assert (native.code, native.severity, native.message, native.refs) == (
        "Clearance", "error", "Copper clearance below rule", ["line1", "via2"],
    )
    assert not report.passed


def test_incomplete_native_data_is_not_marked_executed(pcb):
    cli = EditorCli(pcb, connected=True, result={
        "state": "incomplete", "failedItems": 2, "totalCount": 0, "violations": [],
    })
    report = run_pcb_drc(pcb, cli=cli)
    assert report.native_drc_status == "error"
    assert report.format_validate_errors == 0
    assert all(v.source != "native_pcb_drc" for v in report.violations)


def test_strict_geometry_and_unavailable_cli():
    project = (Path(__file__).resolve().parents[1] / "benchmarks/boards/BoardC_IMU_4L"
               / "BoardC_IMU_4L.eprj3")

    class NoCli:
        executable = None

    report = run_pcb_drc(project, cli=NoCli(), strict=True)
    assert report.native_drc_status == "cli_unavailable"
    assert report.format_validate_errors is None
    assert report.pre_drc_summary["hard_violations"] > 0
    assert any(v.source == "geometric_pre_drc" for v in report.violations)
    assert not report.passed
