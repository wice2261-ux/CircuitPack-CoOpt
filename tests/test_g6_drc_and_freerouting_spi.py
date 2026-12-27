import json
from pathlib import Path
import subprocess
import sys

import pytest

from coopt_v2.eval.auditor import AuditReportV2
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, NetClassV2, PadV2, PlacementPlanV2, RoutingResultV2,
)
from cpco.eprj3 import LcedaCliError, load_board, resolve_project_files, run_pcb_drc, summarize_native_drc
from cpco.ir import ConstraintContract
from cpco.llm.agent_loop import create_shared_agent_client, review_downstream_audit
from cpco.spi import (
    EngineError, IdentityPlacementEngine, PlacementRequest, RoutingOutput, RoutingRequest, load_routing_engine,
)
from plugins_examples import freerouting_spi_router as plugin


class Editor:
    executable = "mock"
    closed = False

    def __init__(self, operation):
        self.operation = operation

    def validate_file(self, path, *, lenient):
        self.validated = path
        return {"summary": {"error": 0, "warning": 1},
                "problems": [{"severity": "warning", "code": "FORMAT"}]}

    def doctor(self):
        return {"connected": False}

    def _value(self, *args):
        if args[0] == "open":
            assert args[3:] == ("--headless", "true")
            self.staged = resolve_project_files(args[2])["pcb_path"]
            return {"sessionId": "test"}
        if args[0] == "invoke":
            assert args[1:4] == ("--session", "test", "--code-file")
            return self.operation(self.staged, Path(args[4]).read_text(encoding="utf-8"))
        assert args == ("session", "close", "--session", "test", "--destroy")
        self.closed = True


@pytest.fixture
def project(tmp_path):
    index = tmp_path / "source" / "test.eprj3"
    pcb = index.parent / "pcb" / "test.epcb2"
    pcb.parent.mkdir(parents=True)
    index.write_text("{}")
    pcb.write_text('{"type":"DOCHEAD","ticket":1}||{"docType":"PCB","uuid":"test"}|')
    return index, pcb


def test_native_override_and_summary(project, tmp_path):
    index, pcb = project
    original = pcb.read_bytes()
    candidate = tmp_path / "candidate.epcb2"
    candidate.write_bytes(original.replace(b'"ticket":1', b'"ticket":2'))

    def check(staged, script):
        assert staged not in (candidate, pcb) and staged.read_bytes() == candidate.read_bytes()
        assert script.index("waitForDocumentReady") < script.index("pcb_Drc.check(false, false, true)")
        assert "getDrcResult()" in script
        staged.write_bytes(b"modified")
        return {"state": "failed", "failedItems": 0, "totalCount": 2, "violations": [
            {"errorType": "Spacing", "explanation": "gap", "obj1": "a", "obj2": "b"},
            {"errorType": "Spacing", "explanation": "margin", "obj1": "c", "severity": "warning"},
        ]}

    cli = Editor(check)
    report = run_pcb_drc(index, cli=cli, allow_headless=True, pcb_override=candidate)
    assert cli.closed and not cli.staged.exists() and cli.validated == candidate
    assert pcb.read_bytes() == original and candidate.read_bytes() != b"modified"
    summary = summarize_native_drc(report)
    assert summary["native_drc_status"] == "executed" and summary["native_drc_available"]
    assert summary["counts_by_code"] == {"Spacing": 2}
    assert summary["error_count"] == summary["warning_count"] == 1
    assert summary["error_refs"] == ["a", "b"] and summary["affected_refs"] == ["a", "b", "c"]
    assert not summary["passed"] and "gap" in summary["sample_messages"][0]


@pytest.mark.parametrize("violations", [[], None])
def test_clean_native_result(project, violations):
    index, _ = project
    cli = Editor(lambda *_: {"state": "passed", "totalCount": 0, "failedItems": 0, "violations": violations})
    summary = summarize_native_drc(run_pcb_drc(index, cli=cli, allow_headless=True))
    assert summary["passed"] and summary["counts_by_code"] == {} and cli.closed


def test_sibling_discovery_and_session_cleanup(project, tmp_path):
    _, pcb = project

    def fail(*args):
        raise LcedaCliError("timeout")

    cli = Editor(fail)
    assert run_pcb_drc(pcb, cli=cli, allow_headless=True).native_drc_status == "error"
    assert cli.closed
    standalone = tmp_path / "alone.epcb2"
    standalone.write_bytes(pcb.read_bytes())
    report = run_pcb_drc(standalone, cli=cli, allow_headless=True)
    assert report.native_drc_status == "editor_disconnected" and ".eprj3" in report.native_drc_note
    assert not summarize_native_drc(report)["passed"]


@pytest.mark.parametrize("mode", ["rule", "api"])
def test_native_pad_scopes_revision_on_connected_board(mode):
    board = BoardIRv2(components=[ComponentV2(id="chip", designator="U1", pads=[
        PadV2(pad_id="a", pad_number="1", net="feed", width_mm=.2, height_mm=.2),
    ])])
    contract = Contractv2(net_classes=[NetClassV2(name="power", nets=["feed"], width_mm=.4, clearance_mm=.15)])
    seen = []

    def respond(payload):
        seen.append(json.dumps(payload))
        return {"verdict": "revise_constraints", "net_class_neck_down": ["power"]}

    client, _ = create_shared_agent_client(mode, responder=respond)
    decision, record, revised = review_downstream_audit(
        board, PlacementPlanV2.from_board(board), RoutingResultV2(), contract,
        AuditReportV2(connected_endpoints=1, total_endpoints=1), mode=mode, client=client,
        native_drc_summary={"error_count": 1, "counts_by_code": {"Spacing": 1}, "error_refs": ["chipa"]},
    )
    assert decision.verdict == "revise_constraints" and record.applied and revised is not None
    assert "Spacing" in decision.rationale and decision.net_class_neck_down == ["power"]
    if mode == "api":
        assert "native_drc_summary" in seen[0] and "Spacing" in seen[0]


@pytest.fixture
def routing_request():
    project = Path(__file__).resolve().parents[1] / "benchmarks/boards/BoardB_MCU_Base/BoardB_MCU_Base.eprj3"
    board = load_board(project)
    contract = ConstraintContract()
    placement = IdentityPlacementEngine().place(PlacementRequest(board=board, contract=contract))
    placement.poses[0].x_mm += .1
    return RoutingRequest(board=board, placement=placement, contract=contract)


def test_plugin_loading_and_missing_binary(monkeypatch, routing_request):
    monkeypatch.delenv("CPCO_FREEROUTING_EXE", raising=False)
    monkeypatch.setattr(plugin.shutil, "which", lambda name: None)
    for spec in ("freerouting", "plugins_examples.freerouting_spi_router:FreeRoutingSPIEngine"):
        engine = load_routing_engine(spec)
        assert isinstance(engine, plugin.FreeRoutingSPIEngine)
        with pytest.raises(EngineError, match="CPCO_FREEROUTING_EXE"):
            engine.route(routing_request)


@pytest.mark.parametrize("bridge", [False, True])
def test_freerouting_staged_roundtrip(monkeypatch, tmp_path, routing_request, bridge):
    exe = tmp_path / "mock.exe"
    exe.touch()
    monkeypatch.setenv("CPCO_FREEROUTING_EXE", str(exe))
    source = resolve_project_files(routing_request.board.project_path)["pcb_path"]
    before = source.read_bytes()

    def operation(pcb, script):
        assert pcb != source
        if "getDsnFile" in script:
            assert "waitForDocumentReady" in script
            board = load_board(pcb)
            assert board.components[0].x_mm == pytest.approx(routing_request.placement.poses[0].x_mm)
            assert all(obj.locked for obj in board.tracks + board.vias)
            return {"text": "(pcb)"}
        assert "importAutoRouteSesFile" in script and "pcb_Document.save" in script
        return {"saved": True}

    def run(cmd, *, cwd, timeout, capture_output):
        root = Path(cwd)
        assert root == editor.staged.parents[2] and root != Path.cwd()
        assert cmd == [str(exe), "-de", str(root / "board.dsn"), "-do", str(root / "board.ses"),
                       "-mp", "50", "-l", "en"]
        assert Path(cmd[2]).read_bytes() == b"(pcb)"
        Path(cmd[4]).write_bytes(b"(session)")
        return subprocess.CompletedProcess(cmd, 0)

    editor = Editor(operation)
    monkeypatch.setattr(plugin, "LcedaCli", lambda **kwargs: editor)
    monkeypatch.setattr(plugin.subprocess, "run", run)
    if bridge:
        src, dest = tmp_path / "in.json", tmp_path / "out.json"
        src.write_text(routing_request.model_dump_json(), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["router", "--input", str(src), "--output", str(dest)])
        plugin.main()
        output = RoutingOutput.model_validate_json(dest.read_bytes())
    else:
        output = load_routing_engine("freerouting").route(routing_request)
    assert output.result.engine_name == "freerouting_spi" and output.feedback.unrouted_nets
    assert editor.closed and not editor.staged.exists() and source.read_bytes() == before
