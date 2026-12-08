import json
import subprocess
from pathlib import Path

import pytest

from cpco.cli import main
from cpco.eprj3 import LcedaCli, LcedaCliError


def test_inspect_cli_reads_standalone_pcb(tmp_path, capsys):
    pcb = tmp_path / "Standalone.epcb2"
    pcb.write_text('{"type":"DOCHEAD","ticket":1}||{"docType":"PCB"}|', encoding="utf-8")
    assert main(["inspect", str(pcb), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["project_name"] == "Standalone"
    assert summary["copper_layer_count"] == 2
    assert summary["component_count"] == 0


def test_validate_cli_reports_validation_errors(monkeypatch, tmp_path, capsys):
    pcb = tmp_path / "broken.epcb2"
    pcb.touch()

    def run(cmd, **kwargs):
        assert cmd[1:3] == ["format", "validate"]
        assert "--lenient" not in cmd
        report = {"ok": False, "summary": {"error": 1, "warning": 0}, "problems": []}
        return subprocess.CompletedProcess(cmd, 1, json.dumps({"ok": True, "value": report}), "")

    monkeypatch.setattr("cpco.eprj3.cli_bridge.shutil.which", lambda name: name)
    monkeypatch.setattr("cpco.eprj3.cli_bridge.subprocess.run", run)
    assert main(["validate", str(pcb), "--strict", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["summary"]["error"] == 1


def test_import_closes_session_on_invoke_failure(monkeypatch, tmp_path):
    archive = tmp_path / "test.epro2"
    archive.write_bytes(b"dummy archive")
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd[1:])
        assert kwargs["capture_output"] and kwargs["encoding"] == "utf-8"
        if cmd[1] == "open":
            assert cmd[2:] == ["--headless", "true"]
            value = {"ok": True, "value": {"sessionId": "test-session"}}
        elif cmd[1] == "invoke":
            script = Path(cmd[cmd.index("--code-file") + 1])
            assert "ZHVtbXkgYXJjaGl2ZQ==" in script.read_text(encoding="utf-8")
            value = {"ok": False, "error": {"message": "import failed"}}
        else:
            value = {"ok": True, "value": True}
        return subprocess.CompletedProcess(cmd, int(not value["ok"]), json.dumps(value), "")

    monkeypatch.setattr("cpco.eprj3.cli_bridge.subprocess.run", run)
    with pytest.raises(LcedaCliError, match="import failed"):
        LcedaCli("lceda-pro").import_epro2(archive, tmp_path / "out")
    assert calls[-1] == ["session", "close", "--session", "test-session", "--destroy"]
