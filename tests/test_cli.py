import json
import shutil
import subprocess
from pathlib import Path

import pytest

from cpco.cli import main
from cpco.eprj3 import LcedaCli, LcedaCliError

REFERENCE = Path(__file__).resolve().parents[1] / "work_temp/cli-probe/imu_out/IMU/IMU.eprj3"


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


def test_drc_cli_without_native(monkeypatch, tmp_path, capsys):
    pcb = tmp_path / "PCB1.epcb2"
    pcb.write_text('{"type":"DOCHEAD","ticket":1}||{"docType":"PCB"}|', encoding="utf-8")
    monkeypatch.setattr(LcedaCli, "_find_executable", staticmethod(lambda: "lceda-pro"))

    def validate(self, path, *, lenient):
        assert path == pcb and lenient
        return {"summary": {"error": 0, "warning": 0}, "problems": []}

    monkeypatch.setattr(LcedaCli, "validate_file", validate)
    monkeypatch.setattr(LcedaCli, "doctor", lambda self: pytest.fail("--no-native called doctor"))
    assert main(["drc", str(pcb), "--no-native", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["passed"] and data["format_validate_errors"] == 0
    assert data["pre_drc_summary"]["hard_violations"] == 0


def test_benchmark_cli_accepts_repeatable_candidates(tmp_path, capsys):
    project = (Path(__file__).resolve().parents[1] / "benchmarks/boards/BoardA_USB_Power"
               / "BoardA_USB_Power.eprj3")
    assert main([
        "benchmark", str(project), "--iterations", "1", "--out-dir", str(tmp_path), "--no-html",
        "--candidate", "fixed|identity|builtin", "--candidate", "optimized|builtin|builtin", "--json",
    ]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [entry["label"] for entry in data["entries"]] == ["fixed", "optimized"]
    assert data["winner_label"] in {"fixed", "optimized"}
    assert (tmp_path / "runs" / "fixed" / "coopt_history.json").is_file()
    assert (tmp_path / "benchmark_results.json").is_file()
    assert not (tmp_path / "benchmark.html").exists()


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


@pytest.mark.skipif(not REFERENCE.is_file(), reason="local IMU reference project is unavailable")
def test_pack_commands(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("CPCO_LLM_PROVIDER", "rule")
    pack_root = tmp_path / "packs"
    source_selector = tmp_path / "source-selector.html"

    def invoke(*args):
        assert main([*(str(arg) for arg in args), "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    listing = invoke("decompile", REFERENCE, "--out-dir", pack_root, "--list-only",
                     "--emit-selector", source_selector)
    usb = next(module for module in listing["modules"] if "USB1" in module["members"])
    module_id = usb["pack_id"]
    assert source_selector.is_file()
    assert not pack_root.exists()

    result = invoke("decompile", REFERENCE, "--modules", module_id, "--out-dir", pack_root)
    pack, = map(Path, result["packs"])
    assert (pack / "manifest.json").is_file()
    selector = tmp_path / "selector.html"
    invoke("pack-selector", REFERENCE, "--out", selector)
    assert module_id in selector.read_text(encoding="utf-8")

    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"modules": [{"pack_id": module_id, "mode": "elastic"}]}), encoding="utf-8")
    bundle = invoke("pack-export", REFERENCE, "--out-dir", tmp_path / "bundle", "--select-file", selection,
                    "--no-selector", "--no-include-project")
    assert bundle["selector_html"] is None
    assert bundle["project_copy_dir"] is None
    index = Path(bundle["index_file"])
    assert module_id in index.read_text(encoding="utf-8")
    assert (index.parent / "hwpacks" / pack.name).is_dir()
    assert Path(bundle["catalog_file"]).is_file()

    target = tmp_path / "target"
    shutil.copytree(REFERENCE.parent, target)
    pcb = target / "pcb" / "PCB1.epcb2"
    before = pcb.read_bytes()
    installed = invoke("pack-install", target / REFERENCE.name, pack, "--mode", "elastic",
                       "--sch-only", "--net-map", "USB_5V_IN=HOST_VBUS", "--net-map", "GND=HOST_GND",
                       "--constraints", target / "custom.json", "--anchor=-10,20")
    assert installed["mode"] == "elastic"
    assert installed["net_map"]["USB_5V_IN"] == "HOST_VBUS"
    assert installed["net_map"]["GND"] == "HOST_GND"
    assert installed["inserted_sch_components"] >= len(usb["members"])
    assert installed["inserted_pcb_components"] == 0
    assert pcb.read_bytes() == before
    assert (target / "custom.json").is_file()


def test_compile_cli_text_prompt_and_patch(tmp_path, capsys):
    pcb = tmp_path / "Board.epcb2"
    pcb.write_text(
        '{"type":"DOCHEAD","ticket":1}||{"docType":"PCB"}|\n'
        '{"type":"COMPONENT","id":"first","ticket":2}||{"attrs":{"Designator":"U1"}}|',
        encoding="utf-8",
    )
    instructions = tmp_path / "instructions.txt"
    instructions.write_text("仅顶层", encoding="utf-8")
    compiled = tmp_path / "compiled.json"
    assert main(["compile-constraints", str(pcb), "--text-file", str(instructions), "--mode", "rule",
                 "--out", str(compiled), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "rule"
    assert result["contract"] == json.loads(compiled.read_text(encoding="utf-8"))
    assert result["contract"]["layer_policy"]["policy"] == "top_only"

    command = ["compile-constraints", str(pcb), "--text", "Keep U1 on top", "--emit-prompt"]
    assert main([*command, "--json"]) == 0
    prompt = json.loads(capsys.readouterr().out)["prompt"]
    assert "Keep U1 on top" in prompt
    assert "U1" in prompt
    assert "preserve_schematic_pins" in prompt

    patch = tmp_path / "patch.json"
    patch.write_text(json.dumps({"layer_policy": {"bottom_penalty": 80, "locked_layers": {"U1": "TOP"}},
                                 "preserve_schematic_pins": False}), encoding="utf-8")
    assert main(["compile-constraints", str(pcb), "--apply-json", str(patch), "--base", str(compiled),
                 "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "harness"
    assert result["contract"]["preserve_schematic_pins"] is True
    assert result["contract"]["layer_policy"] == {
        "policy": "top_only", "bottom_penalty": 80, "locked_layers": {"U1": "TOP"},
    }


def test_selector_template_and_fallback_preserve_embedded_payload(tmp_path, monkeypatch):
    from cpco.viz import render_pack_selector_html

    template = tmp_path / "template.html"
    monkeypatch.setattr("cpco.viz.pack_selector._TEMPLATE", template)
    payload = {"project_name": "传感器 </script> & board"}
    fallback = render_pack_selector_html(payload)
    assert fallback.count("</script>") == 1
    assert json.loads(fallback.split('type="application/json">')[1].split("</script>")[0]) == payload

    template.write_text("<script>const data = __CPCO_SELECTOR_DATA__;</script>", encoding="utf-8")
    output = tmp_path / "output" / "selector.html"
    html = render_pack_selector_html(payload, output_path=output)
    assert html == output.read_text(encoding="utf-8")
    assert html.count("</script>") == 1
    assert json.loads(html.removeprefix("<script>const data = ").removesuffix(";</script>")) == payload

def test_coopt_cli_outputs_text_and_json(tmp_path, capsys):
    project = tmp_path / "Demo.eprj3"
    project.write_text('{"name":"Demo","format":"folder"}', encoding="utf-8")
    pcb = tmp_path / "pcb" / "Test.epcb2"
    pcb.parent.mkdir()
    pcb.write_text('{"type":"DOCHEAD","ticket":1}||{"docType":"PCB"}|', encoding="utf-8")
    output = tmp_path / "run"
    args = ["coopt", str(project), "--iterations", "1", "--out-dir", str(output)]
    assert main(args) == 0
    assert "Demo" in capsys.readouterr().out
    assert main([*args, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["best_iteration"] == 1
    assert Path(data["writeback_pcb_path"]).is_file()
    assert Path(data["report_html_path"]).is_file()
    assert json.loads(Path(data["history_json_path"]).read_text(encoding="utf-8")) == data
