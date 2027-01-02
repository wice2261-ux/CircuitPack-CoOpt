"""P0-C3 transport and offline intent-patch integration on disposable projects."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from coopt_v2.query import EngineeringSession, P0C_TOOL_NAMES, P1_TOOL_NAMES, QueryResult
from cpco import cli
from cpco.orchestrator import CoOptReport


PATCH = {"schema_version": "2.1", "intents": [
    dict(kind="spatial_relation", intent_id="neighbors", relation="near", subject_refs=["C5"],
         object_refs=["C6"], max_dist_mm=50),
]}
PAIR = ["C5", "C6"]


@pytest.fixture
def project(tmp_path):
    root = Path(__file__).resolve().parents[1] / "benchmarks/boards/BoardA_USB_Power"
    return shutil.copytree(root, tmp_path / "project") / "BoardA_USB_Power.eprj3"


def _hashes(project):
    return {p: sha256(p.read_bytes()).digest() for p in project.parent.rglob("*") if p.is_file()}


def test_all_p0_tools_stdio_read_only(project):
    before = _hashes(project)
    poses = [dict(comp_ref="C5", x_mm=-100, y_mm=-100)]
    calls = [
        ("inspect_board", dict(sections=["capabilities"])),
        ("query_components", dict(refs=PAIR)),
        ("query_topology", dict(mode="net")),
        ("analyze_space", dict(mode="fit_group", comp_refs=PAIR)),
        ("analyze_space", dict(mode="fit_array", comp_refs=PAIR)),
        ("evaluate_placement", dict(mode="rank_orientations", comp_refs=["U2"])),
        ("evaluate_placement", dict(mode="preview_pose", poses=poses)),
        ("evaluate_placement", dict(mode="preview_sketch", draft=PATCH, time_budget_s=.2)),
        ("evaluate_placement", dict(mode="congestion")),
        ("evaluate_placement", dict(mode="compare", candidate_b=poses)),
        ("validate_intent_draft", dict(draft=PATCH)),
        ("inspect_diagnostics", dict(mode="infeasible")),
        ("check_release_readiness", {}),
        ("query_components", dict(refs=PAIR)),
    ]
    requests = [dict(jsonrpc="2.0", id=0, method="initialize"),
                dict(jsonrpc="2.0", method="notifications/initialized"),
                dict(jsonrpc="2.0", id=1, method="tools/list")]
    requests.extend(dict(jsonrpc="2.0", id=i, method="tools/call", params=dict(name=name, arguments=args))
                    for i, (name, args) in enumerate(calls, 2))
    proc = subprocess.run(
        [sys.executable, "-m", "cpco.cli", "mcp-server", "--project", str(project)],
        input="".join(json.dumps(req) + "\n" for req in requests), capture_output=True,
        encoding="utf-8", check=True, timeout=90,
    )
    assert _hashes(project) == before
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == list(range(len(calls) + 2))
    names = tuple(t["name"] for t in replies[1]["result"]["tools"])
    assert names == P1_TOOL_NAMES
    assert P0C_TOOL_NAMES == tuple(dict.fromkeys(name for name, _ in calls))
    results = []
    for call, reply in zip(calls, replies[2:], strict=True):
        assert not reply["result"]["isError"], (call, reply)
        result = QueryResult.model_validate(reply["result"]["structuredContent"])
        assert result.status != "error" and result.revision == 1
        results.append(result)
    assert len({r.contract_digest for r in results}) == 1
    assert results[1] == results[-1]
    capabilities = results[0].data["capabilities"]
    for name in ("analyze_domain", "plan_eco", "EcoRequest"):
        assert capabilities[name]["status"] == "SUPPORTED"
    for name in ("controlled_impedance", "thermal_physics", "STEP"):
        assert name not in names and capabilities[name]["status"] == "SUPPORTED" and capabilities[name]["phase"] == "P2"
    assert "candidate_regions" in results[3].data and "candidate_sites" in results[4].data
    assert results[6].data["out_of_board_comps"]
    assert results[7].data["receipts"][0]["intent_id"] == "neighbors"
    assert results[8].evidence_level == "HEURISTIC_ESTIMATE"
    assert results[9].data["hpwl_delta_mm"] == pytest.approx(results[6].data["hpwl_delta_mm"])
    assert results[10].data["valid"] and results[10].data["schema_version"] == "2.1"
    assert results[11].data["global_infeasibility_proven"] is False


def test_cli_fit_and_placement_cache_by_content(project, tmp_path, capsys, monkeypatch):
    before = _hashes(project)
    cache = tmp_path / "cache"

    def query(tool, mode):
        args = ["query", str(project), tool, "--mode", mode, "--args", json.dumps({"comp_refs": PAIR}),
                "--cache-dir", str(cache), "--json"]
        assert cli.main(args) == 0, capsys.readouterr().out
        return QueryResult.model_validate_json(capsys.readouterr().out)

    commands = [("evaluate_placement", "rank_orientations"), ("analyze_space", "fit_array")]
    initial = [query(*cmd) for cmd in commands]
    assert initial[0].coverage.total == 2 and "min_feasible_pitch_mm" in initial[1].data
    with monkeypatch.context() as patch:
        patch.setattr(EngineeringSession, "from_path", lambda *a, **kw: pytest.fail("cache miss"))
        assert [query(*cmd) for cmd in commands] == initial
    assert _hashes(project) == before
    stat = project.stat()
    project.write_bytes(project.read_bytes() + b" ")
    os.utime(project, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    for cmd in commands:
        assert query(*cmd).status != "error"
    assert len(list(cache.glob("*.json"))) == 4


def test_cli_offline_intent_patch(project, tmp_path, capsys):
    patch = tmp_path / "intent.json"
    patch.write_text(json.dumps(PATCH), encoding="utf-8")
    before = _hashes(project)
    command = ["coopt", str(project), "--intent-patch", str(patch), "--agent-mode", "off",
               "--iterations", "1", "--time-budget", "3", "--repour", "off", "--no-report", "--json"]

    def run():
        assert cli.main(command) == 0, capsys.readouterr().out
        report = CoOptReport.model_validate_json(capsys.readouterr().out)
        assert report.agent_loop is None
        receipt, = report.intent_receipts
        assert receipt["intent_id"] == "neighbors" and receipt["status"] == "COMPILED"
        item, = [e for e in report.intent_evaluations if e["intent_id"] == receipt["intent_id"]]
        assert item["status"] == "SATISFIED" and "independent_auditor" in item["consumers"]
        return receipt, item["status"], item["residual_mm"]

    assert run() == run()
    assert _hashes(project) == before
