"""P1-B end-to-end CLI tests for `cpco resume --eco-patch` and release-gate safety."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil

import pytest

from coopt_v2.query import EngineeringSession
from cpco import cli
from cpco.eprj3 import resolve_project_files
from cpco.orchestrator import CoOptReport


@pytest.fixture
def project(tmp_path):
    root = Path(__file__).resolve().parents[1] / "benchmarks/boards/BoardA_USB_Power"
    return shutil.copytree(root, tmp_path / "project") / "BoardA_USB_Power.eprj3"


def _pcb_hash(project: Path) -> bytes:
    pcb = resolve_project_files(project)["pcb_path"]
    return sha256(pcb.read_bytes()).digest()


def _query_digests(project: Path, capsys) -> tuple[str, str, str]:
    assert cli.main(["query", str(project), "inspect_board", "--args", json.dumps({"sections": ["capabilities"]}), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    return data["board_digest"], data["contract_digest"], data["rule_digest"]


def test_resume_cli_stale_digest_rejected(project, tmp_path, capsys):
    before = _pcb_hash(project)
    patch = tmp_path / "stale_eco.json"
    patch.write_text(
        json.dumps({
            "schema_version": "2.1",
            "base_board_digest": "sha256:0000000000000000",
            "target_comp_refs": ["C5"],
            "max_unfreeze_hops": 0,
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    code = cli.main([
        "resume", str(project), "--eco-patch", str(patch),
        "--out-dir", str(out_dir), "--write-back", "--allow-partial-writeback", "--no-report", "--json",
    ])
    assert code == 1
    report = CoOptReport.model_validate_json(capsys.readouterr().out)
    assert report.eco_report is not None
    assert report.eco_report["accepted"] is False
    assert any("STALE_BASE_DIGEST" in r for r in report.eco_report["rejection_reasons"])
    assert report.writeback_pcb_path is None
    assert report.release_status == "ECO_ROLLED_BACK"
    assert _pcb_hash(project) == before


def test_resume_cli_rollback_never_overwrites_source(project, tmp_path, capsys):
    before = _pcb_hash(project)
    bd, cd, rd = _query_digests(project, capsys)
    session = EngineeringSession.from_path(project)
    assert (bd, cd, rd) == (session.board_digest, session.contract_digest, session.rule_digest)

    patch = tmp_path / "conflict_eco.json"
    patch.write_text(
        json.dumps({
            "schema_version": "2.1",
            "base_board_digest": bd,
            "base_contract_digest": cd,
            "base_rule_digest": rd,
            "target_comp_refs": ["C5"],
            "protected_comp_refs": ["C5"],
            "max_unfreeze_hops": 0,
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_rollback"
    code = cli.main([
        "resume", str(project), "--eco-patch", str(patch),
        "--out-dir", str(out_dir), "--write-back", "--allow-partial-writeback", "--no-report", "--json",
    ])
    assert code == 1
    report = CoOptReport.model_validate_json(capsys.readouterr().out)
    assert report.eco_report is not None
    assert report.eco_report["accepted"] is False
    assert "PROTECTED_TARGET_CONFLICT:C5" in report.eco_report["rejection_reasons"]
    assert report.writeback_pcb_path is None
    assert report.release_eligible is False
    assert report.release_status == "ECO_ROLLED_BACK"
    assert (out_dir / "eco_history.json").is_file()
    assert _pcb_hash(project) == before


def test_resume_cli_accepted_release_gate_offline(project, tmp_path, capsys):
    before = _pcb_hash(project)
    bd, cd, rd = _query_digests(project, capsys)
    patch = tmp_path / "ok_eco.json"
    patch.write_text(
        json.dumps({
            "schema_version": "2.1",
            "base_board_digest": bd,
            "base_contract_digest": cd,
            "base_rule_digest": rd,
            "target_comp_refs": ["C5"],
            "protected_comp_refs": ["C6"],
            "max_unfreeze_hops": 0,
            "time_budget_s": 10.0,
            "intent_patch": {
                "schema_version": "2.1",
                "intents": [
                    {
                        "kind": "spatial_relation",
                        "intent_id": "eco_neighbors",
                        "relation": "near",
                        "subject_refs": ["C5"],
                        "object_refs": ["C6"],
                        "max_dist_mm": 50.0,
                    }
                ],
            },
        }),
        encoding="utf-8",
    )

    # Without --allow-partial-writeback, offline run must NOT overwrite source PCB.
    out_dir_1 = tmp_path / "out_safe"
    code = cli.main([
        "resume", str(project), "--eco-patch", str(patch),
        "--out-dir", str(out_dir_1), "--write-back", "--no-report", "--json",
    ])
    report_1 = CoOptReport.model_validate_json(capsys.readouterr().out)
    assert code == 0, report_1.eco_report
    assert report_1.eco_report is not None and report_1.eco_report["accepted"] is True
    assert report_1.release_eligible is False
    assert report_1.release_status == "CANDIDATE_NOT_RELEASE_ELIGIBLE"
    assert report_1.writeback_pcb_path is None
    assert report_1.candidate_pcb_path is not None
    assert (out_dir_1 / "eco_history.json").is_file()
    assert _pcb_hash(project) == before

    # With --allow-partial-writeback, explicit offline writeback is permitted.
    out_dir_2 = tmp_path / "out_write"
    code = cli.main([
        "resume", str(project), "--eco-patch", str(patch),
        "--out-dir", str(out_dir_2), "--write-back", "--allow-partial-writeback", "--no-report", "--json",
    ])
    report_2 = CoOptReport.model_validate_json(capsys.readouterr().out)
    assert code == 0, report_2.eco_report
    assert report_2.eco_report is not None and report_2.eco_report["accepted"] is True
    assert report_2.writeback_pcb_path == str(resolve_project_files(project)["pcb_path"])
