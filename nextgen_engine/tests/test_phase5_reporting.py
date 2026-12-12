"""End-to-end advisor reporting and rollback of an ineffective exception."""

import json
from pathlib import Path

import pytest

from coopt_v2.advisor import AdvisorConfig, TwoTierAdvisor
from coopt_v2.cli import main
from coopt_v2.eval.ablation import build_clock_escape
from coopt_v2.orchestrator.coopt_v2 import CounterfactualOrchestratorV2
from coopt_v2.router import ReferenceRoutingEngineV2
from coopt_v2.router.rust_router import find_rust_router
from test_phase2_planner import region


def test_unrecoverable_escape_rolls_back_waiver():
    request = build_clock_escape()
    request.board.geometry_regions.append(region("wall", "keepout", 7, 0, 8, 2, prohibit_types=["TRACK"]))
    advisor = TwoTierAdvisor(AdvisorConfig(mode="rule", max_l1_calls=0))
    loop = CounterfactualOrchestratorV2(ReferenceRoutingEngineV2(), rounds=1)
    result = loop.run(request.board, request.contract, advisor=advisor, target_nets=request.target_nets)
    event = result.advisor_decisions[-1]
    assert event.tier == "level2_equity" and event.applied and not event.verified_improved
    assert not result.equity_waivers and not result.contract.equity_waivers
    assert not request.contract.equity_waivers
    assert not result.snapshots[-1]["accepted"]
    assert result.snapshots[-1]["poses"] == result.snapshots[0]["poses"]
    assert result.audit.unconnected_endpoints


@pytest.mark.skipif(find_rust_router() is None, reason="requires compiled Rust router")
def test_run_emits_snapshot_payload(tmp_path):
    project = Path(__file__).resolve().parents[2] / "benchmarks/boards/BoardB_MCU_Base/BoardB_MCU_Base.eprj3"
    assert main(["run", str(project), "--router", "rust", "--advisor", "rule", "--emit-html",
                 "--intent", "minimize_vias", "--intent", "retain_verified_module_layout",
                 "--rounds", "1", "--out-dir", str(tmp_path)]) == 0
    payload = json.loads((tmp_path / "report_v2_payload.json").read_text(encoding="utf-8"))
    report = json.loads((tmp_path / "coopt_v2_report.json").read_text(encoding="utf-8"))
    assert report["design_intents"] == ["minimize_vias", "retain_verified_module_layout"]
    assert report["advisor_decisions"] == payload["advisor_decisions"]
    assert payload["board"]["geometry_regions"] and payload["contract"] == report["contract"]
    assert payload["snapshots"][0]["iteration"] == 0
    final = payload["snapshots"][-1]
    assert final["tracks"] and len(final["poses"]) == report["components"]
    assert final["audit_summary"]["connected_endpoints"] == report["connected_endpoints"]
    assert final["audit_summary"]["tier0"] == 0
    assert "optical_alignment_score" in final["audit_summary"]
    assert "<html" in (tmp_path / "report_v2.html").read_text(encoding="utf-8").lower()
