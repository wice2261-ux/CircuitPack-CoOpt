"""Controlled comparisons use a real router and real geometric audits."""

import json

from coopt_v2.cli import main
from coopt_v2.eval.ablation import format_agent_ablation
from coopt_v2.router.rust_router import find_rust_router


def test_ablation_cli(tmp_path, capsys):
    router = "rust" if find_rust_router() else "reference"
    assert main(["ablate-agent", "--router", router, "--out-dir", str(tmp_path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((tmp_path / "ablation.json").read_text(encoding="utf-8"))
    assert "top_only_allow_bottom (R1)" in format_agent_ablation(report)
    for key in ("experiment_a", "experiment_b"):
        baseline, advised = report[key]
        for field in ("trial_budget", "seed", "candidate_limit", "target_nets", "design_intents"):
            assert baseline[field] == advised[field]
        assert baseline["estimated_tokens"] == 0 and not baseline["advisor_decisions"]
        for row in (baseline, advised):
            assert row["trial_count"] == len(row["trials"]) <= row["trial_budget"]
            assert row["tier0"] == 0 and row["pin_net_invariant"]

    baseline, ranked = report["experiment_a"]
    assert baseline["trial_count"] == ranked["trial_count"] == 1
    assert ranked["module_disturbance_mm"] == ranked["rotated_modules"] == 0
    assert 0 < ranked["estimated_tokens"] < 300
    decision, = ranked["advisor_decisions"]
    assert decision["tier"] == "level1_rank" and decision["applied"]
    if router == "rust":
        preview, = baseline["trials"]
        chosen, = ranked["trials"]
        assert preview["action"] == "port_channel_preview"
        # Check the trial itself, even if the incumbent survived rejection.
        assert preview["score"][:3] == [0, 0, -1.0]
        assert chosen["accepted"] is True
        if preview["accepted"]:
            assert baseline["module_disturbance_mm"] > 0 or baseline["rotated_modules"] > 0
        else:
            assert chosen["score"] < preview["score"]
        assert baseline["connected_endpoints"] == ranked["connected_endpoints"] == 42
        assert baseline["tier1"] == ranked["tier1"] == 0
        assert decision["verified_improved"]

    stuck, recovered = report["experiment_b"]
    assert stuck["connected_endpoints"] < stuck["total_endpoints"] and stuck["tier1"] > 0
    assert not stuck["bottom_components"] and not stuck["equity_waivers"]
    assert stuck["trials"] == recovered["trials"][:-1]
    assert recovered["connected_endpoints"] == recovered["total_endpoints"] == 2
    assert recovered["tier1"] == 0 and recovered["bottom_components"] == ["R1"]
    assert 0 < recovered["estimated_tokens"] < 1000
    waiver, = recovered["equity_waivers"]
    assert waiver["verified"] and waiver["waived_rule"] == "top_only_allow_bottom"
    assert waiver["target_refs"] == ["R1"]
