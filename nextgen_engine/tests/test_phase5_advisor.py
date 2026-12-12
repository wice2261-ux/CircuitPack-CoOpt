"""Isolated tests of advisor boundaries, budgets and offline replay."""

import io
import json

import pytest

from coopt_v2.advisor import AdvisorConfig, TwoTierAdvisor, estimate_tokens
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, ConflictWitness, Contractv2, LayerPolicyV2, ModuleGroupV2, ZoneHint,
)


def witness(ref="CLK"):
    return ConflictWitness(witness_id="w", kind="unconnected_endpoint", object_refs=[ref],
                           region_bbox=BBox2D.from_bounds((0, 0, 2, 2)), evidence_level="CAPACITY_CUT_PROOF")


CHOICES = [
    dict(id="a", action="rotate_rigid_group", disturbs_verified_module=True, delta_overflow_mm=-.30),
    dict(id="b", action="reroute_branch", disturbs_verified_module=False, delta_overflow_mm=-.24),
]
INTENT = ["retain_verified_module_layout"]


def test_off_no_calls():
    advisor = TwoTierAdvisor(responder=lambda _: pytest.fail("unexpected call"))
    assert advisor.rank_stagnation_choices(witness(), 2, CHOICES, INTENT) is None
    assert advisor.advise_urban_zones(None, None) is None
    assert advisor.issue_equity_waiver(None, None, None, []) is None
    assert not advisor.calls and not advisor.decisions and advisor.total_tokens == 0


def test_intent_trigger_cache_and_cap():
    advisor = TwoTierAdvisor(AdvisorConfig(mode="rule", max_l1_calls=1))
    rank = advisor.rank_stagnation_choices
    assert rank(witness(), 1, CHOICES) is None
    assert rank(witness(), 1, [CHOICES[0], dict(CHOICES[1], delta_overflow_mm=.5)], INTENT) is None
    assert rank(witness(), 1, CHOICES, INTENT) == "b"
    assert 0 < advisor.total_tokens < 300
    assert rank(witness(), 3, CHOICES[::-1], INTENT) == "b"
    assert advisor.decisions[-1].cache_hit and advisor.decisions[-1].tokens.total_tokens == 0
    assert rank(witness("CLK2"), 2, CHOICES, INTENT) is None
    assert rank(witness(), 2, CHOICES, ["minimize_vias"]) is None
    assert len(advisor.decisions) == 2


def test_rule_intents():
    advisor = TwoTierAdvisor(AdvisorConfig(mode="rule"))
    choices = CHOICES + [dict(id="c", action="diff_pair_uncross", delta_overflow_mm=-.31)]
    assert advisor.rank_stagnation_choices(witness(), 1, choices, ["minimize_vias"]) == "a"
    assert advisor.rank_stagnation_choices(witness(), 1, choices, ["prioritize_diff_pair"]) == "c"


@pytest.mark.parametrize("patch", [{"case": "other", "try_first": "b"},
                                   {"case": witness().signature[:10], "try_first": "invented"}])
def test_invalid_choice_rejected(patch):
    advisor = TwoTierAdvisor(AdvisorConfig(mode="api"), responder=lambda _: patch)
    assert advisor.rank_stagnation_choices(witness(), 2, CHOICES) is None
    assert advisor.total_tokens and advisor.decisions[-1].tokens.estimated
    assert not advisor.decisions[-1].applied


def test_api(monkeypatch):
    monkeypatch.setenv("CPCO_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("CPCO_LLM_MODEL", "test-model")
    monkeypatch.setenv("CPCO_LLM_BASE_URL", "https://mock.invalid/v1/")
    monkeypatch.setenv("CPCO_LLM_API_KEY", "secret")

    def respond(call, timeout):
        assert timeout == 5 and call.full_url == "https://mock.invalid/v1/chat/completions"
        assert call.headers["Authorization"] == "Bearer secret"
        body = json.loads(call.data)
        assert body["model"] == "test-model"
        payload = json.loads(body["messages"][1]["content"])
        message = json.dumps(dict(case=payload["case"], try_first="b"))
        return io.BytesIO(json.dumps(dict(choices=[dict(message=dict(content=message))],
                                          usage=dict(prompt_tokens=33, completion_tokens=7))).encode())

    monkeypatch.setattr("urllib.request.urlopen", respond)
    advisor = TwoTierAdvisor(AdvisorConfig(mode="api", timeout_s=5))
    assert advisor.rank_stagnation_choices(witness(), 2, CHOICES) == "b"
    log = advisor.decisions[0]
    assert not log.tokens.estimated and log.tokens.total_tokens == 40
    assert "secret" not in log.model_dump_json()


def test_harness_replay(tmp_path):
    advisor = TwoTierAdvisor(AdvisorConfig(mode="harness"), harness_dir=tmp_path)
    assert advisor.rank_stagnation_choices(witness(), 2, CHOICES) is None
    prompt, = tmp_path.glob("*.prompt.json")
    payload = json.loads(prompt.read_text(encoding="utf-8"))["payload"]
    patch = prompt.with_name(prompt.name.replace(".prompt.", ".patch."))
    patch.write_text(json.dumps(dict(case=payload["case"], try_first="a")), encoding="utf-8")
    advisor.reset()
    assert advisor.rank_stagnation_choices(witness(), 2, CHOICES) == "a"


def test_urban_respects_explicit_targets_and_cap():
    board = BoardIRv2(components=[ComponentV2(id="ic", designator="U1"), ComponentV2(id="r", designator="R1")])
    contract = Contractv2(module_groups=[ModuleGroupV2(pack_id="pack", members=["ic"])],
                          zone_hints=[ZoneHint(hint_id="user", targets=["U1"], preferred_zone="WEST")])
    zones = [dict(hint_id=ref, targets=[ref], preferred_zone="EAST") for ref in ("pack", "unknown", "R1")]
    advisor = TwoTierAdvisor(AdvisorConfig(mode="api", enable_pass0_urban=True), responder=lambda _: dict(zones=zones))
    hint, = advisor.advise_urban_zones(board, contract)
    assert hint.targets == ["R1"] and contract.zone_hints[0].preferred_zone == "WEST"
    assert advisor.advise_urban_zones(board, contract) is None
    payload = advisor.decisions[0].request_payload
    assert "tracks" not in payload and estimate_tokens(payload) < 2000


@pytest.mark.parametrize("rule,ref", [("ignore_keepout", "R1"), ("top_only_allow_bottom", "U1"),
                                      ("top_only_allow_bottom", "R2"), ("top_only_allow_bottom", "R1")])
def test_equity_guard_and_budget(rule, ref):
    board = BoardIRv2(components=[ComponentV2(id=r, designator=r, locked=r == "R2") for r in ["R1", "R2", "U1"]])
    contract = Contractv2(layer_policy=LayerPolicyV2(policy="top_only"))
    advisor = TwoTierAdvisor(AdvisorConfig(mode="api"),
                             responder=lambda _: dict(waived_rule=rule, target_refs=[ref]))
    result = advisor.issue_equity_waiver(board, contract, witness(), ["reroute_branch"])
    assert 0 < advisor.total_tokens < 1000
    assert advisor.issue_equity_waiver(board, contract, witness(), []) is None
    assert "R2" not in json.dumps(advisor.decisions[0].request_payload)
    if ref == "R1" and rule == "top_only_allow_bottom":
        assert result and not result.verified and not contract.equity_waivers
    else:
        assert result is None
