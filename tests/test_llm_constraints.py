import io
import json
from urllib.error import URLError

import pytest
from pydantic import ValidationError

from cpco.ir import BoardIR, ConstraintContract, DiffPairDef
from cpco.llm import (
    LLMConfig, OpenAICompatibleClient, apply_constraint_patch, build_harness_prompt,
    compile_constraints,
)


@pytest.fixture
def board():
    net_by_ref = {
        "USB1": ["USB_DP", "USB_DM", "5V_IN", "GND"],
        "D1": ["USB_DP", "USB_DM", "GND"],
        "U9": ["USB_DP", "USB_DM", "GND"],
        "U1": ["3V3_SENS", "GND", "SDA"],
        "C1": ["3V3_SENS", "GND"],
        "U2": ["5V_IN", "3V3_SENS", "GND"],
        "C2": ["5V_IN", "GND"],
        "U3": ["5V_IN", "GND"],
        "H4": ["5V_IN", "GND"],
    }
    return BoardIR.model_validate({
        "project_name": "Synthetic test board",
        "components": [
            {
                "id": ref, "designator": ref, "x_mm": index * 3,
                "value": {"U1": "LSM6", "U2": "TPS7A2033", "U9": "CH340"}.get(ref, ""),
                "pads": [{"pad_number": str(pin), "net": net} for pin, net in enumerate(nets, 1)],
            }
            for index, (ref, nets) in enumerate(net_by_ref.items())
        ],
        "diff_pairs": [{"name": "USB", "positive_net": "USB_DP", "negative_net": "USB_DM"}],
    })


@pytest.fixture
def base():
    return ConstraintContract.model_validate({
        "module_groups": [
            {"pack_id": "power-ldo-tps7a2033-u2", "members": ["U2", "C2"], "mode": "elastic"},
            {"pack_id": "sensor-u1", "members": ["U1", "C1"], "mode": "elastic"},
        ],
        "decoupling": [
            {"cap_ref": "C1", "target_ic": "U1", "power_net": "3V3_SENS", "target_pin": "1"},
            {"cap_ref": "C2", "target_ic": "U2", "power_net": "5V_IN", "target_pin": "1"},
        ],
        "layer_policy": {"policy": "both", "locked_layers": {"U2": "TOP"}},
    })


def test_chinese_constraint_primitives(board, base):
    contract, report = compile_constraints(board, """单面贴片，背面惩罚 80，U1 锁定在顶层，C1 放底层，U99 放顶层。
    3V3_SENS 去耦电容 <= 2.2mm；C1 距离 U1 不超过 1.8mm。
    USB_DP/USB_DM 差分对按 USB1 -> D1 -> U9 顺序，最多 1 个过孔，线宽 0.2mm 线距 0.15mm。
    USB1 锁定在板底边，H4 锁在板右边，U3 固定不动，U1 禁止放在 [10, 10, 25, 25]。
    所有模块保持 rigid，电源模块设为 elastic，边缘微调容差 1.5mm。
    电源网络 5V_IN 3V3_SENS 线宽 0.5mm 间距 0.25mm。交换 U1 引脚。""", base_contract=base, mode="rule")

    assert contract.preserve_schematic_pins
    assert report["mode"] == "rule"
    assert any("U99" in warning for warning in report["warnings"])
    assert any("pins" in warning for warning in report["warnings"])
    assert contract.layer_policy.policy == "top_only"
    assert contract.layer_policy.bottom_penalty == 80
    assert contract.layer_policy.locked_layers == {"U2": "TOP", "U1": "TOP", "C1": "BOTTOM"}
    assert {item.cap_ref: item.max_dist_mm for item in contract.decoupling} == {"C1": 1.8, "C2": 2.5}
    assert contract.decoupling[0].target_pin == "1"
    pair, = contract.diff_pairs
    assert (pair.name, pair.flow_chain, pair.max_vias) == ("USB", ["USB1", "D1", "U9"], 1)
    assert (pair.width_mm, pair.gap_mm) == (0.2, 0.15)
    by_ref = {lock.comp_ref: lock for lock in contract.spatial_locks}
    assert by_ref["USB1"].edge == "BOTTOM"
    assert by_ref["H4"].edge == "RIGHT"
    assert by_ref["U3"].lock_type == "fixed"
    assert by_ref["U1"].zone_bbox.max_x_mm == 25
    assert [group.mode for group in contract.module_groups] == ["elastic", "rigid"]
    assert all(group.edge_fallback_tolerance_mm == 1.5 for group in contract.module_groups)
    net_class, = contract.net_classes
    assert (net_class.nets, net_class.width_mm, net_class.clearance_mm) == (["5V_IN", "3V3_SENS"], 0.5, 0.25)
    assert base.layer_policy.policy == "both"


def test_english_rules_and_auto_decoupling(board):
    contract, report = compile_constraints(board, """prefer top; decoupling max 2.0mm;
    diff pair USB_DP USB_DM flow USB1,D1,U9 max 1 vias;
    keep U1 out of [10,10,25,25]; net class power nets 5V_IN,3V3_SENS width 0.5mm clearance 0.25mm.
    Swap pins on U1.""", mode="rule")
    assert contract.layer_policy.policy == "prefer_top"
    assert {item.cap_ref: item.max_dist_mm for item in contract.decoupling}["C1"] == 2.0
    assert contract.diff_pairs[0].flow_chain == ["USB1", "D1", "U9"]
    assert contract.diff_pairs[0].max_vias == 1
    assert contract.spatial_locks[0].zone_bbox.min_y_mm == 10
    assert contract.net_classes[0].nets == ["5V_IN", "3V3_SENS"]
    assert any("pins" in warning for warning in report["warnings"])


def test_rules_reuse_pair_polarity_and_resolve_abbreviated_module_id(board, base):
    board.diff_pairs = [DiffPairDef(name="DP1", positive_net="USB_DM", negative_net="USB_DP")]
    base.module_groups[0].pack_id = "power-ldo-tps7a2033pdbvr-u2"
    contract, report = compile_constraints(board, """power-ldo-tps7a2033-u2 设为 rigid；
    usb_dp/usb_dm 差分对按 usb1 -> d1 -> u9 顺序；3v3_sens去耦距离不超过2毫米。""",
        base_contract=base, mode="rule")
    assert not report["warnings"]
    pair, = contract.diff_pairs
    assert (pair.name, pair.positive_net, pair.negative_net) == ("DP1", "USB_DM", "USB_DP")
    assert pair.flow_chain == ["USB1", "D1", "U9"]
    assert contract.module_groups[0].mode == "rigid"
    assert {item.cap_ref: item.max_dist_mm for item in contract.decoupling} == {"C1": 2, "C2": 2.5}


def test_harness_and_board_reference_validation(board, base):
    prompt = build_harness_prompt(board, "U1 fixed", base)
    for content in ("Synthetic test board", "3V3_SENS", "ConstraintContract", "preserve_schematic_pins", "U1 fixed"):
        assert content in prompt

    patch = {
        "preserve_schematic_pins": False,
        "module_groups": [
            {"pack_id": "power-ldo-tps7a2033-u2", "mode": "rigid"},
            {"pack_id": "broken", "members": ["U1"], "template_offsets_mm": {"U404": [0, 0, 0]}},
        ],
        "layer_policy": {"locked_layers": {"C1": "BOTTOM", "U404": "TOP"}},
        "diff_pairs": [{"name": "n", "positive_net": "USB_DP", "negative_net": "MISSING"}],
        "decoupling": [{"cap_ref": "C404", "target_ic": "U1"}],
        "spatial_locks": [{"comp_ref": "U404", "lock_type": "fixed"}, {"comp_ref": "U1", "lock_type": "fixed"}],
        "net_classes": [{"name": "power", "nets": ["5V_IN", "NO_NET"], "width_mm": 0.5, "clearance_mm": 0.25}],
    }
    contract, report = apply_constraint_patch(board, patch, base)
    assert report["mode"] == "harness"
    assert contract.preserve_schematic_pins
    assert contract.layer_policy.policy == "both"
    assert contract.layer_policy.locked_layers == {"U2": "TOP", "C1": "BOTTOM"}
    assert len(contract.module_groups) == 2
    assert contract.module_groups[0].mode == "rigid"
    assert contract.module_groups[0].members == ["U2", "C2"]
    assert not contract.diff_pairs
    assert len(contract.decoupling) == 2
    assert [lock.comp_ref for lock in contract.spatial_locks] == ["U1"]
    assert not contract.net_classes
    assert all(value in "\n".join(report["warnings"]) for value in ["U404", "C404", "MISSING", "NO_NET", "pins"])
    with pytest.raises(ValidationError):
        apply_constraint_patch(board, {"layer_policy": {"policy": "invalid"}}, base)


def test_http_client_and_api_fallback(board, monkeypatch):
    monkeypatch.setenv("CPCO_LLM_PROVIDER", "openai")
    monkeypatch.setenv("CPCO_LLM_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv("CPCO_LLM_MODEL", "mock-model")
    monkeypatch.setenv("CPCO_LLM_API_KEY", "mock-key")
    monkeypatch.setenv("CPCO_LLM_TIMEOUT_SEC", "3")
    config = LLMConfig.from_env()
    client = OpenAICompatibleClient(config)
    assert client.is_configured()

    def urlopen(request, *, timeout):
        assert timeout == 3
        assert request.full_url == "https://example.invalid/v1/chat/completions"
        assert request.method == "POST"
        assert request.get_header("Authorization") == "Bearer mock-key"
        body = json.loads(request.data)
        assert body["model"] == "mock-model"
        assert body["response_format"] == {"type": "json_object"}
        assert [item["role"] for item in body["messages"]] == ["system", "user"]
        assert "ConstraintContract" in body["messages"][1]["content"]
        return io.BytesIO(json.dumps({
            "choices": [{"message": {"content": '```json\n{"layer_policy": {"policy": "both"}}\n```'}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
        }).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    contract, report = compile_constraints(board, "top only", llm_client=client)
    assert contract.layer_policy.policy == "both"
    assert report["mode"] == "api"
    assert report["usage"]["model"] == "mock-model"
    assert report["usage"]["total_tokens"] == 19
    assert report["usage"]["latency_ms"] >= 0

    def offline(*args, **kwargs):
        raise URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", offline)
    contract, report = compile_constraints(board, "top only", mode="api", llm_client=client)
    assert contract.layer_policy.policy == "top_only"
    assert report["mode"] == "rule"
    assert any("API" in warning for warning in report["warnings"])


def test_environment_requires_cpco_configuration(monkeypatch):
    for field in ("PROVIDER", "BASE_URL", "MODEL", "API_KEY", "TIMEOUT_SEC"):
        monkeypatch.delenv(f"CPCO_LLM_{field}", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    assert not OpenAICompatibleClient(LLMConfig.from_env()).is_configured()
    monkeypatch.setenv("CPCO_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("CPCO_LLM_MODEL", "local-model")
    assert OpenAICompatibleClient(LLMConfig.from_env()).is_configured()
