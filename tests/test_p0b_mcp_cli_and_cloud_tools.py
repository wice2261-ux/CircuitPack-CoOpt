"""End-to-end checks for the three read-only P0-B query channels."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from coopt_v2.query import EngineeringSession, P0C_TOOL_NAMES, P1_TOOL_NAMES, QueryResult, mcp_tool_schemas
from cpco import __version__, cli
from cpco.mcp_server import MCPServer


@pytest.fixture(scope="module")
def boardc_eprj3():
    return Path(__file__).resolve().parents[1] / "benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3"


def _rpc(request_id, method, **params):
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}


def test_mcp_subprocess(boardc_eprj3):
    def hashes():
        return {p: sha256(p.read_bytes()).digest() for p in boardc_eprj3.parent.rglob("*") if p.is_file()}

    before = hashes()
    calls = {
        "inspect_board": {},
        "query_components": {"refs": ["U2", "U4"], "sections": ["pins", "schematic"]},
        "query_topology": {"mode": "net"},
        "analyze_space": {"mode": "edge_slots"},
        "evaluate_placement": {"mode": "congestion"},
        "validate_intent_draft": {"draft": {}},
        "inspect_diagnostics": {},
        "check_release_readiness": {},
    }
    requests = [
        _rpc(1, "initialize", protocolVersion="2024-11-05"),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        _rpc(2, "ping"), _rpc(3, "tools/list"),
        *[_rpc(i, "tools/call", name=name, arguments=args) for i, (name, args) in enumerate(calls.items(), 4)],
        _rpc(12, "unknown"), _rpc(13, "tools/call", name="unknown_p2_tool"),
        _rpc(14, "tools/call", name="inspect_board", arguments={"project_path": "ignored"}),
    ]
    stream = "\n{bad json\n" + "".join(json.dumps(req) + "\n" for req in requests)
    proc = subprocess.run(
        [sys.executable, "-m", "cpco.cli", "mcp-server", "--project", str(boardc_eprj3)],
        input=stream, encoding="utf-8", capture_output=True, check=True, timeout=90,
    )
    assert hashes() == before
    responses = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in responses] == [None, *range(1, 15)]
    assert all(r["jsonrpc"] == "2.0" for r in responses)
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["result"] == {
        "protocolVersion": "2024-11-05", "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": "cpco-mcp-server", "version": __version__},
    }
    assert responses[2]["result"] == {}
    tools = responses[3]["result"]["tools"]
    assert tools == mcp_tool_schemas()
    assert tuple(t["name"] for t in tools) == P1_TOOL_NAMES
    assert tuple(calls) == P0C_TOOL_NAMES
    assert "evaluate_placement" in calls
    assert {"analyze_domain", "plan_eco"}.issubset(P1_TOOL_NAMES)
    for reply in responses[4:12]:
        result = reply["result"]
        assert not result["isError"]
        assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
        assert QueryResult.model_validate(result["structuredContent"]).revision == 1
    rows = responses[5]["result"]["structuredContent"]["data"]["components"]
    assert {c["designator"]: c["schematic"]["nearest_text_notes"][0]["text"] for c in rows} == {
        "U2": "传感器电源", "U4": "MCU电源",
    }
    for row in rows:
        assert {p["pad_number"]: p["pin_name"] for p in row["pins"]} == {
            "1": "IN", "2": "GND", "3": "EN", "4": "NC", "5": "OUT",
        }
    assert responses[12]["error"]["code"] == -32601
    assert responses[13]["error"]["code"] == -32602
    assert responses[14]["result"]["isError"]
    assert responses[14]["result"]["structuredContent"]["status"] == "error"


def test_mcp_unpinned_reload(boardc_eprj3, tmp_path):
    server = MCPServer()
    send = server.handle_message
    assert send(_rpc(1, "initialize"))["result"]["protocolVersion"] == "2025-03-26"
    assert send(_rpc(2, "notifications/progress")) is None
    assert send({"jsonrpc": "2.0", "method": "ping"}) is None
    for tool in send(_rpc(3, "tools/list"))["result"]["tools"]:
        schema = tool["inputSchema"]
        assert "project_path" in schema["required"]
        assert {"project_path", "contract_path", "contract_overlay"} <= schema["properties"].keys()
    for params in ({}, {"name": "inspect_board"}, {"name": "inspect_board", "arguments": []}):
        assert send(_rpc(4, "tools/call", **params))["error"]["code"] == -32602
    project = shutil.copytree(boardc_eprj3.parent, tmp_path / "copy") / boardc_eprj3.name
    req = _rpc(5, "tools/call", name="inspect_board", arguments={"project_path": str(project)})
    assert send(req)["result"]["structuredContent"]["revision"] == 1
    stat = project.stat()
    project.write_bytes(project.read_bytes() + b" ")
    os.utime(project, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert send(req)["result"]["structuredContent"]["revision"] == 2
    assert send(req)["result"]["structuredContent"]["revision"] == 2


def test_query_cli(boardc_eprj3, capsys):
    command = ["query", str(boardc_eprj3), "inspect_board", "--json", "--args"]
    assert cli.main([*command, '{"sections":["overview","stackup"]}']) == 0
    result = QueryResult.model_validate_json(capsys.readouterr().out)
    assert result.status != "error" and set(result.data) == {"overview", "stackup"}
    assert cli.main([*command, '{"sections":["invalid"]}']) == 1
    assert QueryResult.model_validate_json(capsys.readouterr().out).status == "error"
    assert cli.main([*command, "[]"]) == 1
    assert "JSON object" in json.loads(capsys.readouterr().out)["error"]


def test_query_cli_cache(boardc_eprj3, tmp_path, capsys, monkeypatch):
    project = shutil.copytree(boardc_eprj3.parent, tmp_path / "copy") / boardc_eprj3.name
    params = tmp_path / "args.json"
    params.write_text('{"sections": ["overview"]}', encoding="utf-8")
    cache = tmp_path / "cache"
    command = ["query", str(project), "inspect_board", "--json", "--cache-dir", str(cache)]
    assert cli.main([*command, "--args-file", str(params)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert len(list(cache.glob("*.json"))) == 1
    stat = project.stat()
    os.utime(project, (stat.st_atime, stat.st_mtime + 20))
    with monkeypatch.context() as patch:
        patch.setattr(EngineeringSession, "from_path", lambda *a, **kw: pytest.fail("cache miss"))
        assert cli.main([*command, "--args", '{"sections":["overview"]}']) == 0
        assert json.loads(capsys.readouterr().out) == first
    project.write_bytes(project.read_bytes() + b" ")
    os.utime(project, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert cli.main([*command, "--args-file", str(params)]) == 0
    assert QueryResult.model_validate_json(capsys.readouterr().out).status != "error"
    assert len(list(cache.glob("*.json"))) == 2
    unsafe = project.parent / "cache"
    assert cli.main([*command[:-1], str(unsafe)]) == 1
    assert not unsafe.exists()


def test_digest_native_coverage(boardc_eprj3):
    from coopt_v2.adapters import load_board_v2
    from coopt_v2.protocol import Contractv2
    from cpco.llm.agent_loop import build_upstream_digest

    board = load_board_v2(boardc_eprj3)
    digest = build_upstream_digest(board, Contractv2())
    assert digest["sheet_titles"] == board.sheet_titles
    assert {"传感器电源", "MCU电源"} <= {n["text"] for n in digest["schematic_notes"]}
    assert digest["coverage"]["components"] == {"total": 61, "shown": len(digest["components"])}
    assert digest["truncated"] and any(u.startswith("trimmed_fields:") for u in digest["unknowns"])
    assert "layer:361:impedance_unverified" in digest["unknowns"]
    full = build_upstream_digest(board, Contractv2(), max_tokens=50000)
    parts = {row["ref"]: row for row in full["components"]}
    assert "传感器" in parts["U1"]["tags"] and parts["U1"]["lcsc"] == "C2655100"
    assert "5=OUT" in parts["U2"]["pin_names"]


def test_digest_budget_reports_omissions():
    from coopt_v2.protocol import BoardIRv2, ComponentV2, Contractv2
    from cpco.llm.agent_loop import build_upstream_digest

    board = BoardIRv2(components=[
        ComponentV2(id=str(i), designator=f"X{i}", x_mm=i) for i in range(40)
    ])
    digest = build_upstream_digest(board, Contractv2(), max_tokens=900)
    shown = len(digest["components"])
    assert digest["coverage"]["components"] == {"total": 40, "shown": shown}
    assert digest["truncated"] and shown < 40
    assert f"truncated:components({shown}/40)" in digest["unknowns"]
    assert any(u.startswith("trimmed_fields:") for u in digest["unknowns"])
    complete = build_upstream_digest(board, Contractv2(), max_tokens=10000)
    assert not complete["truncated"] and not complete["unknowns"]


def _assistant_call(name, args):
    return {"role": "assistant", "tool_calls": [
        {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": args}}
    ]}


def test_cloud_compile_with_tools():
    from coopt_v2.advisor.client import OpenAICompatibleClient
    from coopt_v2.advisor.models import AdvisorConfig
    from coopt_v2.protocol import BoardIRv2, ComponentV2, Contractv2
    from cpco.llm.agent_loop import compile_upstream_semantic_contract

    board = BoardIRv2(components=[
        ComponentV2(id=ref, designator=ref, x_mm=5 * i, pads=[
            dict(pad_number=str(j), pad_id=f"{ref}-{j}", net=net, width_mm=.3, height_mm=.3, rel_x_mm=j)
            for j, net in enumerate(nets, 1)])
        for i, (ref, nets) in enumerate([("C1", ["VDD", "GND"]), ("U1", ["VDD", "GND", "A"]),
                                         ("U2", ["VDD", "GND", "B"])])
    ])
    base = Contractv2(decoupling=[dict(cap_ref="C1", target_ic="U1", power_net="VDD")])
    patch = {"decoupling_targets": {"C1": {"target_ic": "U2", "target_pin": "1"}},
             "zone_hints": [{"hint_id": "core", "targets": ["U2"], "preferred_zone": "CENTER"}]}
    seen = []

    def respond(request):
        assert request["tool_choice"] == "auto"
        assert [t["function"]["name"] for t in request["tools"]] == list(P1_TOOL_NAMES)
        last = request["messages"][-1]
        if last["role"] == "user":
            message = _assistant_call("query_components", '{"refs":["U2"]}')
        else:
            assert last["role"] == "tool" and last["tool_call_id"] == "call_" + last["name"]
            seen.append(last["name"])
            payload = QueryResult.model_validate_json(last["content"])
            assert payload.status != "error"
            if last["name"] == "query_components":
                assert payload.data["components"][0]["designator"] == "U2"
                message = _assistant_call("validate_intent_draft", {"draft": patch})
            else:
                assert payload.data["preview_changes"]
                message = {"role": "assistant", "content": json.dumps(patch)}
        return {"choices": [{"message": message}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}}

    contract, record, changes, _ = compile_upstream_semantic_contract(
        board, base, mode="api", enable_tool_calling=True,
        client=OpenAICompatibleClient(AdvisorConfig(), responder=respond),
    )
    assert seen == ["query_components", "validate_intent_draft"]
    assert record.applied and changes and not record.estimated
    assert (record.calls, record.prompt_tokens, record.completion_tokens, record.total_tokens) == (3, 150, 30, 180)
    assert contract.decoupling[0].target_ic == "U2" and base.decoupling[0].target_ic == "U1"
    assert contract.zone_hints[0].hint_id == "core"


@pytest.mark.parametrize("budget, rounds, finish", [(32000, 2, True), (1, 1, True), (32000, 2, False)])
def test_cloud_circuit_breaker(budget, rounds, finish):
    from coopt_v2.advisor.client import OpenAICompatibleClient
    from coopt_v2.advisor.models import AdvisorConfig
    from coopt_v2.protocol import BoardIRv2
    from cpco.llm.agent_loop import run_tool_calling_stage

    choices = []

    def respond(request):
        choices.append(request["tool_choice"])
        if request["tool_choice"] == "none":
            assert request["tools"] == [] and request["messages"][-1]["role"] == "user"
            if finish:
                return {"rationale": "finished"}
        return _assistant_call("inspect_board", "{broken")

    data, record, trace = run_tool_calling_stage(
        stage_name="upstream_constraints", initial_payload={}, system_prompt="JSON only",
        session=EngineeringSession.from_board(BoardIRv2()), max_tool_rounds=2, max_total_tokens=budget,
        client=OpenAICompatibleClient(AdvisorConfig(), responder=respond),
    )
    assert choices == ["auto"] * rounds + ["none"]
    assert record.calls == rounds + 1 and record.estimated and record.total_tokens > 0
    assert [entry["status"] for entry in trace] == ["error"] * rounds
    if finish:
        assert data == {"rationale": "finished"}
    else:
        assert data is None and "circuit breaker" in record.rationale


def test_cloud_http_body(monkeypatch):
    from io import BytesIO
    from coopt_v2.advisor import client
    from coopt_v2.advisor.models import AdvisorConfig
    from coopt_v2.query import openai_tool_schemas

    bodies = []

    def post(req, timeout):
        assert req.full_url == "https://example.invalid/v1/chat/completions"
        assert req.get_header("Authorization") == "Bearer dummy"
        bodies.append(json.loads(req.data))
        return BytesIO(b'{"choices":[{"message":{"role":"assistant","content":"{}"}}]}')

    monkeypatch.setattr(client.request, "urlopen", post)
    api = client.OpenAICompatibleClient(AdvisorConfig(
        base_url="https://example.invalid/v1/", api_key="dummy", model="mock"))
    history = [{"role": "user", "content": "{}"}]
    tools = openai_tool_schemas()
    for schemas in (tools, None):
        message, usage = api.chat_with_tools("system", history, schemas)
        assert message["content"] == "{}" and usage.estimated
    assert bodies[0]["messages"] == [{"role": "system", "content": "system"}, *history]
    assert bodies[0]["tools"] == tools and bodies[0]["tool_choice"] == "auto"
    assert "response_format" not in bodies[0]
    assert bodies[1]["response_format"] == {"type": "json_object"}
    assert "tools" not in bodies[1] and "tool_choice" not in bodies[1]
