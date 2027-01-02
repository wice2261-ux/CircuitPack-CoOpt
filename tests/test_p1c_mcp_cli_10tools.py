"""P1-C integration tests: MCP 10-tool freeze, CLI query for analyze_domain & plan_eco, OpenAI schemas."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from coopt_v2.query import ALL_TOOL_NAMES, P1_TOOL_NAMES, QueryResult, openai_tool_schemas
from cpco import cli
from cpco.mcp_server import MCPServer

ROOT = Path(__file__).resolve().parents[1]
BOARDC_DIR = ROOT / "benchmarks" / "boards" / "BoardC_IMU_4L" / "BoardC_IMU_4L.eprj3"


@pytest.fixture
def project_copy(tmp_path):
    dst_dir = tmp_path / "BoardC_IMU_4L"
    shutil.copytree(BOARDC_DIR.parent, dst_dir)
    return dst_dir / "BoardC_IMU_4L.eprj3"


def test_mcp_server_10_tools_and_dispatch(project_copy):
    server = MCPServer(default_project=project_copy)

    listed = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tools = listed["result"]["tools"]
    assert len(tools) == 10
    assert tuple(t["name"] for t in tools) == P1_TOOL_NAMES == ALL_TOOL_NAMES

    # OpenAI tool schemas match exactly 10 tools
    oai = openai_tool_schemas()
    assert len(oai) == 10
    assert tuple(t["function"]["name"] for t in oai) == P1_TOOL_NAMES

    # Call analyze_domain(decoupling)
    r_dom = server.handle_message({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "analyze_domain", "arguments": {"mode": "decoupling", "limit": 5}},
    })
    assert not r_dom["result"]["isError"]
    qr_dom = QueryResult.model_validate(r_dom["result"]["structuredContent"])
    assert qr_dom.status != "error"
    assert qr_dom.evidence_level == "EXACT_GEOMETRY"

    # Call plan_eco(derive_scope)
    r_eco = server.handle_message({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "plan_eco", "arguments": {"mode": "derive_scope", "comp_refs": ["U2"]}},
    })
    assert not r_eco["result"]["isError"]
    qr_eco = QueryResult.model_validate(r_eco["result"]["structuredContent"])
    assert qr_eco.status == "ok"
    assert qr_eco.data["base_board_digest"].startswith("sha256:")

    # Unknown 11th tool must return JSON-RPC -32602
    r_unk = server.handle_message({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "unknown_11th_tool", "arguments": {}},
    })
    assert r_unk["error"]["code"] == -32602


def test_cli_query_analyze_domain_and_plan_eco(project_copy, capsys):
    # cpco query <project> analyze_domain --mode decoupling --json
    rc1 = cli.main(["query", str(project_copy), "analyze_domain", "--mode", "decoupling", "--json"])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["status"] != "error"
    assert "decoupling" in out1["data"]

    # cpco query <project> plan_eco --mode derive_scope --args '{"comp_refs":["U2"]}' --json
    rc2 = cli.main([
        "query", str(project_copy), "plan_eco", "--mode", "derive_scope",
        "--args", json.dumps({"comp_refs": ["U2"]}), "--json",
    ])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["status"] == "ok"
    assert out2["data"]["base_board_digest"].startswith("sha256:")
