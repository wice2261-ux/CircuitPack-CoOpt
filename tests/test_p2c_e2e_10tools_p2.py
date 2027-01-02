"""P2-C E2E tests: MCP 10-tool freeze with P2 domain modes, CLI query, and OpenAI schemas."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from coopt_v2.query import ALL_TOOL_NAMES, P1_TOOL_NAMES, P2_TOOL_NAMES, QueryResult, openai_tool_schemas
from cpco import cli
from cpco.mcp_server import MCPServer

ROOT = Path(__file__).resolve().parents[1]
BOARDC_DIR = ROOT / "benchmarks" / "boards" / "BoardC_IMU_4L" / "BoardC_IMU_4L.eprj3"


@pytest.fixture
def project_copy(tmp_path):
    dst_dir = tmp_path / "BoardC_IMU_4L"
    shutil.copytree(BOARDC_DIR.parent, dst_dir)
    return dst_dir / "BoardC_IMU_4L.eprj3"


def test_mcp_server_10_tools_and_p2_domain_modes(project_copy):
    server = MCPServer(default_project=project_copy)

    listed = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tools = listed["result"]["tools"]
    assert len(tools) == 10
    assert tuple(t["name"] for t in tools) == P2_TOOL_NAMES == P1_TOOL_NAMES == ALL_TOOL_NAMES

    oai = openai_tool_schemas()
    assert len(oai) == 10
    assert tuple(t["function"]["name"] for t in oai) == P2_TOOL_NAMES

    # impedance (unconfirmed stackup -> UNVERIFIED)
    r_imp = server.handle_message({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "analyze_domain", "arguments": {"mode": "impedance"}},
    })
    assert not r_imp["result"]["isError"]
    qr_imp = QueryResult.model_validate(r_imp["result"]["structuredContent"])
    assert qr_imp.evidence_level == "UNVERIFIED"

    # pdn
    r_pdn = server.handle_message({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "analyze_domain", "arguments": {"mode": "pdn"}},
    })
    assert not r_pdn["result"]["isError"]
    qr_pdn = QueryResult.model_validate(r_pdn["result"]["structuredContent"])
    assert qr_pdn.status != "error"

    # assembly_3d
    r_3d = server.handle_message({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "analyze_domain", "arguments": {"mode": "assembly_3d"}},
    })
    assert not r_3d["result"]["isError"]
    qr_3d = QueryResult.model_validate(r_3d["result"]["structuredContent"])
    assert qr_3d.evidence_level in ("EXACT_GEOMETRY", "UNVERIFIED")

    # dft
    r_dft = server.handle_message({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "analyze_domain", "arguments": {"mode": "dft"}},
    })
    assert not r_dft["result"]["isError"]
    qr_dft = QueryResult.model_validate(r_dft["result"]["structuredContent"])
    assert qr_dft.evidence_level == "EXACT_GEOMETRY"

    # Unknown 11th tool must return JSON-RPC -32602
    r_unk = server.handle_message({
        "jsonrpc": "2.0", "id": 6, "method": "tools/call",
        "params": {"name": "simulate_3d_em_11th_tool", "arguments": {}},
    })
    assert r_unk["error"]["code"] == -32602


def test_cli_query_p2_domain_modes(project_copy, capsys):
    rc1 = cli.main(["query", str(project_copy), "analyze_domain", "--mode", "dft", "--json"])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["status"] != "error"
    assert out1["evidence_level"] == "EXACT_GEOMETRY"

    rc2 = cli.main(["query", str(project_copy), "analyze_domain", "--mode", "impedance", "--json"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["status"] != "error"
    assert out2["evidence_level"] == "UNVERIFIED"
