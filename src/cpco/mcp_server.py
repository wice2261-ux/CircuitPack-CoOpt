"""Read-only MCP over newline-delimited JSON-RPC. Unknown tools are invalid params."""
import json
from pathlib import Path
import sys
from typing import Any

from coopt_v2.query import EngineeringSession, P0B_TOOL_NAMES, dispatch_tool, mcp_tool_schemas

from . import __version__


def _error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


class MCPServer:
    def __init__(self, *, default_project: Path | str | None = None,
                 default_contract: Path | str | None = None, contract_overlay: bool = False):
        self.default_project = Path(default_project).resolve() if default_project is not None else None
        self.default_contract = Path(default_contract).resolve() if default_contract is not None else None
        self.contract_overlay = contract_overlay
        self._sessions: dict[tuple[Path, Path | None, bool], EngineeringSession] = {}

    def _tools(self):
        tools = mcp_tool_schemas()
        if self.default_project is None:
            for tool in tools:
                schema = tool["inputSchema"]
                schema["properties"].update({
                    "project_path": {"type": "string"},
                    "contract_path": {"type": "string"},
                    "contract_overlay": {"type": "boolean"},
                })
                schema.setdefault("required", []).append("project_path")
        return tools

    def _session(self, args):
        project, contract, overlay = self.default_project, self.default_contract, self.contract_overlay
        if project is None:
            path = args.pop("project_path", None)
            if not isinstance(path, str) or not path.strip():
                raise ValueError("project_path must be a nonempty string")
            project = Path(path).resolve()
            if "contract_path" in args:
                path = args.pop("contract_path")
                if not isinstance(path, str) or not path.strip():
                    raise ValueError("contract_path must be a nonempty string")
                contract = Path(path).resolve()
            overlay = args.pop("contract_overlay", overlay)
            if not isinstance(overlay, bool):
                raise ValueError("contract_overlay must be a boolean")
        key = project, contract, overlay
        if key not in self._sessions:
            self._sessions[key] = EngineeringSession.from_path(
                project, contract_path=contract, contract_overlay=overlay)
        session = self._sessions[key]
        session.reload_if_changed()
        return session

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(msg, dict):
            return _error(None, -32600, "Invalid Request")
        method = msg.get("method")
        if "id" not in msg or (isinstance(method, str) and method.startswith("notifications/")):
            return None
        request_id = msg["id"]
        if not isinstance(method, str) or msg.get("jsonrpc", "2.0") != "2.0":
            return _error(request_id, -32600, "Invalid Request")
        params = msg.get("params", {})
        if not isinstance(params, dict):
            return _error(request_id, -32602, "Expected a params object")
        if method == "initialize":
            protocol = params.get("protocolVersion")
            result = {
                "protocolVersion": protocol if isinstance(protocol, str) else "2025-03-26",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "cpco-mcp-server", "version": __version__},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": self._tools()}
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments", {})
            if not isinstance(name, str) or not isinstance(args, dict):
                return _error(request_id, -32602, "Expected a tool name and arguments object")
            if name not in P0B_TOOL_NAMES:
                return _error(request_id, -32602, f"Unknown tool: {name}")
            args = args.copy()
            try:
                session = self._session(args)
            except (OSError, ValueError) as exc:
                return _error(request_id, -32602, str(exc))
            query = dispatch_tool(session, name, args)
            payload = query.model_dump(mode="json")
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                "structuredContent": payload,
                "isError": query.status == "error",
            }
        else:
            return _error(request_id, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def serve_stdio(self, stdin=None, stdout=None) -> int:
        if stdin is None:
            stdin = getattr(sys.stdin, "buffer", sys.stdin)
        if stdout is None:
            stdout = sys.stdout
            if hasattr(stdout, "reconfigure"):
                stdout.reconfigure(encoding="utf-8", newline="\n", errors="backslashreplace")
        for line in stdin:
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except (ValueError, RecursionError):
                response = _error(None, -32700, "Parse error")
            else:
                try:
                    response = self.handle_message(msg)
                except Exception:
                    # A single failed project or tool must not take down the transport.
                    response = _error(msg.get("id"), -32603, "Internal error")
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()
        return 0
