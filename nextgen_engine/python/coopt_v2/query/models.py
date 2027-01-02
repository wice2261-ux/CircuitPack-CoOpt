"""Public query envelopes and the shared MCP / function calling contract."""
from copy import deepcopy
from typing import Any, Literal, get_args

from pydantic import ConfigDict, Field

from ..protocol.base import ProtocolModel

EvidenceLevel = Literal["EXACT_GEOMETRY", "ELECTRICAL_CONNECTIVITY", "HEURISTIC_ESTIMATE",
                        "MODEL_BASED_ESTIMATE", "EXTERNAL_SIMULATION", "UNVERIFIED"]
QueryStatus = Literal["ok", "partial", "error"]


class QueryCoverage(ProtocolModel):
    total: int = 0
    shown: int = 0


class QueryResult(ProtocolModel):
    revision: int
    board_digest: str
    contract_digest: str
    rule_digest: str
    status: QueryStatus = "ok"
    coverage: QueryCoverage = Field(default_factory=QueryCoverage)
    truncated: bool = False
    next_cursor: str | None = None
    evidence_level: EvidenceLevel = "EXACT_GEOMETRY"
    assumptions: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)


BoardSection = Literal["overview", "stackup", "rules", "mechanical", "pours", "capabilities"]
ComponentSection = Literal["bom", "pins", "schematic", "ownership", "mobility"]
BOARD_SECTIONS = get_args(BoardSection)
COMPONENT_SECTIONS = get_args(ComponentSection)


class _Input(ProtocolModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Page(_Input):
    cursor: str | None = Field(None, pattern=r"^c?[0-9]+$")
    limit: int = 20


class _Board(_Input):
    """Inspect board facts, physical stack, manufacturing rules and query capabilities."""
    sections: list[BoardSection] | None = None


class _Filter(_Input):
    role: str | None = None
    net: str | None = None
    layer: str | None = None
    package: str | None = None
    tag: str | None = None
    search: str | None = None
    locked: bool | None = None


class _Components(_Page):
    """Find components, pins, nearby schematic labels, ownership and mobility."""
    refs: list[str] | None = None
    filter: _Filter | None = None
    sections: list[ComponentSection] | None = None


class _Topology(_Page):
    """Trace nets, module boundaries, signal neighborhoods or a specific pin."""
    mode: Literal["net", "module", "subcircuit", "resolve_endpoint"]
    net: str | None = None
    module_id: str | None = None
    seed_refs: list[str] | None = None
    hops: int = 1
    include_rails: bool = False
    comp_ref: str | None = None
    pin_or_net: str | None = None


class _Space(_Page):
    """Inspect board occupancy, open rectangles, pad escape and edge slots."""
    mode: Literal["region", "free_space", "area_escape", "edge_slots"]
    bbox: list[float] | dict[str, float] | None = None
    comp_refs: list[str] | None = None
    grid_step_mm: float = Field(1.0, gt=0)


class _Draft(_Input):
    """Validate a semantic patch and preview changes without applying it."""
    draft: dict[str, Any]


class _Diagnostics(_Page):
    """Inspect audit results, intent residuals, routing feedback or native object IDs."""
    mode: Literal["violations", "hotspot", "residuals", "explain_intent", "native_drc"] = "violations"
    intent_id: str | None = None
    constraint_id: str | None = None
    comp_ref: str | None = None
    native_drc_items: list[dict[str, Any] | str] | None = None


class _Release(_Input):
    """Evaluate release readiness using attached validation evidence."""
    run_validate: bool | None = None
    run_native_drc: bool | None = None


INPUTS = {
    "inspect_board": _Board, "query_components": _Components, "query_topology": _Topology,
    "analyze_space": _Space, "validate_intent_draft": _Draft, "inspect_diagnostics": _Diagnostics,
    "check_release_readiness": _Release,
}
P0B_TOOL_NAMES = tuple(INPUTS)
TOOL_SCHEMAS = [
    {"name": name, "description": model.__doc__, "inputSchema": model.model_json_schema()}
    for name, model in INPUTS.items()
]


def mcp_tool_schemas():
    return deepcopy(TOOL_SCHEMAS)


def openai_tool_schemas():
    return [{"type": "function", "function": {
        "name": tool["name"], "description": tool["description"], "parameters": tool["inputSchema"],
    }} for tool in mcp_tool_schemas()]
