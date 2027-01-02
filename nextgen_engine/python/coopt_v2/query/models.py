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
    """Inspect occupancy, free rectangles, pad escape, edge slots and group or array fit."""
    mode: Literal["region", "free_space", "area_escape", "edge_slots", "fit_group", "fit_array"]
    bbox: list[float] | dict[str, float] | None = None
    comp_refs: list[str] | None = None
    grid_step_mm: float = Field(1.0, gt=0)
    module_id: str | None = None
    clearance_mm: float = Field(0.0, ge=0, allow_inf_nan=False)
    rows: int | None = Field(default=None, ge=1)
    cols: int | None = Field(default=None, ge=1)
    pitch_x_mm: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    pitch_y_mm: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    pattern: Literal["linear", "grid", "mirror", "common_centroid"] | None = None


class _PlacementEval(_Page):
    """Rank orientations, preview poses or sketches, estimate congestion or compare placements."""
    mode: Literal["rank_orientations", "preview_pose", "preview_sketch", "congestion", "compare"]
    comp_refs: list[str] | None = None
    poses: list[dict[str, Any]] | None = None
    candidate_a: list[dict[str, Any]] | None = None
    candidate_b: list[dict[str, Any]] | None = None
    draft: dict[str, Any] | None = None
    bbox: list[float] | dict[str, float] | None = None
    time_budget_s: float = Field(0.8, gt=0, le=5.0)
    grid_step_mm: float = Field(2.0, gt=0, allow_inf_nan=False)


class _Draft(_Input):
    """Validate a semantic patch and preview changes without applying it."""
    draft: dict[str, Any]


class _Diagnostics(_Page):
    """Inspect audit results, intent residuals, routing feedback or native object IDs."""
    mode: Literal["violations", "hotspot", "residuals", "explain_intent", "infeasible", "native_drc"] = "violations"
    intent_id: str | None = None
    constraint_id: str | None = None
    comp_ref: str | None = None
    native_drc_items: list[dict[str, Any] | str] | None = None


class _Release(_Input):
    """Evaluate release readiness using attached validation evidence."""
    run_validate: bool | None = None
    run_native_drc: bool | None = None


class _DomainAnalysis(_Page):
    """Analyze decoupling, loops, diff pairs, return paths, thermal, arrays, RF, impedance, PDN, 3D assembly or DFT."""
    mode: Literal[
        "decoupling", "loop", "diff_pair", "return_path", "thermal", "array", "rf",
        "impedance", "pdn", "assembly_3d", "dft",
    ]
    comp_refs: list[str] | None = None
    nets: list[str] | None = None
    intent_id: str | None = None
    reference_net: str | None = None
    endpoints: list[dict[str, Any] | str] | None = None
    rows: int | None = Field(default=None, ge=1)
    cols: int | None = Field(default=None, ge=1)
    confirmed_stackup: dict[str, Any] | None = None
    freq_ghz: float | None = Field(default=None, gt=0)
    target_z0_ohm: float | None = Field(default=None, gt=0)
    power_w_by_ref: dict[str, float] | None = None
    theta_ja_by_ref: dict[str, float] | None = None
    max_temp_c_by_ref: dict[str, float] | None = None
    sink_currents_a: dict[str, float] | None = None
    source_ref: str | None = None
    ambient_temp_c: float | None = None
    max_ir_drop_mv: float | None = Field(default=None, gt=0)
    obstacles: list[dict[str, Any]] | None = None
    component_models: list[dict[str, Any]] | None = None
    board_thickness_mm: float | None = Field(default=None, gt=0)
    min_clearance_mm: float | None = Field(default=None, ge=0)
    probe_side: Literal["TOP", "BOTTOM", "ANY"] | None = None
    min_probe_pitch_mm: float | None = Field(default=None, gt=0)
    min_pad_diameter_mm: float | None = Field(default=None, gt=0)
    plugin_name: str | None = None


class _EcoPlan(_Page):
    """Compute affected nets, removal impact, bounded ECO scope or dry-run ECO preview."""
    mode: Literal["affected_nets", "removal_impact", "derive_scope", "preview_eco"]
    comp_refs: list[str] | None = None
    nets: list[str] | None = None
    object_refs: list[str] | None = None
    bbox: list[float] | dict[str, float] | None = None
    intent_ids: list[str] | None = None
    protected_comp_refs: list[str] | None = None
    protected_nets: list[str] | None = None
    eco_request: dict[str, Any] | None = None
    max_unfreeze_hops: int = Field(1, ge=0, le=5)
    max_unfreeze_comps: int = Field(12, ge=1, le=64)
    time_budget_s: float = Field(1.5, gt=0, le=5.0)


INPUTS = {
    "inspect_board": _Board, "query_components": _Components, "query_topology": _Topology,
    "analyze_space": _Space, "evaluate_placement": _PlacementEval,
    "validate_intent_draft": _Draft, "inspect_diagnostics": _Diagnostics,
    "check_release_readiness": _Release,
    "analyze_domain": _DomainAnalysis, "plan_eco": _EcoPlan,
}
P2_TOOL_NAMES = tuple(INPUTS)
P1_TOOL_NAMES = P2_TOOL_NAMES
ALL_TOOL_NAMES = P2_TOOL_NAMES
P0C_TOOL_NAMES = tuple(name for name in INPUTS if name not in ("analyze_domain", "plan_eco"))
P0_TOOL_NAMES = P0C_TOOL_NAMES
P0B_TOOL_NAMES = tuple(name for name in P0C_TOOL_NAMES if name != "evaluate_placement")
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
