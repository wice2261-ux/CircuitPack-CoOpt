"""Engine interfaces and stateless UTF-8 JSON transport.

P2 B-class extensions keep policy and optimization separate. The benchmark
consumes contract_mode before dispatch. Engines receive a resolved Contractv2
including any explicit MobilityPolicy entries. The scoped_master_slave loop
uses existing local_window and target_nets requests. It requires no new
semantic capability and exposes no temporary exclusions to the router.

Reserved session envelope fields are session_id, base_digest, world_revision
and rule_digest, with expected_revision on future revision-bound requests.
These fields remain outside v2.0 messages until a session protocol is enabled.
"""

import os
import subprocess
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from time import monotonic, perf_counter

from .rules import MECHANICAL_GAP_MM, ResolvedRuleSet, dedicated_plane_layers, resolve_effective_rules

from pydantic import Field, ValidationError, field_validator, model_validator

from .board import BBox2D, BoardIRv2, ComponentV2, ProtocolModel, Side
from .constraints import Contractv2, TypedEndpointRef
from .feedback import BendersCut, ChannelEdgeLoad, EvidenceLevel, Feedbackv2, RoutingOutputV2, RoutingResultV2


ContractMode = Literal["fixture_assisted", "generic"]
PourRealizationMode = Literal["disabled", "conservative_preview", "native_verified"]


_dispatch_stop = ContextVar("coopt_dispatch_stop", default=None)


@contextmanager
def dispatch_deadline(stop):
    """Cap local subprocess waits without changing a shared engine's timeout."""
    parent = _dispatch_stop.get()
    token = _dispatch_stop.set(stop if parent is None else min(stop, parent))
    try:
        yield
    finally:
        _dispatch_stop.reset(token)


class EngineCapabilities(ProtocolModel):
    semantic_capabilities: list[str] = Field(default_factory=list)
    optimization_capabilities: list[str] = Field(default_factory=list)
    engine_name: str = Field(min_length=1)
    engine_version: str = Field(min_length=1)
    protocol_version: str = "2.0"
    role: Literal["placement", "routing", "both"]
    supports_polygon_regions: bool = False
    supports_typed_endpoints: bool = False
    supports_rigid_rotation: bool = False
    supports_benders_cuts: bool = False
    supports_coupled_diff_pair: bool = False
    supports_4layer_plane_fanout: bool = False
    supports_local_window: bool = False
    supports_witness_levels: list[EvidenceLevel] = Field(default_factory=list)


class ComponentPoseV2(ProtocolModel):
    comp_id: str
    designator: str = ""
    x_mm: float
    y_mm: float
    angle_deg: float = 0
    layer: Side = "TOP"

    @classmethod
    def from_component(cls, comp: ComponentV2) -> "ComponentPoseV2":
        return cls(comp_id=comp.id, designator=comp.designator, x_mm=comp.x_mm, y_mm=comp.y_mm,
                   angle_deg=comp.angle_deg, layer=comp.layer)


class PlacementPlanV2(ProtocolModel):
    metrics: dict[str, float | int | bool | list[str]] = Field(default_factory=dict)
    engine_name: str = ""
    iteration: int = 0
    poses: list[ComponentPoseV2] = Field(default_factory=list)
    score: float = 0
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("poses")
    @classmethod
    def unique_components(cls, poses):
        if len({pose.comp_id for pose in poses}) != len(poses):
            raise ValueError("Placement contains duplicate component IDs")
        return poses

    @classmethod
    def from_board(cls, board: BoardIRv2) -> "PlacementPlanV2":
        return cls(engine_name="existing", poses=[ComponentPoseV2.from_component(c) for c in board.components])


class PlacementRequestV2(ProtocolModel):
    ablation: dict[str, bool] = Field(default_factory=dict)
    board: BoardIRv2
    contract: Contractv2
    mode: Literal["optimize", "fresh"] = "optimize"
    rigid_edge_unlocks: list[str] = Field(default_factory=list)
    time_budget_s: float | None = Field(default=None, gt=0)
    seed: int = 42
    iteration: int = 0
    previous_placement: PlacementPlanV2 | None = None
    feedback: Feedbackv2 | None = None
    benders_cuts: list[BendersCut] = Field(default_factory=list)
    local_window: BBox2D | None = None
    target_nets: list[str] | None = None
    target_endpoints: list[TypedEndpointRef] = Field(default_factory=list)


class RoutingRequestV2(ProtocolModel):
    cleanup_only: bool = False
    ablation: dict[str, bool] = Field(default_factory=dict)
    pour_realization_mode: PourRealizationMode = "disabled"
    board: BoardIRv2
    placement: PlacementPlanV2
    contract: Contractv2
    iteration: int = 0
    previous_routing: RoutingResultV2 | None = None
    local_window: BBox2D | None = None
    target_nets: list[str] | None = None
    target_endpoints: list[TypedEndpointRef] = Field(default_factory=list)
    layer_hints: dict[str, int] = Field(default_factory=dict)
    negotiation_mode: Literal["full", "present_only", "off"] = "full"
    channel_loads: list[ChannelEdgeLoad] = Field(default_factory=list)
    channel_prices: dict[str, float] = Field(default_factory=dict)
    channel_regions: dict[str, BBox2D] = Field(default_factory=dict)
    channel_region_layers: dict[str, int] = Field(default_factory=dict)
    time_budget_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def project_footprint_regions(self):
        self.board = self.board.with_placed_regions(self.placement, self.contract)
        return self

    def routing_geometry(self):
        """Apply a conservative SAFE bound only to new routing, without altering source evidence."""
        from cpco.ir import mil_to_mm

        board = self.board
        if not any(r.feature_role == "mechanical_obstacle" for r in board.geometry_regions):
            return board
        safe = board.native_rules.safe_matrix_raw if board.native_rules else {}
        # SAFE cells have no reliable primitive labels on some editor versions.
        gaps = [board.default_clearance_mm, *(c.clearance_mm for c in self.contract.net_classes)]
        gaps.extend(mil_to_mm(v) for scope in safe.get("safeSpacing") or [] if scope.get("isOpen", True)
                    for row in scope.get("content") or [] if isinstance(row, list)
                    for v in row if type(v) in (float, int) and v > 0)
        extra = max(gaps) - MECHANICAL_GAP_MM
        if extra <= 0:
            return board
        regions = []
        for r in board.geometry_regions:
            if r.feature_role == "mechanical_obstacle":
                shape = r.polygon.buffer(extra, quad_segs=16)
                r = r.model_copy(update={"outer_ring_mm": list(shape.exterior.coords),
                                         "holes_mm": [list(h.coords) for h in shape.interiors]}).normalize_polygon()
            regions.append(r)
        return board.model_copy(update={"geometry_regions": regions})


class _ResolvedRequest(RoutingRequestV2):
    resolved_rules: ResolvedRuleSet


class PlacementEngineV2(ABC):
    @abstractmethod
    def describe(self) -> EngineCapabilities:
        """Declare the placement capabilities consumed by the caller."""

    @abstractmethod
    def place(self, request: PlacementRequestV2) -> PlacementPlanV2:
        """Return a placement plan for the request."""


class RoutingEngineV2(ABC):
    @abstractmethod
    def describe(self) -> EngineCapabilities:
        """Declare the routing capabilities consumed by the caller."""

    @abstractmethod
    def route(self, request: RoutingRequestV2) -> RoutingOutputV2:
        """Return routed copper and feedback for the request."""


def assert_capabilities_compatible(capabilities: EngineCapabilities, board: BoardIRv2, contract: Contractv2) -> None:
    if capabilities.protocol_version != "2.0":
        raise ValueError(f"{capabilities.engine_name} uses protocol {capabilities.protocol_version!r}. Expected '2.0'.")
    routing = capabilities.role in {"routing", "both"}
    placement = capabilities.role in {"placement", "both"}
    required = {
        "supports_polygon_regions": bool(board.geometry_regions) or any(
            c.courtyard_source == "footprint" for c in board.components
        ),
        "supports_typed_endpoints": bool(contract.endpoint_refs) or any(
            pair.endpoint_refs or any(stage.endpoint_refs for stage in pair.stages) for pair in contract.diff_pairs
        ) or any(pair.cap_endpoint or pair.target_endpoint for pair in contract.decoupling),
        "supports_rigid_rotation": placement and any(
            group.mode == "rigid" and group.allow_rotation for group in contract.module_groups
        ),
        "supports_coupled_diff_pair": routing and bool(contract.diff_pairs),
        "supports_4layer_plane_fanout": routing and board.copper_layer_count >= 4 and bool(dedicated_plane_layers(board, contract)),
    }
    missing = [flag for flag, needed in required.items() if needed and not getattr(capabilities, flag)]
    if routing:
        tokens = set()
        if board.native_rules or contract.manufacturing or contract.named_fab_preset:
            tokens.add("manufacturing_rules.v1")
        if any(p.hole_shape in ("SLOT", "POLY") for c in board.components for p in c.pads):
            tokens.add("drill_geometry.slot.v1")
        if any(item.mutation_policy == "preserve" or item.locked
               for group in (board.tracks, board.vias, board.geometry_regions) for item in group) or (
            board.source_snapshot and board.source_snapshot.preserved_feature_ids
        ):
            tokens.add("preserved_features.v1")
        if board.layer_operation_policies or contract.layer_policies:
            tokens.add("layer_operation_policy.v1")
        if tokens or board.authorized_via_spans is not None or any(v.span_kind != "known_through" for v in board.vias):
            tokens.add("writeback_expressibility.v1")
        # Optimization capabilities are informational and never gate interoperability.
        tokens.add("certain_connectivity.v1")
        metric = "trace_2d" if contract.length_metric == "trace_centerline_2d" else contract.length_metric
        tokens.add(f"length_metric.{metric}.v1")
        missing.extend(sorted(tokens.difference(capabilities.semantic_capabilities)))
    if missing:
        raise ValueError(f"{capabilities.engine_name} lacks required capabilities: {', '.join(missing)}")


class SubprocessEngineError(RuntimeError):
    """A subprocess engine failed or returned an invalid message."""


class SubprocessEngineV2(PlacementEngineV2, RoutingEngineV2):
    def __init__(self, cmd: list[str | os.PathLike], timeout: float = 60.0):
        if not cmd or not cmd[0] or timeout <= 0:
            raise ValueError("An engine command and positive timeout are required")
        self.last_metrics = {}
        self.cmd = [os.fspath(arg) for arg in cmd]
        self.timeout = timeout
        self._capabilities: EngineCapabilities | None = None

    def describe(self) -> EngineCapabilities:
        if self._capabilities is None:
            args = []
            for arg in self.cmd:
                if arg in {"{input}", "{output}"} and len(args) > 1 and args[-1].startswith("-") and args[-1] != "--":
                    args.pop()
                if "{input}" not in arg and "{output}" not in arg:
                    args.append(arg)
            self._capabilities = self._exchange([*args, "--describe"], EngineCapabilities)
        return self._capabilities.model_copy(deep=True)

    def place(self, request: PlacementRequestV2) -> PlacementPlanV2:
        self._check_request(request, "placement")
        return self._run(request, PlacementPlanV2)

    def route(self, request: RoutingRequestV2, *, timeout: float | None = None) -> RoutingOutputV2:
        self._check_request(request, "routing")
        return self._run(request, RoutingOutputV2, timeout=timeout)

    def _check_request(self, request, role):
        capabilities = self.describe()
        if capabilities.role not in (role, "both"):
            raise ValueError(f"{capabilities.engine_name} does not implement {role}")
        assert_capabilities_compatible(capabilities, request.board, request.contract)
        if request.local_window is not None and not capabilities.supports_local_window:
            raise ValueError(f"{capabilities.engine_name} lacks supports_local_window")
        if isinstance(request, PlacementRequestV2) and request.benders_cuts and not capabilities.supports_benders_cuts:
            raise ValueError(f"{capabilities.engine_name} lacks supports_benders_cuts")

    def _run(self, request: ProtocolModel, response_type, *, timeout=None):
        file_input = any("{input}" in arg for arg in self.cmd)
        file_output = any("{output}" in arg for arg in self.cmd)
        self.last_metrics = {}
        if isinstance(request, RoutingRequestV2):
            start = perf_counter()
            rules = resolve_effective_rules(request.board, request.contract)
            self.last_metrics["rule_resolve_ms"] = (perf_counter() - start) * 1000
            if rules.rule_conflicts:
                raise ValueError(", ".join(rules.rule_conflicts))
            request = _ResolvedRequest(**dict(request), resolved_rules=rules)
            request.board = request.routing_geometry()
        start = perf_counter()
        data = request.model_dump_json().encode("utf-8")
        self.last_metrics.update(request_bytes=len(data), python_encode_ms=(perf_counter() - start) * 1000)
        directory = TemporaryDirectory(prefix="coopt-v2-engine-") if file_input or file_output else nullcontext()
        with directory as folder:
            if folder is None:
                return self._exchange(self.cmd, response_type, data, timeout=timeout)
            source, dest = Path(folder) / "input.json", Path(folder) / "output.json"
            cmd = [arg.replace("{input}", str(source)).replace("{output}", str(dest)) for arg in self.cmd]
            if file_input:
                source.write_bytes(data)
            return self._exchange(cmd, response_type, b"" if file_input else data, dest if file_output else None,
                                  timeout=timeout)

    def _exchange(self, cmd, response_type, data=b"", output_path=None, *, timeout=None):
        try:
            start = perf_counter()
            stop = _dispatch_stop.get()
            if timeout is None:
                timeout = self.timeout
            if stop is not None:
                remaining = stop - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Local engine dispatch deadline")
                timeout = min(timeout, remaining) if timeout is not None else remaining
            result = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout,
                                    env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
            if result.returncode:
                detail = (result.stderr or result.stdout).decode("utf-8", errors="replace").strip()[:1000]
                raise SubprocessEngineError(f"{cmd[0]} exited with status {result.returncode}: {detail}")
            output = output_path.read_bytes() if output_path else result.stdout
            received = perf_counter()
            response = response_type.model_validate_json(output.decode("utf-8-sig"))
            if response_type is not EngineCapabilities:
                self.last_metrics.update(response_bytes=len(output), spawn_transport_ms=(received - start) * 1000,
                                         python_decode_ms=(perf_counter() - received) * 1000)
                if isinstance(response, RoutingOutputV2):
                    response.result.metrics.update(self.last_metrics)
            return response
        except (OSError, UnicodeError, ValidationError, subprocess.TimeoutExpired) as exc:
            if _dispatch_stop.get() is not None and isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
                raise TimeoutError("Local engine dispatch deadline") from exc
            raise SubprocessEngineError(f"Could not read {response_type.__name__} from {cmd[0]}: {exc}") from exc
