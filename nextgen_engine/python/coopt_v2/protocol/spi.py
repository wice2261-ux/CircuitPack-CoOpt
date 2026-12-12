"""Phase 1 engine interfaces and UTF-8 JSON subprocess transport."""

import os
import subprocess
from abc import ABC, abstractmethod
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field, ValidationError, field_validator

from .board import BBox2D, BoardIRv2, ComponentV2, ProtocolModel, Side
from .constraints import Contractv2, TypedEndpointRef
from .feedback import BendersCut, ChannelEdgeLoad, EvidenceLevel, Feedbackv2, RoutingOutputV2, RoutingResultV2


class EngineCapabilities(ProtocolModel):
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
    board: BoardIRv2
    placement: PlacementPlanV2
    contract: Contractv2
    iteration: int = 0
    previous_routing: RoutingResultV2 | None = None
    local_window: BBox2D | None = None
    target_nets: list[str] | None = None
    target_endpoints: list[TypedEndpointRef] = Field(default_factory=list)
    layer_hints: dict[str, int] = Field(default_factory=dict)
    channel_loads: list[ChannelEdgeLoad] = Field(default_factory=list)
    channel_prices: dict[str, float] = Field(default_factory=dict)
    channel_regions: dict[str, BBox2D] = Field(default_factory=dict)
    time_budget_s: float | None = Field(default=None, gt=0)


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
        "supports_4layer_plane_fanout": routing and board.copper_layer_count >= 4 and bool(board.plane_layer_nets),
    }
    missing = [flag for flag, needed in required.items() if needed and not getattr(capabilities, flag)]
    if missing:
        raise ValueError(f"{capabilities.engine_name} lacks required capabilities: {', '.join(missing)}")


class SubprocessEngineError(RuntimeError):
    """A subprocess engine failed or returned an invalid message."""


class SubprocessEngineV2(PlacementEngineV2, RoutingEngineV2):
    def __init__(self, cmd: list[str | os.PathLike], timeout: float = 60.0):
        if not cmd or not cmd[0] or timeout <= 0:
            raise ValueError("An engine command and positive timeout are required")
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

    def route(self, request: RoutingRequestV2) -> RoutingOutputV2:
        self._check_request(request, "routing")
        return self._run(request, RoutingOutputV2)

    def _check_request(self, request, role):
        capabilities = self.describe()
        if capabilities.role not in (role, "both"):
            raise ValueError(f"{capabilities.engine_name} does not implement {role}")
        assert_capabilities_compatible(capabilities, request.board, request.contract)
        if request.local_window is not None and not capabilities.supports_local_window:
            raise ValueError(f"{capabilities.engine_name} lacks supports_local_window")
        if isinstance(request, PlacementRequestV2) and request.benders_cuts and not capabilities.supports_benders_cuts:
            raise ValueError(f"{capabilities.engine_name} lacks supports_benders_cuts")

    def _run(self, request: ProtocolModel, response_type):
        file_input = any("{input}" in arg for arg in self.cmd)
        file_output = any("{output}" in arg for arg in self.cmd)
        data = request.model_dump_json().encode("utf-8")
        directory = TemporaryDirectory(prefix="coopt-v2-engine-") if file_input or file_output else nullcontext()
        with directory as folder:
            if folder is None:
                return self._exchange(self.cmd, response_type, data)
            source, dest = Path(folder) / "input.json", Path(folder) / "output.json"
            cmd = [arg.replace("{input}", str(source)).replace("{output}", str(dest)) for arg in self.cmd]
            if file_input:
                source.write_bytes(data)
            return self._exchange(cmd, response_type, b"" if file_input else data, dest if file_output else None)

    def _exchange(self, cmd, response_type, data=b"", output_path=None):
        try:
            result = subprocess.run(cmd, input=data, capture_output=True, timeout=self.timeout,
                                    env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
            if result.returncode:
                detail = (result.stderr or result.stdout).decode("utf-8", errors="replace").strip()[:1000]
                raise SubprocessEngineError(f"{cmd[0]} exited with status {result.returncode}: {detail}")
            output = output_path.read_bytes() if output_path else result.stdout
            return response_type.model_validate_json(output.decode("utf-8-sig"))
        except (OSError, UnicodeError, ValidationError, subprocess.TimeoutExpired) as exc:
            raise SubprocessEngineError(f"Could not read {response_type.__name__} from {cmd[0]}: {exc}") from exc
