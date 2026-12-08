"""Request, result, and feedback models for engine plugins."""

from typing import Literal

from pydantic import BaseModel, Field

from cpco.ir import BBox2D, BoardIR, ConstraintContract, TrackSegment, ViaInstance


class ComponentPose(BaseModel):
    comp_id: str
    designator: str = ""
    x_mm: float
    y_mm: float
    angle_deg: float
    layer: Literal["TOP", "BOTTOM"] = "TOP"


class PlacementPlan(BaseModel):
    engine_name: str
    iteration: int = 0
    poses: list[ComponentPose]
    score: float = 0.0
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class CongestionHotspot(BaseModel):
    bbox: BBox2D
    layer: str = "TOP"
    overflow: int = 1
    blocking_components: list[str] = Field(default_factory=list)
    push_vectors_mm: dict[str, tuple[float, float]] = Field(default_factory=dict)


class DiffPairViolation(BaseModel):
    pair_name: str
    issue: str
    components: list[str] = Field(default_factory=list)
    suggested_action: str = ""


class DecouplingDetour(BaseModel):
    cap_ref: str
    target: str
    routed_len_mm: float
    limit_mm: float


class RoutingFeedback(BaseModel):
    iteration: int = 0
    converged: bool = False
    routed_ratio: float = 0.0
    unrouted_nets: list[str] = Field(default_factory=list)
    congestion_hotspots: list[CongestionHotspot] = Field(default_factory=list)
    diff_pair_violations: list[DiffPairViolation] = Field(default_factory=list)
    decoupling_detours: list[DecouplingDetour] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class RoutingResult(BaseModel):
    engine_name: str
    tracks: list[TrackSegment] = Field(default_factory=list)
    vias: list[ViaInstance] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)


class RoutingOutput(BaseModel):
    result: RoutingResult
    feedback: RoutingFeedback


class PlacementRequest(BaseModel):
    board: BoardIR
    contract: ConstraintContract
    feedback: RoutingFeedback | None = None
    iteration: int = 0


class RoutingRequest(BaseModel):
    board: BoardIR
    placement: PlacementPlan
    contract: ConstraintContract
    iteration: int = 0
