"""Routing results, feedback and verifiable conflict evidence."""

import hashlib
import json
from math import floor
from typing import Literal

from pydantic import Field, model_validator

from .consistency import SolveStatus
from .constraints import TypedEndpointRef
from .board import BBox2D, BoardIRv2, ProtocolModel, TrackV2, ViaV2

EvidenceLevel = Literal["HEURISTIC_CONGESTION", "OBSERVED_GEOM_VIOLATION", "CAPACITY_CUT_PROOF"]
WitnessKind = Literal[
    "channel_overflow", "pad_escape_blocked", "diff_pair_sweep_blocked", "diff_pair_polarity_cross",
    "decoupling_detour", "keepout_clearance", "copper_clearance", "unconnected_endpoint", "solver_timeout",
]


class ConflictWitness(ProtocolModel):
    witness_id: str
    signature: str = ""
    kind: WitnessKind
    evidence_level: EvidenceLevel
    object_refs: list[str] = Field(default_factory=list)
    layer_ids: list[int] = Field(default_factory=list)
    region_bbox: BBox2D
    demand_mm: float = Field(default=0, ge=0)
    capacity_mm: float = Field(default=0, ge=0)
    overflow_mm: float = Field(default=0, ge=0)
    pose_digest: str = ""
    rule_digest: str = ""
    region_digest: str = ""
    dependent_comp_poses: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    blocking_comp_ids: list[str] = Field(default_factory=list)
    blocking_object_ids: list[str] = Field(default_factory=list)
    constraint_id: str = ""
    cap_endpoint: TypedEndpointRef | None = None
    target_endpoint: TypedEndpointRef | None = None
    actual_len_mm: float | None = None
    max_routed_len_mm: float | None = None
    excess_mm: float | None = None
    suggested_actions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def canonical_signature(self):
        if not self.signature:
            bucket = [floor(value) for value in self.region_bbox.bounds]
            values = [self.kind, sorted(set(self.object_refs)), sorted(set(self.layer_ids)), bucket]
            if self.constraint_id or self.blocking_object_ids:
                values.extend([self.constraint_id, sorted(set(self.blocking_object_ids))])
            self.signature = hashlib.sha256(json.dumps(values, ensure_ascii=False).encode("utf-8")).hexdigest()
        return self


class ChannelEdgeLoad(ProtocolModel):
    edge_id: str
    layer_ids: list[int] = Field(default_factory=list)
    demand_mm: float = Field(default=0, ge=0)
    capacity_mm: float = Field(default=0, ge=0)
    overflow_mm: float = Field(default=0, ge=0)
    net_refs: list[str] = Field(default_factory=list)
    price: float = Field(default=0, ge=0)


class RelocationQuote(ProtocolModel):
    comp_id: str
    dx_mm: float = 0.0
    dy_mm: float = 0.0
    cost: float = 0.0
    witness_signature: str = ""


class BendersCut(ProtocolModel):
    cut_id: str
    witness: ConflictWitness
    blocking_poses: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    rule_digest: str = ""
    dependent_comp_poses: dict[str, tuple[float, float, float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_proof(self):
        if self.witness.evidence_level != "CAPACITY_CUT_PROOF" or self.witness.kind == "solver_timeout":
            raise ValueError("Permanent Benders cuts require CAPACITY_CUT_PROOF evidence")
        return self


class DecouplingFeedback(ProtocolModel):
    cap_ref: str
    target: str
    geom_dist_mm: float | None = None
    routed_len_mm: float | None = None


class ForcePush(ProtocolModel):
    comp_id: str
    dx_mm: float
    dy_mm: float
    deficit_mm: float = Field(gt=0)
    nets: list[str]
    layer_id: int
    region_bbox: BBox2D


class Feedbackv2(ProtocolModel):
    force_pushes: list[ForcePush] = Field(default_factory=list)
    solve_status: SolveStatus = "unverified"
    # Diagnostics from individual attempts may survive a successful retry.
    # Keep extension fields (including nested blocker data) intact on relay.
    route_failures: list[dict] = Field(default_factory=list)
    failure_counts_by_code: dict[str, int] = Field(default_factory=dict)
    budget_escalations: int = Field(default=0, ge=0)
    shove_commits: int = Field(default=0, ge=0)
    swap_chain_commits: int = Field(default=0, ge=0)
    density_anchors_injected: int = Field(default=0, ge=0)
    phase2_vias_removed: int = Field(default=0, ge=0)
    phase2_length_saved_mm: float = Field(default=0, ge=0)
    diff_pair_diagnostics: list[dict] = Field(default_factory=list)
    ripup_rollback_reasons: dict[str, int] = Field(default_factory=dict)
    search_metrics: dict[str, int] = Field(default_factory=dict)
    iteration: int = 0
    converged: bool = False
    routed_ratio: float = Field(default=0, ge=0, le=1)
    unrouted_nets: list[str] = Field(default_factory=list)
    witnesses: list[ConflictWitness] = Field(default_factory=list)
    channel_loads: list[ChannelEdgeLoad] = Field(default_factory=list)
    relocation_quotes: list[RelocationQuote] = Field(default_factory=list)
    connected_endpoints: int = Field(default=0, ge=0)
    total_endpoints: int = Field(default=0, ge=0)
    unconnected_endpoints: list[str] = Field(default_factory=list)
    decoupling_stats: list[DecouplingFeedback] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_search_evidence(self):
        for failure in self.route_failures:
            if failure.get("solve_status") not in (
                "budget_exhausted", "candidate_truncated", "search_exhausted", "unverified",
            ) or failure.get("evidence_level") == "CAPACITY_CUT_PROOF":
                raise ValueError("A failed search attempt cannot certify feasibility or a capacity cut")
        return self


class RoutingResultV2(ProtocolModel):
    engine_name: str = ""
    tracks: list[TrackV2] = Field(default_factory=list)
    vias: list[ViaV2] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def from_board(cls, board: BoardIRv2) -> "RoutingResultV2":
        return cls(engine_name="existing", tracks=board.tracks, vias=board.vias).model_copy(deep=True)


class RoutingOutputV2(ProtocolModel):
    result: RoutingResultV2
    feedback: Feedbackv2 = Field(default_factory=Feedbackv2)
