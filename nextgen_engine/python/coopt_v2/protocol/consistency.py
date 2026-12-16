"""Wire types shared by the routing kernel and independent verifier."""

from typing import Literal

from pydantic import Field

from .base import ProtocolModel

SolveStatus = Literal[
    "feasible", "infeasible_proven", "search_exhausted", "budget_exhausted",
    "candidate_truncated", "unsupported", "unverified",
]
LengthMetricKind = Literal["trace_centerline_2d", "trace_plus_vertical", "delay_weighted", "custom_path_metric"]


class DefectKey(ProtocolModel, frozen=True):
    rule_id: str
    feature_ids: tuple[str, ...]
    layer_id: int | None = None
    geometry_fingerprint: str


class DefectDiff(ProtocolModel):
    inherited: list[DefectKey] = Field(default_factory=list)
    new: list[DefectKey] = Field(default_factory=list)
    worsened: list[DefectKey] = Field(default_factory=list)
    resolved: list[DefectKey] = Field(default_factory=list)


class ContactEvidence(ProtocolModel):
    a_id: str
    b_id: str
    layer_id: int
    physical_state: Literal["certain_contact", "numerically_ambiguous", "certain_separation"]
    distance_mm: float = Field(ge=0)
    uncertainty_bound_mm: float = Field(ge=0)
    overlap_width_mm: float = Field(ge=0)
    baseline_contact_id: str | None = None
