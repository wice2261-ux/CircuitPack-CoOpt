"""Strict protocol models for controlled local ECO requests and reports."""

from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from .base import BBox2D, ProtocolModel
from .intents import IntentPatch


def _check_ordered_bbox(bbox: BBox2D, label: str) -> None:
    if not (bbox.min_x_mm < bbox.max_x_mm and bbox.min_y_mm < bbox.max_y_mm):
        raise ValueError(f"{label} must have strictly ordered bounds (min < max), got {bbox.bounds}")


class EcoRequest(ProtocolModel):
    """Bounded local Engineering Change Order request."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: Literal["2.1"] = "2.1"
    base_revision: int | None = None
    base_board_digest: str | None = None
    base_contract_digest: str | None = None
    base_rule_digest: str | None = None
    rationale: str = ""
    target_comp_refs: list[str] = Field(default_factory=list)
    target_nets: list[str] = Field(default_factory=list)
    local_window: BBox2D | None = None
    protected_comp_refs: list[str] = Field(default_factory=list)
    protected_regions: list[BBox2D] = Field(default_factory=list)
    protected_nets: list[str] = Field(default_factory=list)
    protected_intent_ids: list[str] = Field(default_factory=list)
    intent_patch: IntentPatch | None = None
    allow_dynamic_side_flip: bool = False
    max_unfreeze_hops: int = Field(default=1, ge=0, le=2)
    max_unfreeze_comps: int = Field(default=12, ge=1, le=24)
    time_budget_s: float = Field(default=30.0, gt=0, le=300.0)

    @model_validator(mode="after")
    def validate_scope_and_boxes(self) -> "EcoRequest":
        if not (
            self.target_comp_refs
            or self.target_nets
            or self.local_window is not None
            or self.intent_patch is not None
        ):
            raise ValueError(
                "EcoRequest requires at least one of target_comp_refs, target_nets, local_window, or intent_patch"
            )
        if self.local_window is not None:
            _check_ordered_bbox(self.local_window, "local_window")
        for idx, region in enumerate(self.protected_regions):
            _check_ordered_bbox(region, f"protected_regions[{idx}]")
        return self


class EcoScope(ProtocolModel):
    """Derived local unfreeze and protection scope for a controlled ECO."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    target_comp_ids: list[str] = Field(default_factory=list)
    unfrozen_comp_ids: list[str] = Field(default_factory=list)
    protected_comp_ids: list[str] = Field(default_factory=list)
    protected_nets: list[str] = Field(default_factory=list)
    rerouted_nets: list[str] = Field(default_factory=list)
    local_window: BBox2D | None = None
    conflicts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class EcoReport(ProtocolModel):
    """Verification report and rollback outcome for a controlled local ECO."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    accepted: bool
    rollback_applied: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    base_board_digest: str = ""
    base_contract_digest: str = ""
    base_rule_digest: str = ""
    unfrozen_comp_ids: list[str] = Field(default_factory=list)
    protected_comp_ids: list[str] = Field(default_factory=list)
    disturbed_protected_comps: list[str] = Field(default_factory=list)
    protected_route_violations: list[str] = Field(default_factory=list)
    regressed_intent_ids: list[str] = Field(default_factory=list)
    rerouted_nets: list[str] = Field(default_factory=list)
    local_window: BBox2D | None = None
    before_summary: dict[str, Any] = Field(default_factory=dict)
    after_summary: dict[str, Any] = Field(default_factory=dict)
    intent_receipts: list[dict[str, Any]] = Field(default_factory=list)
    intent_evaluations: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_ms: float = 0.0
