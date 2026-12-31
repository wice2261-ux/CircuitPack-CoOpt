"""Engine-independent constraints for PCB placement and routing."""

from typing import Literal

from pydantic import BaseModel, Field

from .board import BBox2D


class ComponentKeepout(BaseModel):
    """Exclusion area following the placed courtyard. Layer 12 spans all layers."""

    comp_ref: str = Field(min_length=1)
    layer_ids: list[int] = Field(default_factory=lambda: [12], min_length=1)
    prohibit_types: list[str] = Field(default_factory=lambda: ["COPPER"], min_length=1)
    margin_mm: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    reason: str = ""


class AnchorHint(BaseModel):
    """Preferred absolute pose of a component origin and its local search radius."""

    comp_ref: str = Field(min_length=1)
    x_mm: float = Field(allow_inf_nan=False)
    y_mm: float = Field(allow_inf_nan=False)
    radius_mm: float = Field(default=4.0, ge=0, allow_inf_nan=False)
    angle_deg: float | None = Field(default=None, ge=0, le=270, multiple_of=90)
    lock_rotation: bool = False
    priority: Literal["core", "peripheral"] = "core"


class ModuleGroupConstraint(BaseModel):
    pack_id: str
    members: list[str]
    mode: Literal["rigid", "elastic"] = "rigid"
    # Each tuple is (dx_mm, dy_mm, d_angle_deg).
    template_offsets_mm: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    allow_edge_fallback_elastic: bool = True
    edge_fallback_tolerance_mm: float = 2.0
    core_locked_members: list[str] = Field(default_factory=list)


class DiffPairConstraint(BaseModel):
    name: str
    positive_net: str
    negative_net: str
    flow_chain: list[str] = Field(default_factory=list)
    width_mm: float = 0.15
    gap_mm: float = 0.15
    max_vias: int = 2


class DecouplingConstraint(BaseModel):
    cap_ref: str
    target_ic: str
    target_pin: str = ""
    power_net: str = ""
    max_dist_mm: float = 2.5


class LayerPolicyConstraint(BaseModel):
    policy: Literal["top_only", "prefer_top", "both"] = "prefer_top"
    bottom_penalty: float = 50.0
    locked_layers: dict[str, Literal["TOP", "BOTTOM"]] = Field(default_factory=dict)


class SpatialLockConstraint(BaseModel):
    comp_ref: str
    lock_type: Literal["fixed", "board_edge", "forbid_zone"]
    edge: Literal["LEFT", "RIGHT", "TOP", "BOTTOM", "ANY"] | None = None
    zone_bbox: BBox2D | None = None
    facing: Literal["OUTWARD", "ANY"] | None = None
    mating_clearance_mm: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    allow_courtyard_overhang: bool = False


class NeckDownPolicy(BaseModel):
    min_width_mm: float = Field(gt=0)
    max_length_mm: float = Field(gt=0)
    min_clearance_mm: float | None = Field(default=None, ge=0)
    scope: Literal["pad_entry"] = "pad_entry"
    provenance: str = ""


class WidthProfile(BaseModel):
    nominal_width_mm: float = Field(gt=0)
    neck_down: NeckDownPolicy | None = None
    enforcement: Literal["strict", "advisory"] = "strict"
    provenance: str = ""


class NetClassConstraint(BaseModel):
    name: str
    nets: list[str]
    width_mm: float
    clearance_mm: float
    via_drill_mm: float = 0.3
    via_diameter_mm: float = 0.6
    width_profile: WidthProfile | None = None


class ConstraintContract(BaseModel):
    schema_version: str = "1.0"
    name: str = "default"
    preserve_schematic_pins: bool = True
    module_groups: list[ModuleGroupConstraint] = Field(default_factory=list)
    diff_pairs: list[DiffPairConstraint] = Field(default_factory=list)
    decoupling: list[DecouplingConstraint] = Field(default_factory=list)
    layer_policy: LayerPolicyConstraint = Field(default_factory=LayerPolicyConstraint)
    spatial_locks: list[SpatialLockConstraint] = Field(default_factory=list)
    component_keepouts: list[ComponentKeepout] = Field(default_factory=list)
    anchor_hints: list[AnchorHint] = Field(default_factory=list)
    net_classes: list[NetClassConstraint] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
