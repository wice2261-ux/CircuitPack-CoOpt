"""Strict intent inputs and separate compilation and evaluation evidence."""

from typing import Annotated, Any, ClassVar, Literal, Union

from pydantic import ConfigDict, Field, model_validator

from .base import BBox2D, ProtocolModel
from .board import Side
from .physics import Component3DModel, EnclosureObstacle3D

IntentStrength = Literal["H0", "H1", "S1", "S2"]
IntentCompileStatus = Literal["COMPILED", "PARTIALLY_COMPILED", "CONFLICTED", "UNSUPPORTED"]
IntentEvalStatus = Literal[
    "SATISFIED", "PARTIALLY_SATISFIED", "VIOLATED", "CONFLICTED", "UNSUPPORTED", "UNVERIFIED",
]


class _IntentInput(ProtocolModel):
    model_config = ConfigDict(extra="forbid")

    intent_id: str = ""
    strength: IntentStrength = "S1"
    priority: int = Field(default=50, ge=0, le=100)
    confidence: float = Field(default=1.0, ge=0, le=1)
    relax_policy: dict[str, Any] | None = None
    rationale: str = ""


class IntentMeta(_IntentInput):
    intent_id: str
    source: str = "agent"
    tags: list[str] = Field(default_factory=list)


class SpatialRelation(_IntentInput):
    kind: Literal["spatial_relation"] = "spatial_relation"
    relation: Literal[
        "near", "separate", "inside", "outside", "side_of", "face_towards", "between",
        "ordered_path", "align", "opposite_side",
    ]
    subject_refs: list[str] = Field(min_length=1)
    object_refs: list[str] = Field(default_factory=list)
    metric: Literal[
        "l1_center", "linf_center", "l1_edge", "linf_edge", "euclidean_center",
        "pad_to_pad_l1", "pad_to_pad_euclidean",
    ] = "l1_center"
    subject_pin: str = ""
    object_pin: str = ""
    net: str = ""
    max_dist_mm: float | None = Field(default=None, ge=0)
    min_dist_mm: float | None = Field(default=None, ge=0)
    axis: Literal[
        "X", "Y", "+X", "-X", "+Y", "-Y", "NORTH", "SOUTH", "EAST", "WEST", "TOP", "BOTTOM", "LEFT", "RIGHT",
    ] | None = None
    region_bbox: BBox2D | None = None
    tolerance_mm: float = Field(default=0.25, ge=0)

    @model_validator(mode="after")
    def check_distances(self):
        if self.min_dist_mm is not None and self.max_dist_mm is not None and self.min_dist_mm > self.max_dist_mm:
            raise ValueError("min_dist_mm exceeds max_dist_mm")
        return self


class SymmetryArray(_IntentInput):
    kind: Literal["symmetry_array"] = "symmetry_array"
    pattern: Literal["linear", "grid", "mirror", "common_centroid"]
    members: list[str] = Field(min_length=2)
    rows: int = Field(default=1, ge=1)
    cols: int | None = Field(default=None, ge=1)
    pitch_x_mm: float | None = Field(default=None, gt=0)
    pitch_y_mm: float | None = Field(default=None, gt=0)
    min_pitch_x_mm: float | None = Field(default=None, gt=0)
    min_pitch_y_mm: float | None = Field(default=None, gt=0)
    max_pitch_x_mm: float | None = Field(default=None, gt=0)
    max_pitch_y_mm: float | None = Field(default=None, gt=0)
    orientation_mode: Literal["uniform", "mirrored", "free"] = "uniform"
    axis: Literal["X", "Y"] = "X"
    sensitive_offsets_mm: dict[str, tuple[float, float]] = Field(default_factory=dict)
    tolerance_mm: float = Field(default=0.15, ge=0)
    center_hint_mm: tuple[float, float] | None = None
    layout_slots: list[tuple[int, int]] | None = None
    member_weights: dict[str, float] = Field(default_factory=dict, exclude_if=lambda v: not v)
    group_assignments: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    max_centroid_offset_mm: float | None = Field(default=None, ge=0, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def check_layout(self):
        if self.layout_slots is not None and len(self.layout_slots) != len(self.members):
            raise ValueError("layout_slots must have one entry per member")
        for axis, lo, hi in (("x", self.min_pitch_x_mm, self.max_pitch_x_mm),
                             ("y", self.min_pitch_y_mm, self.max_pitch_y_mm)):
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(f"min_pitch_{axis}_mm exceeds max_pitch_{axis}_mm")
        member_set = set(self.members)
        if self.member_weights:
            bad_keys = sorted(set(self.member_weights) - member_set)
            if bad_keys:
                raise ValueError(f"member_weights keys must be subset of members: {bad_keys}")
            for ref, weight in self.member_weights.items():
                if weight <= 0:
                    raise ValueError(f"member_weights[{ref!r}] must be > 0, got {weight}")
        if self.group_assignments:
            bad_keys = sorted(set(self.group_assignments) - member_set)
            if bad_keys:
                raise ValueError(f"group_assignments keys must be subset of members: {bad_keys}")
            if len(set(self.group_assignments.values())) < 2:
                raise ValueError("group_assignments must define at least 2 distinct groups")
        return self


class RegionConstraint(_IntentInput):
    kind: Literal["region_constraint"] = "region_constraint"
    strength: IntentStrength = "H1"
    mode: Literal["keepout", "keepin"] = "keepout"
    scope: Literal["board", "component_bound"] = "board"
    owner_ref: str = ""
    bbox: BBox2D | None = None
    polygon_mm: list[tuple[float, float]] = Field(default_factory=list)
    margin_mm: float = Field(default=0.5, ge=0)
    layer_ids: list[int] = Field(default_factory=lambda: [12], min_length=1)
    prohibit_types: list[str] = Field(default_factory=lambda: ["COMPONENT"], min_length=1)
    target_refs: list[str] = Field(default_factory=list)
    except_refs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_scope(self):
        if self.scope == "component_bound" and not self.owner_ref:
            raise ValueError("component_bound region requires owner_ref")
        if self.scope == "board" and self.bbox is None and len(self.polygon_mm) < 3:
            raise ValueError("board region requires bbox or at least three polygon_mm vertices")
        return self


class LoopEndpoint(ProtocolModel):
    model_config = ConfigDict(extra="forbid")

    comp_ref: str
    pin: str = ""
    net: str = ""


class CurrentLoop(_IntentInput):
    kind: Literal["current_loop"] = "current_loop"
    endpoints: list[LoopEndpoint] = Field(min_length=2)
    max_loop_l1_mm: float | None = Field(default=None, gt=0)
    max_span_x_mm: float | None = Field(default=None, gt=0)
    max_span_y_mm: float | None = Field(default=None, gt=0)
    prefer_same_side: bool = True
    max_vias: int | None = Field(default=None, ge=0)
    net_priority_boost: int = Field(default=10, ge=0)


class ElectricalPath(_IntentInput):
    kind: Literal["electrical_path"] = "electrical_path"
    stages: list[str] = Field(min_length=2)
    axis: Literal[
        "X", "Y", "+X", "-X", "+Y", "-Y", "NORTH", "SOUTH", "EAST", "WEST", "TOP", "BOTTOM", "LEFT", "RIGHT",
    ] | None = None
    max_stage_gap_mm: float | None = Field(default=None, gt=0)
    max_total_l1_mm: float | None = Field(default=None, gt=0)
    nets: list[str] = Field(default_factory=list)


class PowerBranch(_IntentInput):
    kind: Literal["power_branch"] = "power_branch"
    source_ref: str
    sink_refs: list[str] = Field(min_length=1)
    net: str
    current_a: float | None = Field(default=None, gt=0)
    trunk_width_mm: float | None = Field(default=None, gt=0)
    branch_width_mm: float | None = Field(default=None, gt=0)
    neck_down_width_mm: float | None = Field(default=None, gt=0)
    max_neck_length_mm: float | None = Field(default=None, gt=0)
    min_vias_per_transition: int = Field(default=1, ge=1)


class ReturnReference(_IntentInput):
    kind: Literal["return_reference"] = "return_reference"
    signal_nets: list[str] = Field(min_length=1)
    reference_net: str
    reference_layer_ids: list[int] = Field(default_factory=list)
    max_split_crossing_mm: float = Field(default=0.0, ge=0)
    require_return_via: bool = True
    max_return_via_dist_mm: float = Field(default=2.0, gt=0)
    corridor_margin_mm: float = Field(default=0.5, ge=0)
    reserve_corridor: bool = True


class CopperPourIntent(_IntentInput):
    kind: Literal["copper_pour_intent"] = "copper_pour_intent"
    net: str
    layer_ids: list[int] = Field(min_length=1)
    bbox: BBox2D | None = None
    polygon_mm: list[tuple[float, float]] = Field(default_factory=list)
    purpose: Literal["ground", "power", "thermal", "sw_node", "shield"] = "ground"
    min_area_mm2: float | None = Field(default=None, gt=0)
    clearance_mm: float | None = Field(default=None, ge=0)


class ViaPattern(_IntentInput):
    kind: Literal["via_pattern"] = "via_pattern"
    pattern: Literal[
        "island_anchor", "return_transition", "edge_fence", "shield_fence", "thermal", "current_transfer",
    ]
    net: str
    target_refs: list[str] = Field(default_factory=list)
    bbox: BBox2D | None = None
    polygon_mm: list[tuple[float, float]] = Field(default_factory=list)
    pitch_mm: float = Field(default=2.0, gt=0)
    min_vias: int = Field(default=1, ge=1)
    max_dist_mm: float = Field(default=2.0, gt=0)
    layer_ids: list[int] = Field(default_factory=list)


class ShieldBoundary(_IntentInput):
    kind: Literal["shield_boundary"] = "shield_boundary"
    owner_refs: list[str] = Field(default_factory=list)
    bbox: BBox2D | None = None
    polygon_mm: list[tuple[float, float]] = Field(default_factory=list)
    ground_net: str = "GND"
    layer_ids: list[int] = Field(default_factory=list)
    via_pitch_mm: float = Field(default=1.5, gt=0)
    margin_mm: float = Field(default=0.5, ge=0)
    guard_trace: bool = True


class GroundDomain(_IntentInput):
    kind: Literal["ground_domain"] = "ground_domain"
    domain_name: str
    ground_net: str
    member_refs: list[str] = Field(min_length=1)
    bbox: BBox2D | None = None
    isolated_from_domains: list[str] = Field(default_factory=list)
    min_separation_mm: float = Field(default=1.0, ge=0)
    tie_ref: str = ""


class ThermalRelation(_IntentInput):
    kind: Literal["thermal_relation"] = "thermal_relation"
    mode: Literal["isolate", "heatsink_zone", "thermal_vias"] = "isolate"
    heat_source_refs: list[str] = Field(min_length=1)
    sensitive_refs: list[str] = Field(default_factory=list)
    min_separation_mm: float | None = Field(default=None, ge=0)
    thermal_zone_bbox: BBox2D | None = None
    min_thermal_vias: int | None = Field(default=None, ge=1)
    thermal_net: str = ""


class HeightRegion(_IntentInput):
    kind: Literal["height_region"] = "height_region"
    strength: IntentStrength = "H1"
    bbox: BBox2D | None = None
    polygon_mm: list[tuple[float, float]] = Field(default_factory=list)
    layer: Side = "TOP"
    max_height_mm: float = Field(gt=0)
    except_refs: list[str] = Field(default_factory=list)
    component_heights_mm: dict[str, float] = Field(default_factory=dict)


class SidePolicy(_IntentInput):
    kind: Literal["side_policy"] = "side_policy"
    comp_refs: list[str] = Field(min_length=1)
    allowed_layers: list[Side] = Field(default_factory=lambda: ["TOP", "BOTTOM"])
    prefer_layer: Side = "TOP"
    bottom_penalty: float = Field(default=50.0, ge=0)
    require_same_side_with: list[str] = Field(default_factory=list)


class ImpedanceTarget(_IntentInput):
    kind: Literal["impedance_target"] = "impedance_target"
    mode: Literal["single_ended", "differential"] = "single_ended"
    net: str = ""
    diff_pair_name: str = ""
    positive_net: str = ""
    negative_net: str = ""
    target_ohm: float = Field(gt=0)
    tolerance_pct: float = Field(default=10.0, gt=0, le=50.0)
    layer_ids: list[int] = Field(default_factory=list)
    max_delay_ps: float | None = Field(default=None, gt=0)
    max_delay_skew_ps: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_target_nets(self):
        if self.mode == "single_ended":
            if not self.net:
                raise ValueError("single_ended ImpedanceTarget requires net")
        else:
            if not self.diff_pair_name and not (self.positive_net and self.negative_net):
                raise ValueError(
                    "differential ImpedanceTarget requires diff_pair_name or both positive_net and negative_net"
                )
        return self


class TestAccess(_IntentInput):
    __test__: ClassVar[bool] = False
    kind: Literal["test_access"] = "test_access"
    fixture_type: Literal["flying_probe", "bed_of_nails", "swd_debug"] = "flying_probe"
    target_nets: list[str] = Field(default_factory=list)
    probe_side: Literal["TOP", "BOTTOM", "ANY"] = "BOTTOM"
    min_probe_pitch_mm: float = Field(default=1.27, gt=0)
    min_pad_diameter_mm: float = Field(default=0.8, gt=0)
    probe_keepout_radius_mm: float = Field(default=0.5, ge=0)
    debug_connector_ref: str = ""
    max_stub_mm: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_access_targets(self):
        if not self.target_nets and not self.debug_connector_ref:
            raise ValueError("TestAccess requires target_nets or debug_connector_ref")
        return self


class Assembly3DCheck(_IntentInput):
    kind: Literal["assembly_3d"] = "assembly_3d"
    board_thickness_mm: float = Field(default=1.6, gt=0)
    min_clearance_mm: float = Field(default=0.5, ge=0)
    obstacles: list[EnclosureObstacle3D] = Field(default_factory=list)
    component_models: list[Component3DModel] = Field(default_factory=list)
    target_refs: list[str] = Field(default_factory=list)
    except_refs: list[str] = Field(default_factory=list)


IntentPrimitive = Annotated[
    Union[
        SpatialRelation, SymmetryArray, RegionConstraint,
        CurrentLoop, ElectricalPath, PowerBranch, ReturnReference,
        CopperPourIntent, ViaPattern, ShieldBoundary, GroundDomain,
        ThermalRelation, HeightRegion, SidePolicy,
        ImpedanceTarget, TestAccess, Assembly3DCheck,
    ],
    Field(discriminator="kind"),
]


class IntentReceipt(ProtocolModel):
    intent_id: str
    kind: str
    status: IntentCompileStatus
    strength: IntentStrength = "S1"
    resolved_refs: list[str] = Field(default_factory=list)
    compiled_targets: list[str] = Field(default_factory=list)
    consumers: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    conflict_with: list[str] = Field(default_factory=list)
    waiver_applied: str = ""


class IntentEvaluation(ProtocolModel):
    intent_id: str
    kind: str
    status: IntentEvalStatus
    strength: IntentStrength = "S1"
    consumers: list[str] = Field(default_factory=list)
    measured: dict[str, Any] = Field(default_factory=dict)
    target: dict[str, Any] = Field(default_factory=dict)
    residual_mm: float | None = None
    violated_refs: list[str] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    frozen_by_solver: list[str] = Field(default_factory=list)
    evidence_level: str = "EXACT_GEOMETRY"


class LengthBudgetSpec(ProtocolModel):
    model_config = ConfigDict(extra="forbid")

    intent_id: str = ""
    source_ref: str
    source_pin: str = ""
    target_ref: str
    target_pin: str = ""
    net: str = ""
    max_routed_len_mm: float = Field(gt=0)
    max_dist_mm: float | None = Field(default=None, gt=0)
    strength: IntentStrength = "S1"
    relax_policy: dict[str, Any] | None = None


class PatchOperation(ProtocolModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["add", "update", "remove"]
    section: str
    intent_id: str = ""
    key: str = ""
    value: dict[str, Any] | None = None


class IntentPatch(ProtocolModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2.1"] = "2.1"
    base_revision: int | None = None
    base_board_digest: str | None = None
    base_contract_digest: str | None = None
    rationale: str = ""
    operations: list[PatchOperation] = Field(default_factory=list)
    intents: list[IntentPrimitive] = Field(default_factory=list)
    intent_meta: dict[str, IntentMeta] = Field(default_factory=dict)

    # Section updates may be partial. The compiler validates the merged V2 records.
    layer_policy: dict[str, Any] | None = None
    spatial_locks: list[dict[str, Any]] | None = None
    module_groups: list[dict[str, Any]] | None = None
    mobility_policies: list[dict[str, Any]] | None = None
    diff_pairs: list[dict[str, Any]] | None = None
    diff_pair_max_vias: dict[str, int] | None = None
    decoupling: list[dict[str, Any]] | None = None
    decoupling_targets: dict[str, str | dict[str, Any]] | None = None
    decoupling_max_dist_mm: dict[str, float] | None = None
    length_budgets: list[LengthBudgetSpec] | None = None
    net_classes: list[dict[str, Any]] | None = None
    net_class_neck_down: list[str | dict[str, Any]] | None = None
    zone_hints: list[dict[str, Any]] | None = None
    layer_policies: list[dict[str, Any]] | None = None
    manufacturing: dict[str, Any] | None = None
    named_fab_preset: dict[str, Any] | None = None
    run_policy: dict[str, Any] | None = None
    anchor_hints: list[dict[str, Any]] | None = None
    component_keepouts: list[dict[str, Any]] | None = None
    equity_waivers: list[dict[str, Any]] | None = None
    confirmed_stackup: dict[str, Any] | None = None
