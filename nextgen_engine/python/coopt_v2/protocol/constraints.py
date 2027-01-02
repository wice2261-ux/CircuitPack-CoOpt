"""Typed placement and routing constraints."""

from enum import IntEnum
from typing import Any, Literal

from pydantic import Field, model_validator

from .consistency import LengthMetricKind
from .intents import (
    Assembly3DCheck, CopperPourIntent, CurrentLoop, ElectricalPath, GroundDomain, HeightRegion,
    ImpedanceTarget, IntentMeta, IntentPrimitive, IntentStrength, PowerBranch, RegionConstraint,
    ReturnReference, ShieldBoundary, SidePolicy, SpatialRelation, SymmetryArray,
    TestAccess, ThermalRelation, ViaPattern,
)
from .physics import ConfirmedStackupSpec
from .rules import LayerOperationPolicyV2, ManufacturingProfileV2, RunPolicyV2
from .board import BBox2D, ProtocolModel, Side

ConstraintStrength = IntentStrength


class _ConstraintIntent(ProtocolModel):
    # Keep legacy serialized payloads stable when no policy was supplied.
    intent_id: str = Field(default="", exclude_if=lambda value: value == "")
    strength: ConstraintStrength = Field(default="S1", exclude_if=lambda value: value == "S1")
    relax_policy: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)


EndpointRole = Literal[
    "diff_pos_in", "diff_pos_out", "diff_neg_in", "diff_neg_out", "decoupling_cap_pwr",
    "decoupling_cap_gnd", "ic_power_pin", "ic_gnd_pin", "bus_master", "bus_slave", "generic",
]


class TypedEndpointRef(ProtocolModel):
    comp_id: str
    designator: str
    pad_number: str
    pad_id: str = ""
    net: str
    role: EndpointRole = "generic"


class DiffPairStageRef(ProtocolModel):
    comp_id: str
    designator: str
    endpoint_refs: list[TypedEndpointRef] = Field(default_factory=list)


class ComponentKeepoutV2(_ConstraintIntent):
    """Exclusion area following the placed courtyard. Layer 12 spans all layers."""

    comp_ref: str = Field(min_length=1)
    layer_ids: list[int] = Field(default_factory=lambda: [12], min_length=1)
    prohibit_types: list[str] = Field(default_factory=lambda: ["COPPER"], min_length=1)
    margin_mm: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    reason: str = ""
    except_refs: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)


class AnchorHintV2(ProtocolModel):
    """Absolute pose preference. Fixed placement and mating locks take precedence."""

    comp_ref: str = Field(min_length=1)
    x_mm: float
    y_mm: float
    radius_mm: float = Field(default=4.0, ge=0)
    angle_deg: float | None = Field(default=None, ge=0, le=270, multiple_of=90)
    lock_rotation: bool = False
    priority: Literal["core", "peripheral"] = "core"


class ModuleGroupV2(_ConstraintIntent):
    pack_id: str
    members: list[str]
    mode: Literal["rigid", "elastic"] = "rigid"
    template_offsets_mm: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    anchor_ref: str = ""
    allow_rotation: bool = True
    allow_edge_fallback_elastic: bool = True
    edge_fallback_tolerance_mm: float = Field(default=2.0, ge=0)
    core_locked_members: list[str] = Field(default_factory=list)

    def supports_elastic_shift(self, designator: str, policy: "MobilityPolicy | None") -> bool:
        if policy is not None:
            return policy.mode in {"elastic_member", "free"}
        return self.allow_edge_fallback_elastic and designator.startswith(("C", "R", "L", "FB"))


class DiffPairV2Constraint(_ConstraintIntent):
    intent_status: Literal["resolved", "ambiguous"] = "resolved"
    name: str
    positive_net: str
    negative_net: str
    flow_chain: list[str] = Field(default_factory=list)
    stages: list[DiffPairStageRef] = Field(default_factory=list)
    endpoint_refs: list[TypedEndpointRef] = Field(default_factory=list)
    width_mm: float = Field(default=0.15, gt=0)
    gap_mm: float = Field(default=0.15, ge=0)
    max_skew_mm: float | None = Field(default=None, ge=0)
    max_vias: int = Field(default=2, ge=0)


class DecouplingV2Constraint(_ConstraintIntent):
    cap_ref: str = ""
    target_ic: str = ""
    target_pin: str = ""
    power_net: str = ""
    max_dist_mm: float = Field(default=2.5, gt=0)
    max_routed_len_mm: float | None = Field(default=None, gt=0)
    cap_endpoint: TypedEndpointRef | None = None
    target_endpoint: TypedEndpointRef | None = None


class LayerPolicyV2(_ConstraintIntent):
    policy: Literal["top_only", "prefer_top", "both"] = "prefer_top"
    bottom_penalty: float = Field(default=50, ge=0)
    locked_layers: dict[str, Side] = Field(default_factory=dict)


class SpatialLockV2(_ConstraintIntent):
    comp_ref: str
    lock_type: Literal["fixed", "board_edge", "forbid_zone"]
    edge: Literal["LEFT", "RIGHT", "TOP", "BOTTOM", "ANY"] | None = None
    zone_bbox: BBox2D | None = None
    edge_tolerance_mm: float = Field(default=0.02, ge=0)
    allow_courtyard_overhang: bool = False
    facing: Literal["OUTWARD", "ANY"] | None = None
    mating_clearance_mm: float = Field(default=0.0, ge=0, allow_inf_nan=False)


class MobilityPolicy(_ConstraintIntent):
    comp_ref: str
    comp_id: str = ""
    mode: Literal["fixed", "rigid_member", "elastic_member", "free"] = "free"
    allowed_translation_region: BBox2D | None = None
    allowed_rotation: bool = True
    max_drift_mm: float | None = Field(default=None, ge=0)
    electrical_dependencies: list[str] = Field(default_factory=list)


def resolve_mobility_policies(board, contract) -> dict[str, MobilityPolicy]:
    """Resolve explicit policies only. Missing entries retain legacy behavior."""
    if not contract.mobility_policies:
        return {}
    ids = {c.id for c in board.components}
    refs = {}
    for comp in board.components:
        refs[comp.designator] = None if comp.designator in refs else comp.id
    refs.update({cid: cid for cid in ids})
    result = {}
    for policy in contract.mobility_policies:
        cid = policy.comp_id if policy.comp_id in ids else refs.get(policy.comp_ref)
        if cid is None:
            continue
        if cid in result:
            raise ValueError(f"Multiple mobility policies for component {cid!r}")
        result[cid] = policy if policy.comp_id == cid else policy.model_copy(update={"comp_id": cid})
    return result


def policy_fixed_ids(contract, refs, policies):
    """Without a group transform a rigid member has no independent motion."""
    fixed = {cid for cid, p in policies.items() if p.mode == "fixed"}
    rigid = {cid for cid, p in policies.items() if p.mode == "rigid_member"}
    if rigid:
        rigid.difference_update(refs.get(r) for g in contract.module_groups for r in g.members)
    return fixed | rigid


class NeckDownPolicyV2(ProtocolModel):
    min_width_mm: float = Field(gt=0)
    max_length_mm: float = Field(gt=0)
    min_clearance_mm: float | None = Field(default=None, ge=0)
    scope: Literal["pad_entry"] = "pad_entry"
    provenance: str = ""


class WidthProfileV2(ProtocolModel):
    nominal_width_mm: float = Field(gt=0)
    neck_down: NeckDownPolicyV2 | None = None
    enforcement: Literal["strict", "advisory"] = "strict"
    provenance: str = ""


class NetClassV2(_ConstraintIntent):
    name: str
    nets: list[str]
    width_mm: float = Field(gt=0)
    clearance_mm: float = Field(ge=0)
    via_drill_mm: float = Field(default=0.3, gt=0)
    via_diameter_mm: float = Field(default=0.6, gt=0)
    independent_branches: bool = False
    width_profile: WidthProfileV2 | None = None
    provenance: str = ""

    @model_validator(mode="after")
    def validate_width_profile(self):
        profile = self.width_profile
        if profile is None:
            return self
        if profile.nominal_width_mm > self.width_mm:
            raise ValueError("nominal_width_mm exceeds net class width_mm")
        neck = profile.neck_down
        if neck and neck.min_width_mm > profile.nominal_width_mm:
            raise ValueError("min_width_mm exceeds nominal_width_mm")
        if neck and neck.min_clearance_mm is not None and neck.min_clearance_mm > self.clearance_mm:
            raise ValueError("min_clearance_mm exceeds net class clearance_mm")
        return self


class ZoneHint(_ConstraintIntent):
    hint_id: str
    targets: list[str]
    preferred_zone: Literal[
        "NORTH", "SOUTH", "EAST", "WEST", "CENTER", "EDGE_NORTH", "EDGE_SOUTH", "EDGE_EAST",
        "EDGE_WEST", "EDGE_TOP", "EDGE_BOTTOM", "EDGE_LEFT", "EDGE_RIGHT",
    ] | None = None
    zone_bbox: BBox2D | None = None
    repel_from: list[str] = Field(default_factory=list)
    min_separation_mm: float = Field(default=0, ge=0)
    flow_axis: str = ""
    rationale: str = ""


class EquityWaiver(ProtocolModel):
    waiver_id: str
    case_signature: str
    target_refs: list[str]
    waived_rule: Literal[
        "top_only_allow_bottom", "rigid_to_elastic", "relax_decoupling_mm", "allow_extra_diff_via",
        "layer_preference_override", "allow_power_neck_down",
    ]
    parameters: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    issued_by: str = ""
    verified: bool = False


class ConstraintTier(IntEnum):
    CONSTITUTION = 0
    STATUTE = 1
    CUSTOM = 2


class Contractv2(ProtocolModel):
    length_metric: LengthMetricKind = "trace_centerline_2d"
    manufacturing: ManufacturingProfileV2 | None = None
    named_fab_preset: ManufacturingProfileV2 | None = None
    layer_policies: list[LayerOperationPolicyV2] = Field(default_factory=list)
    run_policy: RunPolicyV2 = Field(default_factory=RunPolicyV2)
    schema_version: Literal["2.0", "2.1"] = "2.0"
    name: str = "default"
    preserve_schematic_pins: Literal[True] = Field(default=True, frozen=True)
    module_groups: list[ModuleGroupV2] = Field(default_factory=list)
    diff_pairs: list[DiffPairV2Constraint] = Field(default_factory=list)
    decoupling: list[DecouplingV2Constraint] = Field(default_factory=list)
    layer_policy: LayerPolicyV2 = Field(default_factory=LayerPolicyV2)
    spatial_locks: list[SpatialLockV2] = Field(default_factory=list)
    component_keepouts: list[ComponentKeepoutV2] = Field(default_factory=list)
    anchor_hints: list[AnchorHintV2] = Field(default_factory=list)
    mobility_policies: list[MobilityPolicy] = Field(default_factory=list)
    net_classes: list[NetClassV2] = Field(default_factory=list)
    endpoint_refs: list[TypedEndpointRef] = Field(default_factory=list)
    zone_hints: list[ZoneHint] = Field(default_factory=list)
    equity_waivers: list[EquityWaiver] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    intents: list[IntentPrimitive] = Field(default_factory=list, exclude_if=lambda v: not v)
    intent_meta: dict[str, IntentMeta] = Field(default_factory=dict, exclude_if=lambda v: not v)
    confirmed_stackup: ConfirmedStackupSpec | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def spatial_relations(self) -> list[SpatialRelation]:
        return [item for item in self.intents if isinstance(item, SpatialRelation)]

    @property
    def symmetry_arrays(self) -> list[SymmetryArray]:
        return [item for item in self.intents if isinstance(item, SymmetryArray)]

    @property
    def region_constraints(self) -> list[RegionConstraint]:
        return [item for item in self.intents if isinstance(item, RegionConstraint)]

    @property
    def current_loops(self) -> list[CurrentLoop]:
        return [item for item in self.intents if isinstance(item, CurrentLoop)]

    @property
    def electrical_paths(self) -> list[ElectricalPath]:
        return [item for item in self.intents if isinstance(item, ElectricalPath)]

    @property
    def power_branches(self) -> list[PowerBranch]:
        return [item for item in self.intents if isinstance(item, PowerBranch)]

    @property
    def return_references(self) -> list[ReturnReference]:
        return [item for item in self.intents if isinstance(item, ReturnReference)]

    @property
    def copper_pour_intents(self) -> list[CopperPourIntent]:
        return [item for item in self.intents if isinstance(item, CopperPourIntent)]

    @property
    def via_patterns(self) -> list[ViaPattern]:
        return [item for item in self.intents if isinstance(item, ViaPattern)]

    @property
    def shield_boundaries(self) -> list[ShieldBoundary]:
        return [item for item in self.intents if isinstance(item, ShieldBoundary)]

    @property
    def ground_domains(self) -> list[GroundDomain]:
        return [item for item in self.intents if isinstance(item, GroundDomain)]

    @property
    def thermal_relations(self) -> list[ThermalRelation]:
        return [item for item in self.intents if isinstance(item, ThermalRelation)]

    @property
    def height_regions(self) -> list[HeightRegion]:
        return [item for item in self.intents if isinstance(item, HeightRegion)]

    @property
    def side_policies(self) -> list[SidePolicy]:
        return [item for item in self.intents if isinstance(item, SidePolicy)]

    @property
    def impedance_targets(self) -> list[ImpedanceTarget]:
        return [item for item in self.intents if isinstance(item, ImpedanceTarget)]

    @property
    def test_accesses(self) -> list[TestAccess]:
        return [item for item in self.intents if isinstance(item, TestAccess)]

    @property
    def assembly_3d_checks(self) -> list[Assembly3DCheck]:
        return [item for item in self.intents if isinstance(item, Assembly3DCheck)]

    def with_length_budget(self, source: TypedEndpointRef, target: TypedEndpointRef,
                           max_routed_len_mm: float, *, max_dist_mm: float | None = None,
                           intent_id: str = "", strength: IntentStrength = "S1",
                           relax_policy: dict[str, Any] | None = None) -> "Contractv2":
        """Compile any typed same-net pair into the existing audited length records.

        The geometric ceiling defaults to the routed ceiling. Supply it separately
        when pad contacts permit a shorter path than the centre-to-centre span.
        """
        if not source.net or source.net != target.net:
            raise ValueError("A length budget requires two endpoints on the same net")
        pair = DecouplingV2Constraint(
            intent_id=intent_id, strength=strength, relax_policy=relax_policy,
            cap_endpoint=source, target_endpoint=target, power_net=source.net,
            cap_ref=source.designator, target_ic=target.designator, target_pin=target.pad_number,
            max_routed_len_mm=max_routed_len_mm,
            max_dist_mm=max_routed_len_mm if max_dist_mm is None else max_dist_mm,
        )
        return self.model_copy(update={"decoupling": [*self.decoupling, pair]})


class ContractV21(Contractv2):
    schema_version: Literal["2.1"] = "2.1"
