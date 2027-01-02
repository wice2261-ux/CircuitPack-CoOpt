"""Physical evidence and deterministic intersection of independent constraints (mm)."""

import hashlib
import json
from typing import Any, Literal

from pydantic import Field, model_validator

from .base import BBox2D, ProtocolModel

# Baseline keepout around mechanical openings, including unassigned solid fills.
MECHANICAL_GAP_MM = 0.254  # 10 mil


class RuleValue(ProtocolModel):
    status: Literal["enforced", "disabled", "unknown"] = "unknown"
    value: float | None = Field(default=None, ge=0)
    reason: str = ""
    provenance: str = ""

    @model_validator(mode="after")
    def check_value(self):
        if self.status == "enforced" and self.value is None:
            raise ValueError("An enforced rule needs a value")
        return self


class NativeRuleInventory(ProtocolModel):
    native_contact_mm: float = Field(default=0, ge=0)
    native_track_mm: float = Field(default=0, ge=0)
    native_edge_mm: float = Field(default=0, ge=0)
    pair_width_mm: float | None = Field(default=None, gt=0)
    pair_gap_mm: float | None = Field(default=None, ge=0)
    pair_skew_mm: float | None = Field(default=None, ge=0)
    edit_version: str = ""
    safe_matrix_status: Literal["resolved", "unknown_layout"] = "unknown_layout"
    safe_matrix_row_lengths: list[int] = []
    safe_layout_fingerprint: str = ""
    safe_matrix_raw: dict[str, Any] = {}
    hole_to_hole_plated: RuleValue = RuleValue()
    via_min_diameter_mm: RuleValue = RuleValue()
    via_def_diameter_mm: RuleValue = RuleValue()
    via_max_diameter_mm: RuleValue = RuleValue()
    via_min_drill_mm: RuleValue = RuleValue()
    via_def_drill_mm: RuleValue = RuleValue()
    via_max_drill_mm: RuleValue = RuleValue()
    solder_mask_status: Literal["resolved", "unknown_sentinel", "missing"] = "missing"
    solder_mask_sentinels: dict[str, Any] = {}
    authorized_blind_spans: dict[str, list[int]] = {}


ThicknessUnit = Literal["mil", "mm", "unknown"]
StackupConfidence = Literal["confirmed", "raw_partial", "unverified"]


class LayerPhysEntryV2(ProtocolModel):
    """Native physical layer evidence. Confidence describes the fields, not impedance."""

    layer_id: int
    z_index: int | None = None
    layer_role: Literal["copper", "dielectric", "solder_mask", "silkscreen", "paste", "other"] = "other"
    layer_name: str = ""
    material: str = ""
    thickness_raw: float | None = None
    thickness_unit: ThicknessUnit = "unknown"
    thickness_mm: float | None = None
    permittivity_raw: float | None = None
    loss_tangent_raw: float | None = None
    confidence: StackupConfidence = "unverified"
    source: str = "epcb2.LAYER_PHYS"
    unknowns: list[str] = Field(default_factory=list)


class LayerSpecV2(ProtocolModel):
    layer_id: int
    z_index: int
    native_layer_type: str
    side: Literal["OUTER_TOP", "INNER", "OUTER_BOTTOM"]
    pour_nets: list[str] = []
    material: str = ""
    thickness_raw: float | None = None
    thickness_unit: ThicknessUnit = "unknown"
    thickness_mm: float | None = None
    permittivity_raw: float | None = None
    stackup_confidence: StackupConfidence = "unverified"


Permission = Literal["allow", "prefer_avoid", "forbid", "requires_validation"]


class LayerOperationPolicyV2(ProtocolModel):
    layer_id: int
    region_bbox: BBox2D | None = None
    net_filter: list[str] = []
    route_track: Permission = "allow"
    place_via_land: Permission = "allow"
    drill_through: Permission = "allow"
    attach_to_copper: Permission = "allow"
    reserve_reference_corridor: Permission = "allow"
    preferred_nets: list[str] = []
    overflow_cost_multiplier: float = Field(default=1, ge=1)
    provenance: str = ""


def effective_layer_policy(board, contract, layer: int, net: str) -> LayerOperationPolicyV2 | None:
    """Resolve whole-layer defaults. Regional exceptions require the actual copper footprint."""
    policies = (*board.layer_operation_policies, *contract.layer_policies)
    for policy in reversed(policies):
        if (policy.layer_id == layer and policy.region_bbox is None
                and (not policy.net_filter or net in policy.net_filter)):
            return policy
    if not policies and layer in board.plane_layer_nets:
        plane = board.plane_layer_nets[layer]
        return LayerOperationPolicyV2(layer_id=layer, preferred_nets=[plane],
                                      route_track="allow" if net == plane else "forbid")
    return None


def layer_allows_tracks(board, contract, layer: int, net: str) -> bool:
    policy = effective_layer_policy(board, contract, layer, net)
    return policy is None or policy.route_track in ("allow", "prefer_avoid")


def routable_layers(board, contract, net: str) -> tuple[int, ...]:
    return tuple(layer for layer in board.active_copper_layers if layer_allows_tracks(board, contract, layer, net))


def preferred_nets(board, contract, layer: int, net: str = "") -> frozenset[str]:
    policy = effective_layer_policy(board, contract, layer, net)
    return frozenset(policy.preferred_nets) if policy else frozenset()


def layer_cost_multiplier(board, contract, layer: int, net: str) -> float:
    policy = effective_layer_policy(board, contract, layer, net)
    if not policy or net in policy.preferred_nets:
        return 1.0
    if policy.route_track == "prefer_avoid":
        return policy.overflow_cost_multiplier
    return 1.15 if policy.preferred_nets else 1.0


def dedicated_plane_layers(board, contract) -> dict[int, frozenset[str]]:
    if not board.layer_operation_policies and not contract.layer_policies:
        return {layer: frozenset([net]) for layer, net in board.plane_layer_nets.items()}
    return {spec.layer_id: frozenset(spec.pour_nets) for spec in board.layer_stack
            if spec.pour_nets and not layer_allows_tracks(board, contract, spec.layer_id, "")}


def dedicated_plane_nets(board, contract) -> set[str]:
    return set().union(*dedicated_plane_layers(board, contract).values())


class SourceSnapshotV2(ProtocolModel):
    source_layer_track_counts: dict[int, int] = {}
    source_layer_non_pour_nets: dict[int, list[str]] = {}
    preserved_feature_ids: list[str] = []
    preserved_feature_fingerprints: dict[str, str] = {}
    native_rules: NativeRuleInventory | None = None
    source_defects: list[dict] = []


class RunPolicyV2(ProtocolModel):
    placement_mode: Literal["fresh", "optimize"] = "optimize"
    routing_retention: Literal["replace_authorized", "preserve_existing", "local_repair"] = "replace_authorized"
    evidence_policy: Literal["use_source_evidence", "ignore_source_routing_evidence", "explicit_only"] = "use_source_evidence"


class ManufacturingProfileV2(ProtocolModel):
    profile_name: str
    enforcement_mode: Literal["fallback", "mandatory"] = "fallback"
    same_net_drill_clearance_mm: float | None = Field(default=None, ge=0)
    diff_net_drill_clearance_mm: float | None = Field(default=None, ge=0)
    hole_to_copper_clearance_mm: float | None = Field(default=None, ge=0)
    drill_to_edge_mm: float = Field(default=0, ge=0)
    copper_to_edge_mm: float = Field(default=0, ge=0)
    min_annular_ring_mm: float | None = Field(default=None, ge=0)
    min_solder_mask_bridge_mm: float | None = Field(default=None, ge=0)
    via_in_pad_policy: Literal["forbid", "authorized_only", "allow"] = "authorized_only"
    approved_via_structures: list[str] = []
    via_min_diameter_mm: float | None = Field(default=None, ge=0)
    via_max_diameter_mm: float | None = Field(default=None, ge=0)
    via_min_drill_mm: float | None = Field(default=None, ge=0)
    via_max_drill_mm: float | None = Field(default=None, ge=0)
    authorized_via_spans: list[list[int]] | None = None
    top_solder_expansion_mm: float | None = None
    bottom_solder_expansion_mm: float | None = None


class ResolvedRuleSet(ManufacturingProfileV2):
    fab_min_track_width_mm: float = Field(default=0.127, gt=0)
    # Primitive-specific routing floors. Keep distinct from blanket profile
    # rules, which also apply to existing fills and fixed primitives.
    native_contact_mm: float = Field(default=0, ge=0)
    native_track_mm: float = Field(default=0, ge=0)
    native_edge_mm: float = Field(default=0, ge=0)
    profile_name: str = "effective"
    hole_to_hole_plated_mm: float | None = None
    physical_drill_overlap_forbidden: Literal[True] = True
    manufacturing_status: Literal["resolved", "fallback_used", "unresolved"] = "resolved"
    unverified_rules: list[str] = []
    rule_conflicts: list[str] = []
    effective_rule_digest: str = ""


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def feature_fingerprint(item) -> str:
    """Exclude working-copy permissions, which can tighten under preserve_existing."""
    excluded = {"mutation_policy", "ownership", "bbox"}
    if getattr(item, "footprint", None):
        # The local polygon and its owner are protected, world coordinates follow placement.
        excluded.update(("outer_ring_mm", "holes_mm", "layer_ids"))
    else:
        excluded.add("footprint")
    return _digest(item.model_dump(mode="json", exclude=excluded))


def resolve_effective_rules(board, contract) -> ResolvedRuleSet:
    native = board.native_rules
    result = ResolvedRuleSet(fab_min_track_width_mm=min(0.127, board.default_track_width_mm))
    bounds = [f"via_{limit}_{quantity}_mm" for quantity in ("diameter", "drill") for limit in ("min", "max")]
    if native:
        result.native_contact_mm = native.native_contact_mm
        result.native_track_mm = native.native_track_mm
        result.native_edge_mm = native.native_edge_mm
        for name in ("hole_to_hole_plated", *bounds):
            rule = getattr(native, name)
            if rule.status == "unknown":
                result.unverified_rules.append(name)
            elif rule.status == "enforced":
                setattr(result, name if name in bounds else name + "_mm", rule.value)
        if native.safe_matrix_status != "resolved":
            result.unverified_rules.append("SAFE.unknown_layout")
        if native.solder_mask_status != "resolved":
            result.unverified_rules.append("SOLDER." + native.solder_mask_status)

    spans = board.authorized_via_spans
    allowed = None if spans is None else set(map(tuple, spans))
    if native:
        expressible = {tuple(board.active_copper_layers), *map(tuple, native.authorized_blind_spans.values())}
        allowed = expressible if allowed is None else allowed & expressible
    fallback_used = False
    policies, structures = [], None
    assigned = {name for name in bounds if getattr(result, name) is not None}
    profiles = [p for p in (contract.manufacturing, contract.named_fab_preset) if p]
    for profile in sorted(profiles, key=lambda p: p.enforcement_mode == "fallback"):
        fallback = profile.enforcement_mode == "fallback"
        for name in ManufacturingProfileV2.model_fields:
            if not name.endswith("_mm"):
                continue
            value, old = getattr(profile, name), getattr(result, name)
            if value is None or (value == 0 and name.endswith("_to_edge_mm")):
                continue
            if fallback and name in assigned:
                continue
            if old is not None:
                value = (min if "_max_" in name else max)(old, value)
            assigned.add(name)
            setattr(result, name, value)
            fallback_used |= fallback
        if profile.authorized_via_spans is not None and (not fallback or allowed is None):
            proposed = set(map(tuple, profile.authorized_via_spans))
            allowed = proposed if allowed is None else allowed & proposed
            fallback_used |= fallback
        if not fallback or not policies:
            policies.append(profile.via_in_pad_policy)
            approved = set(profile.approved_via_structures)
            structures = approved if structures is None else structures & approved
            fallback_used |= fallback and bool(approved or profile.via_in_pad_policy != "authorized_only")
    if policies:
        result.via_in_pad_policy = min(policies, key=("forbid", "authorized_only", "allow").index)
    result.approved_via_structures = sorted(structures or ())
    if allowed is not None:
        result.authorized_via_spans = [list(span) for span in sorted(allowed)]
        if not allowed:
            result.rule_conflicts.append("RULE_CONFLICT: authorized_via_spans")
    for quantity in ("diameter", "drill"):
        lower, upper = (getattr(result, f"via_{key}_{quantity}_mm") for key in ("min", "max"))
        if lower is not None and upper is not None and lower > upper:
            result.rule_conflicts.append(f"RULE_CONFLICT: via_{quantity}_mm")
    if result.via_min_drill_mm is not None and result.via_max_diameter_mm is not None:
        if result.via_min_drill_mm + 2 * (result.min_annular_ring_mm or 0) > result.via_max_diameter_mm:
            result.rule_conflicts.append("RULE_CONFLICT: annular_ring")
    if result.rule_conflicts or result.unverified_rules:
        result.manufacturing_status = "unresolved"
    elif fallback_used:
        result.manufacturing_status = "fallback_used"
    result.effective_rule_digest = _digest(result.model_dump(exclude={"effective_rule_digest"}))
    return result
