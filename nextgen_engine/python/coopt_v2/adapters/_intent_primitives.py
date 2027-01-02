"""Canonicalize and preflight the three placement intent primitives."""

import hashlib
import json
from collections import Counter
from math import ceil, hypot

from shapely.geometry import Polygon, box

from ..eval.auditor import _outline
from ..protocol import (
    Assembly3DCheck, BoardIRv2, ComponentKeepoutV2, Contractv2, CopperPourIntent, CurrentLoop,
    ElectricalPath, GroundDomain, HeightRegion, ImpedanceTarget, IntentPrimitive, IntentReceipt,
    LayerOperationPolicyV2, LoopEndpoint, NeckDownPolicyV2, NetClassV2, PowerBranch,
    RegionConstraint, ReturnReference, ShieldBoundary, SidePolicy, SpatialRelation,
    SymmetryArray, TestAccess, ThermalRelation, ViaPattern, WidthProfileV2,
)
from ..waivers import bottom_exemptions
from ._intent_rules import check_routing

_SIDE_POLICY_CAP = 15


def _board_nets(board: BoardIRv2) -> set[str]:
    return ({n.name for n in board.nets} | {p.net for c in board.components for p in c.pads}) - {""}


def _is_tht_component(comp) -> bool:
    return any(p.is_through_hole or p.hole_mm > 0 or p.layer_id == 11 for p in comp.pads)


def _is_fixed_component(comp, contract, refs) -> bool:
    if comp.locked:
        return True
    cid = comp.id
    for lock in contract.spatial_locks:
        if lock.lock_type == "fixed" and refs.get(lock.comp_ref, lock.comp_ref) in (cid, refs.get(cid)):
            return True
    for pol in contract.mobility_policies:
        if pol.mode == "fixed" and refs.get(pol.comp_ref, pol.comp_ref) in (cid, refs.get(cid)):
            return True
    return False


def canonical_refs(board: BoardIRv2) -> dict[str, str]:
    """Prefer designators when unambiguous. Component IDs take lookup precedence."""
    names = Counter(c.designator for c in board.components)
    refs = {c.id: c.id for c in board.components}
    for c in board.components:
        if c.designator and names[c.designator] == 1 and c.designator not in refs:
            refs[c.id] = refs[c.designator] = c.designator
    return refs


def _canonical(board, contract, primitive):
    refs = canonical_refs(board)
    packs = {g.pack_id: g.members for g in contract.module_groups}

    def resolve(ref):
        if not ref or ref not in refs:
            raise ValueError(f"Unknown or ambiguous component {ref!r}")
        return refs[ref]

    def expand(values):
        return list(dict.fromkeys(resolve(member) for ref in values for member in packs.get(ref, [ref])))

    p = primitive.model_copy(deep=True)
    if isinstance(p, SpatialRelation):
        p.subject_refs = expand(p.subject_refs)
        p.object_refs = expand(p.object_refs)
        key = (p.relation, sorted(p.subject_refs), sorted(p.object_refs), p.axis)
    elif isinstance(p, SymmetryArray):
        p.members = [resolve(ref) for ref in p.members]
        p.sensitive_offsets_mm = {resolve(ref): offset for ref, offset in p.sensitive_offsets_mm.items()}
        if len(p.sensitive_offsets_mm) != len(primitive.sensitive_offsets_mm):
            raise ValueError("Duplicate references in sensitive_offsets_mm")
        p.member_weights = {resolve(ref): weight for ref, weight in p.member_weights.items()}
        if len(p.member_weights) != len(primitive.member_weights):
            raise ValueError("Duplicate references in member_weights")
        p.group_assignments = {resolve(ref): grp for ref, grp in p.group_assignments.items()}
        if len(p.group_assignments) != len(primitive.group_assignments):
            raise ValueError("Duplicate references in group_assignments")
        key = (
            p.pattern, sorted(p.members), p.axis,
            sorted(p.group_assignments.items()), sorted(p.member_weights.items()),
        )
    elif isinstance(p, RegionConstraint):
        if p.owner_ref:
            p.owner_ref = resolve(p.owner_ref)
        p.target_refs = list(dict.fromkeys(map(resolve, p.target_refs)))
        p.except_refs = list(dict.fromkeys(map(resolve, p.except_refs)))
        key = (p.mode, p.scope, p.owner_ref, sorted(p.target_refs), sorted(p.layer_ids),
               sorted(p.prohibit_types), p.bbox.bounds if p.bbox else None, p.polygon_mm)
    elif isinstance(p, CurrentLoop):
        p.endpoints = [
            LoopEndpoint(comp_ref=resolve(ep.comp_ref), pin=ep.pin, net=ep.net)
            for ep in p.endpoints
        ]
        key = (p.kind, [(e.comp_ref, e.pin, e.net) for e in p.endpoints])
    elif isinstance(p, ElectricalPath):
        p.stages = [resolve(ref) for ref in p.stages]
        p.nets = list(dict.fromkeys(p.nets))
        key = (p.kind, p.stages, p.axis, sorted(p.nets))
    elif isinstance(p, PowerBranch):
        p.source_ref = resolve(p.source_ref)
        p.sink_refs = list(dict.fromkeys(map(resolve, p.sink_refs)))
        key = (p.kind, p.source_ref, sorted(p.sink_refs), p.net)
    elif isinstance(p, ReturnReference):
        p.signal_nets = list(dict.fromkeys(p.signal_nets))
        p.reference_layer_ids = list(dict.fromkeys(p.reference_layer_ids))
        key = (p.kind, sorted(p.signal_nets), p.reference_net, sorted(p.reference_layer_ids))
    elif isinstance(p, CopperPourIntent):
        p.layer_ids = list(dict.fromkeys(p.layer_ids))
        key = (p.kind, p.net, sorted(p.layer_ids), p.purpose, p.bbox.bounds if p.bbox else None, p.polygon_mm)
    elif isinstance(p, ViaPattern):
        p.target_refs = list(dict.fromkeys(map(resolve, p.target_refs)))
        p.layer_ids = list(dict.fromkeys(p.layer_ids))
        key = (p.kind, p.pattern, p.net, sorted(p.target_refs), p.bbox.bounds if p.bbox else None, p.polygon_mm)
    elif isinstance(p, ShieldBoundary):
        p.owner_refs = list(dict.fromkeys(map(resolve, p.owner_refs)))
        p.layer_ids = list(dict.fromkeys(p.layer_ids))
        key = (p.kind, sorted(p.owner_refs), p.ground_net, p.bbox.bounds if p.bbox else None, p.polygon_mm)
    elif isinstance(p, GroundDomain):
        p.member_refs = list(dict.fromkeys(map(resolve, p.member_refs)))
        if p.tie_ref:
            p.tie_ref = resolve(p.tie_ref)
        p.isolated_from_domains = list(dict.fromkeys(p.isolated_from_domains))
        key = (p.kind, p.domain_name, p.ground_net, sorted(p.member_refs))
    elif isinstance(p, ThermalRelation):
        p.heat_source_refs = list(dict.fromkeys(map(resolve, p.heat_source_refs)))
        p.sensitive_refs = list(dict.fromkeys(map(resolve, p.sensitive_refs)))
        key = (p.kind, p.mode, sorted(p.heat_source_refs), sorted(p.sensitive_refs))
    elif isinstance(p, HeightRegion):
        p.except_refs = list(dict.fromkeys(map(resolve, p.except_refs)))
        p.component_heights_mm = {resolve(k): v for k, v in p.component_heights_mm.items()}
        if len(p.component_heights_mm) != len(primitive.component_heights_mm):
            raise ValueError("Duplicate references in component_heights_mm")
        key = (p.kind, p.layer, p.bbox.bounds if p.bbox else None, p.polygon_mm)
    elif isinstance(p, SidePolicy):
        p.comp_refs = list(dict.fromkeys(map(resolve, p.comp_refs)))
        p.allowed_layers = list(dict.fromkeys(p.allowed_layers))
        p.require_same_side_with = list(dict.fromkeys(map(resolve, p.require_same_side_with)))
        key = (p.kind, sorted(p.comp_refs), sorted(p.allowed_layers))
    elif isinstance(p, ImpedanceTarget):
        p.layer_ids = list(dict.fromkeys(p.layer_ids))
        key = (p.kind, p.mode, p.net, p.diff_pair_name, p.positive_net, p.negative_net, sorted(p.layer_ids))
    elif isinstance(p, TestAccess):
        p.target_nets = list(dict.fromkeys(p.target_nets))
        if p.debug_connector_ref:
            p.debug_connector_ref = resolve(p.debug_connector_ref)
        key = (p.kind, p.fixture_type, p.probe_side, sorted(p.target_nets), p.debug_connector_ref)
    elif isinstance(p, Assembly3DCheck):
        p.target_refs = list(dict.fromkeys(map(resolve, p.target_refs)))
        p.except_refs = list(dict.fromkeys(map(resolve, p.except_refs)))
        p.component_models = [
            m.model_copy(update={"comp_ref": resolve(m.comp_ref)})
            for m in p.component_models
        ]
        key = (
            p.kind, sorted(p.target_refs), sorted(p.except_refs),
            sorted(o.obstacle_id for o in p.obstacles),
        )
    else:
        raise ValueError(f"Unsupported intent primitive kind: {getattr(p, 'kind', type(p).__name__)}")
    if not p.intent_id:
        payload = json.dumps(key, separators=(",", ":")).encode()
        p.intent_id = f"{p.kind}:{hashlib.sha256(payload).hexdigest()[:20]}"
    return p


def primitive_id(board: BoardIRv2, contract: Contractv2, primitive: IntentPrimitive) -> str:
    return primitive.intent_id or _canonical(board, contract, primitive).intent_id


def _check_bbox(bbox):
    if bbox and (bbox.min_x_mm >= bbox.max_x_mm or bbox.min_y_mm >= bbox.max_y_mm):
        raise ValueError("Expected a nonempty bounding box with ordered bounds")


def _check_relation(board, contract, p):
    if not p.subject_refs:
        raise ValueError("subject_refs expanded to an empty group")
    if p.relation == "between" and len(p.object_refs) < 2:
        raise ValueError("between requires at least two object_refs")
    if p.relation == "ordered_path" and len(p.subject_refs) < 2:
        raise ValueError("ordered_path requires at least two subject_refs")
    if p.relation in {"side_of", "face_towards", "near", "separate"} and not p.object_refs:
        raise ValueError(f"{p.relation} requires object_refs")
    if p.relation in {"inside", "outside"} and not p.region_bbox:
        raise ValueError(f"{p.relation} requires region_bbox")
    _check_bbox(p.region_bbox)
    if p.relation == "inside":
        outline, cutouts = _outline(board)
        if outline is not None and not outline.difference(cutouts).covers(box(*p.region_bbox.bounds)):
            raise ValueError("H0_RULE_CONFLICT: inside region_bbox outside board outline")
    if p.min_dist_mm is not None and board.board_outline_bbox:
        x0, y0, x1, y1 = board.board_outline_bbox.bounds
        if p.min_dist_mm > hypot(x1 - x0, y1 - y0):
            raise ValueError("H0_RULE_CONFLICT: min_dist_mm exceeds board diagonal")
    if p.relation not in {"near", "separate"}:
        return
    subjects, objects = set(p.subject_refs), set(p.object_refs)
    for other in contract.spatial_relations:
        if other.intent_id == p.intent_id or other.metric != p.metric:
            continue
        if {other.relation, p.relation} != {"near", "separate"}:
            continue
        near, separate = (p, other) if p.relation == "near" else (other, p)
        if (near.max_dist_mm is None or separate.min_dist_mm is None
                or near.max_dist_mm >= separate.min_dist_mm):
            continue
        # Loaded contracts can still use pack names or component IDs. Compare
        # both directions without constructing the Cartesian product.
        other = _canonical(board, contract, other)
        left, right = other.subject_refs, other.object_refs
        forward = subjects.intersection(left) and objects.intersection(right)
        reverse = subjects.intersection(right) and objects.intersection(left)
        if p.metric.startswith("pad_to_pad"):
            if p.net != other.net:
                continue
            pins = (p.subject_pin, p.object_pin)
            forward = forward and pins == (other.subject_pin, other.object_pin)
            reverse = reverse and pins == (other.object_pin, other.subject_pin)
        if forward or reverse:
            raise ValueError(f"Contradictory near/separate bounds conflict with {other.intent_id}")


def _check_array(board, p):
    if len(set(p.members)) != len(p.members):
        raise ValueError("Array members must be distinct components")
    if not p.sensitive_offsets_mm.keys() <= set(p.members):
        raise ValueError("sensitive_offsets_mm must reference array members")
    if not p.member_weights.keys() <= set(p.members):
        raise ValueError("member_weights must reference array members")
    if not p.group_assignments.keys() <= set(p.members):
        raise ValueError("group_assignments must reference array members")
    is_hetero_centroid = p.pattern == "common_centroid" and bool(p.group_assignments)
    if is_hetero_centroid:
        for axis in ("x", "y"):
            fixed = getattr(p, f"pitch_{axis}_mm")
            low = getattr(p, f"min_pitch_{axis}_mm")
            high = getattr(p, f"max_pitch_{axis}_mm")
            if fixed and ((low and fixed < low) or (high and fixed > high)):
                raise ValueError(f"pitch_{axis}_mm outside requested pitch bounds")
        return
    p.cols = p.cols or ceil(len(p.members) / p.rows)
    if p.rows * p.cols < len(p.members):
        raise ValueError("Insufficient rows * cols for array members")
    if p.layout_slots and len(set(p.layout_slots)) != len(p.members):
        raise ValueError("Array members need distinct layout_slots")
    refs = canonical_refs(board)
    members = set(p.members)
    boxes = [c.courtyard_bbox for c in board.components if refs[c.id] in members]
    width = max(b.max_x_mm - b.min_x_mm for b in boxes)
    height = max(b.max_y_mm - b.min_y_mm for b in boxes)
    for axis, count, extent in (("x", p.cols, width), ("y", p.rows, height)):
        fixed = getattr(p, f"pitch_{axis}_mm")
        low = getattr(p, f"min_pitch_{axis}_mm")
        high = getattr(p, f"max_pitch_{axis}_mm")
        if fixed and ((low and fixed < low) or (high and fixed > high)):
            raise ValueError(f"pitch_{axis}_mm outside requested pitch bounds")
        ceiling = fixed or high
        if count > 1 and ceiling is not None and ceiling + 1e-9 < extent:
            raise ValueError(f"H0_RULE_CONFLICT: pitch_{axis}_mm smaller than member courtyard")


def _region_keepout(board, p: RegionConstraint) -> ComponentKeepoutV2 | None:
    if not set(p.layer_ids) <= {12, *board.active_copper_layers}:
        raise ValueError(f"Invalid region layer_ids: {p.layer_ids}")
    if not set(p.prohibit_types) <= {"COMPONENT", "COPPER", "VIA", "TRACK", "POUR"}:
        raise ValueError(f"Invalid region prohibit_types: {p.prohibit_types}")
    _check_bbox(p.bbox)
    if p.polygon_mm and (len(p.polygon_mm) < 3 or not Polygon(p.polygon_mm).is_valid):
        raise ValueError("Invalid region polygon_mm")
    if p.scope != "component_bound" or p.mode != "keepout":
        return None
    exceptions = list(dict.fromkeys([p.owner_ref, *p.except_refs]))
    if p.target_refs and "COMPONENT" in p.prohibit_types:
        # Legacy component keepouts express scope only via exemptions.
        exceptions.extend(sorted(set(canonical_refs(board).values()) - set(p.target_refs) - set(exceptions)))
    return ComponentKeepoutV2(
        intent_id=p.intent_id, strength=p.strength, relax_policy=p.relax_policy,
        comp_ref=p.owner_ref, except_refs=exceptions, layer_ids=p.layer_ids,
        prohibit_types=p.prohibit_types, margin_mm=p.margin_mm, reason=p.rationale,
    )


def _check_polygon(polygon_mm, name="polygon_mm"):
    if polygon_mm and (len(polygon_mm) < 3 or not Polygon(polygon_mm).is_valid):
        raise ValueError(f"Invalid {name}")


def _check_nets(board, nets, label="nets"):
    known = _board_nets(board)
    unknown = sorted(set(nets) - known)
    if unknown:
        raise ValueError(f"Unknown {label}: {unknown}")


def _check_layers(board, layer_ids, *, allow_all=True):
    allowed = ({12} if allow_all else set()) | set(board.active_copper_layers)
    bad = sorted(set(layer_ids) - allowed)
    if bad:
        raise ValueError(f"Invalid layer_ids: {bad}")


def _lower_power_branch(board, contract, p: PowerBranch):
    _check_nets(board, [p.net], "net")
    width = p.trunk_width_mm or p.branch_width_mm
    if width is None and p.neck_down_width_mm is None:
        return None
    if width is None:
        width = max(board.default_track_width_mm, p.neck_down_width_mm)
    profile = None
    if p.neck_down_width_mm is not None:
        if p.neck_down_width_mm > width:
            raise ValueError("H0_RULE_CONFLICT: neck_down_width_mm exceeds nominal power width")
        profile = WidthProfileV2(
            nominal_width_mm=width,
            neck_down=NeckDownPolicyV2(
                min_width_mm=p.neck_down_width_mm,
                max_length_mm=p.max_neck_length_mm or 1.0,
                provenance=f"intent:{p.intent_id}",
            ),
            provenance=f"intent:{p.intent_id}",
        )
    nc = NetClassV2(
        intent_id=p.intent_id,
        strength=p.strength,
        relax_policy=p.relax_policy,
        name=f"power_branch:{p.intent_id}",
        nets=[p.net],
        width_mm=width,
        clearance_mm=board.default_clearance_mm,
        via_drill_mm=board.default_via_drill_mm,
        via_diameter_mm=board.default_via_diameter_mm,
        independent_branches=True,
        width_profile=profile,
        provenance=f"intent:{p.intent_id}",
    )
    check_routing(board, contract, nc)
    return nc


def _lower_return_reference(board, p: ReturnReference) -> list[LayerOperationPolicyV2]:
    _check_nets(board, [*p.signal_nets, p.reference_net], "nets")
    if p.reference_layer_ids:
        _check_layers(board, p.reference_layer_ids, allow_all=False)
    if not p.reserve_corridor or not p.reference_layer_ids:
        return []
    perm = "forbid" if p.strength.startswith("H") else "prefer_avoid"
    return [
        LayerOperationPolicyV2(
            layer_id=lid,
            net_filter=list(p.signal_nets),
            reserve_reference_corridor=perm,
            provenance=f"intent:{p.intent_id}",
        )
        for lid in p.reference_layer_ids
    ]


def _check_side_policy(board, contract, p: SidePolicy, refs):
    if not p.allowed_layers:
        raise ValueError("SidePolicy requires non-empty allowed_layers")
    if p.prefer_layer not in p.allowed_layers:
        raise ValueError("SidePolicy prefer_layer must be in allowed_layers")
    if len(p.comp_refs) > _SIDE_POLICY_CAP:
        raise ValueError(f"H0_RULE_CONFLICT: SidePolicy dynamic double-sided cap is {_SIDE_POLICY_CAP} components")
    dynamic = {"TOP", "BOTTOM"} <= set(p.allowed_layers)
    if dynamic:
        total = set(p.comp_refs)
        for other in contract.side_policies:
            if other.intent_id != p.intent_id and {"TOP", "BOTTOM"} <= set(other.allowed_layers):
                total.update(refs.get(r, r) for r in other.comp_refs)
        if len(total) > _SIDE_POLICY_CAP:
            raise ValueError(f"H0_RULE_CONFLICT: SidePolicy dynamic double-sided cap is {_SIDE_POLICY_CAP} components")
    if "BOTTOM" in p.allowed_layers and contract.layer_policy.policy == "top_only":
        exempt = bottom_exemptions(board, contract, refs)
        if not all(refs.get(r, r) in exempt for r in p.comp_refs):
            raise ValueError("H0_RULE_CONFLICT: SidePolicy allows BOTTOM under top_only layer_policy without waiver")
    parts = {refs[c.id]: c for c in board.components}
    for ref in p.comp_refs:
        comp = parts[ref]
        if _is_tht_component(comp):
            raise ValueError(f"H0_RULE_CONFLICT: SidePolicy cannot include THT component {ref}")
        if _is_fixed_component(comp, contract, refs):
            raise ValueError(f"H0_RULE_CONFLICT: SidePolicy cannot include fixed/locked component {ref}")


def compile_primitive(board: BoardIRv2, contract: Contractv2, primitive: IntentPrimitive) -> IntentReceipt:
    """Validate before replacing an intent and any derived records in the working copy."""
    p = _canonical(board, contract, primitive)
    refs_map = canonical_refs(board)
    consumers = ["hierarchical_seed", "cpsat_placer", "independent_auditor"]
    assumptions = []
    warnings = []
    keepout = None
    net_class = None
    layer_policies: list[LayerOperationPolicyV2] = []
    if isinstance(p, SpatialRelation):
        _check_relation(board, contract, p)
        refs = p.subject_refs + p.object_refs
        if p.metric in {"euclidean_center", "pad_to_pad_euclidean"}:
            assumptions.append("cpsat_linear_l1_linf_proxy_exact_auditor_check")
    elif isinstance(p, SymmetryArray):
        _check_array(board, p)
        refs = p.members
    elif isinstance(p, RegionConstraint):
        keepout = _region_keepout(board, p)
        refs = ([p.owner_ref] if p.owner_ref else []) + p.target_refs + p.except_refs
        if set(p.prohibit_types) - {"COMPONENT"}:
            consumers.append("rust_router")
    elif isinstance(p, CurrentLoop):
        parts = {refs_map[c.id]: c for c in board.components}
        nets = []
        refs = []
        for ep in p.endpoints:
            refs.append(ep.comp_ref)
            if ep.net:
                nets.append(ep.net)
            comp = parts[ep.comp_ref]
            if ep.pin:
                matching = [pad for pad in comp.pads if pad.pad_number == ep.pin or pad.pad_id == ep.pin]
                if not matching:
                    raise ValueError(f"Unknown pin {ep.comp_ref}.{ep.pin}")
                if ep.net and not any(pad.net == ep.net for pad in matching):
                    raise ValueError(f"Pin {ep.comp_ref}.{ep.pin} is not on net {ep.net!r}")
        if nets:
            _check_nets(board, nets, "nets")
        consumers = ["hierarchical_seed", "cpsat_placer", "rust_router", "independent_auditor"]
        assumptions.append("cpsat_linear_l1_span_no_quadratic_area")
    elif isinstance(p, ElectricalPath):
        if p.nets:
            _check_nets(board, p.nets, "nets")
        refs = p.stages
    elif isinstance(p, PowerBranch):
        net_class = _lower_power_branch(board, contract, p)
        refs = [p.source_ref, *p.sink_refs]
        consumers = ["rust_router", "independent_auditor"]
    elif isinstance(p, ReturnReference):
        layer_policies = _lower_return_reference(board, p)
        refs = []
        consumers = ["channel_graph", "stitching", "independent_auditor"]
    elif isinstance(p, CopperPourIntent):
        _check_nets(board, [p.net], "net")
        _check_layers(board, p.layer_ids)
        _check_bbox(p.bbox)
        _check_polygon(p.polygon_mm)
        refs = []
        consumers = ["repour", "independent_auditor"]
    elif isinstance(p, ViaPattern):
        _check_nets(board, [p.net], "net")
        if p.layer_ids:
            _check_layers(board, p.layer_ids)
        _check_bbox(p.bbox)
        _check_polygon(p.polygon_mm)
        refs = p.target_refs
        consumers = ["stitching", "independent_auditor"]
    elif isinstance(p, ShieldBoundary):
        _check_nets(board, [p.ground_net], "ground_net")
        if p.layer_ids:
            _check_layers(board, p.layer_ids)
        _check_bbox(p.bbox)
        _check_polygon(p.polygon_mm)
        if not p.owner_refs and p.bbox is None and len(p.polygon_mm) < 3:
            raise ValueError("ShieldBoundary requires owner_refs, bbox, or at least three polygon_mm vertices")
        refs = p.owner_refs
        consumers = ["stitching", "independent_auditor"]
    elif isinstance(p, GroundDomain):
        _check_nets(board, [p.ground_net], "ground_net")
        _check_bbox(p.bbox)
        refs = list(p.member_refs) + ([p.tie_ref] if p.tie_ref else [])
        consumers = ["hierarchical_seed", "cpsat_placer", "independent_auditor"]
    elif isinstance(p, ThermalRelation):
        if p.thermal_net:
            _check_nets(board, [p.thermal_net], "thermal_net")
        _check_bbox(p.thermal_zone_bbox)
        refs = p.heat_source_refs + p.sensitive_refs
        consumers = ["hierarchical_seed", "cpsat_placer", "independent_auditor"]
        if p.min_thermal_vias:
            consumers.append("stitching")
        assumptions.append("geometry_only_not_p2_thermal_physics")
    elif isinstance(p, HeightRegion):
        _check_bbox(p.bbox)
        _check_polygon(p.polygon_mm)
        if p.bbox is None and len(p.polygon_mm) < 3:
            raise ValueError("HeightRegion requires bbox or at least three polygon_mm vertices")
        if any(v < 0 for v in p.component_heights_mm.values()):
            raise ValueError("component_heights_mm values must be non-negative")
        refs = list(dict.fromkeys([*p.except_refs, *p.component_heights_mm.keys()]))
        consumers = ["hierarchical_seed", "cpsat_placer", "independent_auditor"]
    elif isinstance(p, SidePolicy):
        _check_side_policy(board, contract, p, refs_map)
        refs = list(dict.fromkeys([*p.comp_refs, *p.require_same_side_with]))
        consumers = ["cpsat_placer", "independent_auditor"]
    elif isinstance(p, ImpedanceTarget):
        if p.mode == "single_ended":
            _check_nets(board, [p.net], "net")
        else:
            pair_nets = []
            if p.positive_net and p.negative_net:
                pair_nets = [p.positive_net, p.negative_net]
                _check_nets(board, pair_nets, "diff_pair nets")
            if p.diff_pair_name:
                known_pairs = {dp.name for dp in contract.diff_pairs} | {dp.name for dp in board.diff_pairs}
                if p.diff_pair_name not in known_pairs and not pair_nets:
                    raise ValueError(f"Unknown diff_pair_name: {p.diff_pair_name!r}")
        if p.layer_ids:
            _check_layers(board, p.layer_ids, allow_all=False)
        from ..plugins.impedance import extract_confirmed_stackup

        stackup, _ = extract_confirmed_stackup(board, contract.confirmed_stackup)
        if stackup is None:
            warnings.append("requires_confirmed_stackup_for_physics_audit")
            assumptions.append("requires_confirmed_stackup_for_physics_audit")
        refs = []
        consumers = ["physics_plugins", "independent_auditor"]
    elif isinstance(p, TestAccess):
        if p.target_nets:
            _check_nets(board, p.target_nets, "target_nets")
        refs = [p.debug_connector_ref] if p.debug_connector_ref else []
        consumers = ["independent_auditor"]
    elif isinstance(p, Assembly3DCheck):
        refs = list(dict.fromkeys([
            *p.target_refs, *p.except_refs, *(m.comp_ref for m in p.component_models),
        ]))
        consumers = ["physics_plugins", "independent_auditor"]
    else:
        raise ValueError(f"Unsupported intent primitive kind: {getattr(p, 'kind', type(p).__name__)}")

    targets = ["intents"]
    index = next((i for i, item in enumerate(contract.intents) if item.intent_id == p.intent_id), None)
    if index is None:
        contract.intents.append(p)
    else:
        old = contract.intents[index]
        if isinstance(old, RegionConstraint):
            contract.component_keepouts = [k for k in contract.component_keepouts if k.intent_id != p.intent_id]
        elif isinstance(old, PowerBranch):
            contract.net_classes = [nc for nc in contract.net_classes if nc.intent_id != p.intent_id]
        elif isinstance(old, ReturnReference):
            prov = f"intent:{p.intent_id}"
            contract.layer_policies = [lp for lp in contract.layer_policies if lp.provenance != prov]
        contract.intents[index] = p
    if keepout:
        contract.component_keepouts.append(keepout)
        targets.append("component_keepouts")
    if net_class:
        contract.net_classes = [nc for nc in contract.net_classes if nc.intent_id != p.intent_id]
        contract.net_classes.append(net_class)
        targets.append("net_classes")
    if layer_policies:
        prov = f"intent:{p.intent_id}"
        contract.layer_policies = [lp for lp in contract.layer_policies if lp.provenance != prov]
        contract.layer_policies.extend(layer_policies)
        targets.append("layer_policies")
    return IntentReceipt(
        intent_id=p.intent_id, kind=p.kind, status="COMPILED", strength=p.strength,
        resolved_refs=list(dict.fromkeys(refs)), compiled_targets=targets,
        consumers=consumers, assumptions=assumptions, warnings=warnings,
    )
