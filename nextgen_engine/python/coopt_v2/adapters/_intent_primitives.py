"""Canonicalize and preflight the three placement intent primitives."""

import hashlib
import json
from collections import Counter
from math import ceil, hypot

from shapely.geometry import Polygon, box

from ..eval.auditor import _outline
from ..protocol import (
    BoardIRv2, ComponentKeepoutV2, Contractv2, IntentPrimitive, IntentReceipt,
    RegionConstraint, SpatialRelation, SymmetryArray,
)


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
        key = (p.pattern, sorted(p.members), p.axis)
    else:
        if p.owner_ref:
            p.owner_ref = resolve(p.owner_ref)
        p.target_refs = list(dict.fromkeys(map(resolve, p.target_refs)))
        p.except_refs = list(dict.fromkeys(map(resolve, p.except_refs)))
        key = (p.mode, p.scope, p.owner_ref, sorted(p.target_refs), sorted(p.layer_ids),
               sorted(p.prohibit_types), p.bbox.bounds if p.bbox else None, p.polygon_mm)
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


def compile_primitive(board: BoardIRv2, contract: Contractv2, primitive: IntentPrimitive) -> IntentReceipt:
    """Validate before replacing an intent and any derived keepout in the working copy."""
    p = _canonical(board, contract, primitive)
    consumers = ["hierarchical_seed", "cpsat_placer", "independent_auditor"]
    assumptions = []
    keepout = None
    if isinstance(p, SpatialRelation):
        _check_relation(board, contract, p)
        refs = p.subject_refs + p.object_refs
        if p.metric in {"euclidean_center", "pad_to_pad_euclidean"}:
            assumptions.append("cpsat_linear_l1_linf_proxy_exact_auditor_check")
    elif isinstance(p, SymmetryArray):
        _check_array(board, p)
        refs = p.members
    else:
        keepout = _region_keepout(board, p)
        refs = ([p.owner_ref] if p.owner_ref else []) + p.target_refs + p.except_refs
        if set(p.prohibit_types) - {"COMPONENT"}:
            consumers.append("rust_router")

    targets = ["intents"]
    index = next((i for i, item in enumerate(contract.intents) if item.intent_id == p.intent_id), None)
    if index is None:
        contract.intents.append(p)
    else:
        if isinstance(contract.intents[index], RegionConstraint):
            contract.component_keepouts = [k for k in contract.component_keepouts if k.intent_id != p.intent_id]
        contract.intents[index] = p
    if keepout:
        contract.component_keepouts.append(keepout)
        targets.append("component_keepouts")
    return IntentReceipt(
        intent_id=p.intent_id, kind=p.kind, status="COMPILED", strength=p.strength,
        resolved_refs=list(dict.fromkeys(refs)), compiled_targets=targets,
        consumers=consumers, assumptions=assumptions,
    )
