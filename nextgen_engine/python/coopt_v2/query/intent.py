"""Static checks before the upstream compiler can clamp or ignore a suggestion."""
from copy import deepcopy
from types import SimpleNamespace

from shapely.geometry import Point

from cpco.pack.clustering import is_ground_net

from ..adapters.intent_compiler import compile_intent_patch
from ..eval.auditor import _outline
from ..protocol import IntentPatch, SpatialLockV2
from ..protocol.rules import resolve_effective_rules
from ..waivers import waiver_allowed

_PRIMITIVES = {
    "spatial_relations": "spatial_relation",
    "symmetry_arrays": "symmetry_array",
    "region_constraints": "region_constraint",
    "current_loops": "current_loop",
    "electrical_paths": "electrical_path",
    "power_branches": "power_branch",
    "return_references": "return_reference",
    "copper_pour_intents": "copper_pour_intent",
    "via_patterns": "via_pattern",
    "shield_boundaries": "shield_boundary",
    "ground_domains": "ground_domain",
    "thermal_relations": "thermal_relation",
    "height_regions": "height_region",
    "side_policies": "side_policy",
    "impedance_targets": "impedance_target",
    "test_accesses": "test_access",
    "assembly_3d_checks": "assembly_3d",
}
_FUTURE: dict[str, str] = {}
_LISTS = {"anchor_hints", "component_keepouts", "spatial_locks", "module_groups", "net_classes",
          "net_class_neck_down", "zone_hints", "diff_pairs"}
_MAPS = {"layer_policy", "decoupling_max_dist_mm", "decoupling_targets", "diff_pair_max_vias", "confirmed_stackup"}


def _check_waivers(contract, requests, errors):
    sources = [contract.layer_policy, *contract.module_groups, *contract.net_classes,
               *contract.diff_pairs, *contract.decoupling, *contract.spatial_locks]
    for request in requests if isinstance(requests, list) else [requests]:
        if not isinstance(request, dict):
            errors.append("Invalid waiver")
            continue
        refs = request.get("target_refs", [])
        targets = {request.get(k) for k in ("intent_id", "constraint_id", "target_ref", "target_id")}
        targets.update(refs if isinstance(refs, list) else [refs])
        targets -= {None, ""}
        matches = [s for s in sources if targets.intersection(
            getattr(s, k, None) for k in ("intent_id", "name", "pack_id", "cap_ref", "comp_ref"))]
        if request.get("strength") in ("H0", "H1"):
            matches.append(SimpleNamespace(strength=request["strength"]))
        for item in matches:
            if not waiver_allowed(item, request.get("waived_rule", ""), request.get("parameters")):
                errors.append(f"{item.strength}_RULE_CONFLICT: waiver denied")


def _check_bindings(parts, bindings, contract, nets, errors, ambiguities):
    for ref, binding in bindings.items():
        spec = binding if isinstance(binding, dict) else {"target_ic": binding}
        target = spec.get("target_ic")
        if ref not in parts or target not in parts:
            errors.append(f"Unknown component: {ref} -> {target}")
            continue
        if "power_net" in spec and spec["power_net"] not in nets:
            errors.append(f"Unknown net: {spec['power_net']}")
        cap = parts[ref]
        rails = {p.net for p in cap.pads if p.net and not is_ground_net(p.net)}
        bound = {d.power_net for d in contract.decoupling if d.cap_ref in (cap.id, cap.designator) and d.power_net}
        if bound:
            rails &= bound
        pin = spec.get("target_pin")
        pads = [p for p in parts[target].pads if p.net in rails
                and (pin is None or p.pad_number == pin)
                and ("power_net" not in spec or p.net == spec["power_net"])]
        if not pads:
            errors.append(f"Unresolved target_pin: {ref} -> {target}.{pin}")
        elif len(pads) > 1:
            ambiguities.append(f"Ambiguous target_pin: {target} has pads {sorted(p.pad_number for p in pads)}")


def _check_item(key, item, parts, nets, outline, cutouts, rules, errors):
    if key == "net_class_neck_down" and isinstance(item, str):
        return
    if not isinstance(item, dict):
        raise ValueError(f"Expected object in {key}")
    if key == "spatial_locks":
        if item.get("lock_type") == "forbid_zone" and not item.get("comp_ref"):
            SpatialLockV2.model_validate(item | {"comp_ref": ""}, strict=True)
            return
        SpatialLockV2.model_validate(item, strict=True)
    for field in ("comp_ref", "anchor_ref", "target_ic", "cap_ref"):
        if field in item and item[field] not in parts:
            errors.append(f"Unknown component: {item[field]}")
    for field in ("members", "flow_chain", "core_locked_members"):
        if field in item and not isinstance(item[field], list):
            raise ValueError(f"Expected list of references for {field}")
        for ref in item.get(field, []):
            if ref not in parts:
                errors.append(f"Unknown component: {ref}")
    for net in [*item.get("nets", []), *(item[k] for k in ("positive_net", "negative_net", "net") if k in item)]:
        if net not in nets:
            errors.append(f"Unknown net: {net}")
    if key == "anchor_hints":
        if not all(type(item[k]) in (float, int) for k in ("x_mm", "y_mm")):
            raise ValueError("Expected numeric anchor coordinates")
        point = Point(item["x_mm"], item["y_mm"])
        if outline is None or not outline.covers(point) or cutouts.intersects(point):
            errors.append(f"Anchor outside board outline: {item.get('comp_ref')}")
    if key in {"net_classes", "diff_pairs", "net_class_neck_down"}:
        if key == "net_classes" and isinstance(item.get("neck_down"), dict):
            _check_item("net_class_neck_down", item["neck_down"], parts, nets, outline, cutouts, rules, errors)
        for field, floor in (("width_mm", rules.fab_min_track_width_mm),
                             ("min_width_mm", rules.fab_min_track_width_mm),
                             ("clearance_mm", rules.native_track_mm), ("gap_mm", rules.native_track_mm)):
            if field in item and item[field] < floor:
                errors.append(f"H0_RULE_CONFLICT: {field}={item[field]} below {floor}")


def compile_draft(session, draft):
    """Check uncoerced inputs before compiling the private preview used by Q05 and Q06."""

    board = session.board.model_copy(deep=True)
    contract = session.contract.model_copy(deep=True)
    rules = resolve_effective_rules(board, contract)
    parts = {ref: c for c in board.components for ref in (c.id, c.designator) if ref}
    nets = {n.name for n in board.nets} | {p.net for c in board.components for p in c.pads if p.net}
    outline, cutouts = _outline(board)
    unsupported = [{"key": k, "status": "UNSUPPORTED", "phase": _FUTURE[k]}
                   for k in sorted(draft.keys() & _FUTURE.keys())]
    unknown = sorted(draft.keys() - IntentPatch.model_fields.keys() - _PRIMITIVES.keys() - _FUTURE.keys())
    errors = [f"Unknown patch key: {k}" for k in unknown]
    warnings, changes, ambiguities = [], [], []
    for conflict in rules.rule_conflicts:
        errors.append(f"H0_RULE_CONFLICT: {conflict}")
    patch = deepcopy(draft)
    for key, value in sorted(patch.items()):
        try:
            if key in ("waivers", "waiver", "equity_waivers", "waiver_requests"):
                _check_waivers(contract, value, errors)
            if key in unknown or key in _FUTURE:
                continue
            # IntentPatch.model_dump() includes unused optional sections as null.
            if value is None and draft.get("schema_version") == "2.1" and key in _LISTS | _MAPS:
                continue
            if key in _PRIMITIVES:
                del patch[key]
                if not isinstance(value, list) or not all(
                    isinstance(v, dict) and v.get("kind", _PRIMITIVES[key]) == _PRIMITIVES[key] for v in value
                ):
                    raise ValueError("Expected list of intent objects")
                if isinstance(patch.setdefault("intents", []), list):
                    patch["intents"].extend({"kind": _PRIMITIVES[key]} | v for v in value)
            if key in _LISTS:
                if not isinstance(value, list):
                    raise ValueError("Expected list")
                for item in value:
                    _check_item(key, item, parts, nets, outline, cutouts, rules, errors)
            if key in _MAPS and not isinstance(value, dict):
                raise ValueError("Expected object")
            if key == "rationale" and not isinstance(value, str):
                raise ValueError("Expected text")
            if key == "layer_policy" and value.get("policy", "both") not in ("top_only", "prefer_top", "both"):
                raise ValueError("Invalid layer policy")
            if key == "decoupling_targets":
                _check_bindings(parts, value, contract, nets, errors, ambiguities)
        except (TypeError, ValueError, KeyError) as exc:
            errors.append(f"{key}: {exc}")

    receipts = []
    preview = contract
    try:
        result = compile_intent_patch(
            board, contract, patch, current_revision=session.revision, board_digest=session.board_digest,
            contract_digest=session.contract_digest, allow_unsupported_passthrough=True,
        )
        preview = result.resolved_v2
        receipts = [r.model_dump(mode="json") for r in result.receipts]
        changes.extend(result.changes)
        errors.extend(result.errors)
        warnings.extend(result.warnings)
        for r in result.receipts:
            if r.status == "UNSUPPORTED" and r.kind not in _FUTURE:
                unsupported.append(dict(key=r.kind, intent_id=r.intent_id, status=r.status,
                                        phase="P2" if r.kind in {"thermal", "STEP", "controlled_impedance"} else "P1"))
            if r.kind == "decoupling" and any("multiple pads" in w for w in r.warnings):
                ambiguities.extend(r.warnings)
        ambiguities.extend(sorted(set(preview.ambiguities) - set(contract.ambiguities)))
        for warning in warnings:
            if "ambiguous" in warning.lower() and warning not in ambiguities:
                ambiguities.append(warning)
            elif warning.startswith("Ignored") or "rigid template conflict" in warning:
                errors.append(warning)
        for conflict in resolve_effective_rules(board, preview).rule_conflicts:
            if conflict not in rules.rule_conflicts:
                errors.append(f"H0_RULE_CONFLICT: {conflict}")
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        errors.append(str(exc))
    conflicts = [r["intent_id"] for r in receipts if r["status"] == "CONFLICTED"]
    conflicts.extend(e for e in errors if "RULE_CONFLICT" in e and e not in conflicts)
    data = dict(valid=not (errors or unsupported or ambiguities or conflicts), errors=errors, warnings=warnings,
                unsupported_items=unsupported, ambiguities=ambiguities, unknown_keys=unknown, preview_changes=changes,
                receipts=receipts, conflicts=conflicts, schema_version=preview.schema_version)
    return data, preview


def validate_draft(session, draft):
    return compile_draft(session, draft)[0]
