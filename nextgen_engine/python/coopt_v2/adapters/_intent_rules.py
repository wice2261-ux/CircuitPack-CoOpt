"""Authority checks shared by shorthand edits and structured operations."""

from ..protocol import (
    DecouplingV2Constraint, DiffPairV2Constraint, LayerPolicyV2, ModuleGroupV2,
    NetClassV2, MobilityPolicy, resolve_effective_rules,
)
from ..waivers import waiver_allowed


def require_waiver(old, receipt, rule, **params):
    if not waiver_allowed(old, rule, params):
        receipt.conflict_with.append(getattr(old, "intent_id", "") or rule)
        raise ValueError(f"{old.strength}_RULE_CONFLICT: waiver denied for {rule}")
    if getattr(old, "strength", "") == "H1":
        receipt.waiver_applied = rule


def check_edit(old, new, receipt):
    """Only the pre-edit policy can authorize a relaxation."""
    if not old or getattr(old, "strength", "") not in ("H0", "H1"):
        return
    if new is None:
        require_waiver(old, receipt, "remove")
        return
    ranks = ("H0", "H1", "S1", "S2")
    if ranks.index(new.strength) > ranks.index(old.strength) or new.relax_policy != old.relax_policy:
        require_waiver(old, receipt, "change_authority")
    changed = {k for k in type(old).model_fields if getattr(old, k) != getattr(new, k, None)}
    changed -= {"intent_id", "strength", "relax_policy", "rationale", "provenance", "priority", "confidence"}
    if isinstance(old, LayerPolicyV2):
        order = ("top_only", "prefer_top", "both")
        if order.index(new.policy) > order.index(old.policy):
            require_waiver(old, receipt, "top_only_allow_bottom" if old.policy == "top_only"
                           else "layer_preference_override")
        if (any(new.locked_layers.get(k) != v for k, v in old.locked_layers.items())
                or new.bottom_penalty < old.bottom_penalty):
            require_waiver(old, receipt, "layer_preference_override")
        return
    if isinstance(old, ModuleGroupV2):
        if old.mode == "rigid" and new.mode == "elastic":
            require_waiver(old, receipt, "rigid_to_elastic")
        changed.discard("mode")
        if not new.allow_rotation:
            changed.discard("allow_rotation")
        if set(old.core_locked_members) <= set(new.core_locked_members):
            changed.discard("core_locked_members")
    if isinstance(old, MobilityPolicy):
        changed.discard("comp_id")
        if old.mode == "fixed" and new.mode != "fixed":
            require_waiver(old, receipt, "unlock_fixed")
            changed.discard("mode")
    if isinstance(old, DiffPairV2Constraint):
        if new.max_vias > old.max_vias:
            require_waiver(old, receipt, "allow_extra_diff_via", extra_vias=new.max_vias-old.max_vias)
        changed.discard("max_vias")
    if isinstance(old, DecouplingV2Constraint):
        if new.max_dist_mm > old.max_dist_mm:
            require_waiver(old, receipt, "relax_decoupling_mm", delta_mm=new.max_dist_mm-old.max_dist_mm)
        changed.discard("max_dist_mm")
    if isinstance(old, NetClassV2):
        profile = new.width_profile
        neck = profile and profile.neck_down
        if neck and "width_profile" in changed:
            require_waiver(old, receipt, "allow_power_neck_down",
                           min_width_mm=neck.min_width_mm, max_length_mm=neck.max_length_mm)
            changed.discard("width_profile")
    for field in changed.copy():
        before, after = getattr(old, field), getattr(new, field, None)
        if field.endswith("_mm") and after is not None:
            if field.startswith("max_") or field in ("tolerance_mm", "edge_tolerance_mm"):
                if before is None or after <= before:
                    changed.remove(field)
            elif field.startswith("min_") or field in ("width_mm", "gap_mm", "clearance_mm", "margin_mm"):
                if before is None or after >= before:
                    changed.remove(field)
    if changed:
        require_waiver(old, receipt, "update")


def floor(field, value, minimum):
    if minimum is not None and (value is None or value + 1e-10 < minimum):
        raise ValueError(f"H0_RULE_CONFLICT: {field}={value} below {minimum}")


def check_profile(board, old, profile, supplied):
    native = board.native_rules
    for field in supplied:
        if not field.endswith("_mm") or "expansion" in field:
            continue
        value = getattr(profile, field)
        previous = getattr(old, field, None)
        limit = getattr(native, field, None)
        if field.endswith("_to_edge_mm") and native:
            limit = native.native_edge_mm
        elif field == "hole_to_copper_clearance_mm" and native:
            limit = native.native_contact_mm
        elif field.endswith("_drill_clearance_mm") and native:
            limit = native.hole_to_hole_plated
        if hasattr(limit, "status"):
            limit = limit.value if limit.status == "enforced" else None
        for bound in (previous, limit):
            if "_max_" in field:
                if bound is not None and (value is None or value > bound):
                    raise ValueError(f"H0_RULE_CONFLICT: {field} exceeds {bound}")
            else:
                floor(field, value, bound)
    if old and old.enforcement_mode == "mandatory" and profile.enforcement_mode != "mandatory":
        raise ValueError("H0_RULE_CONFLICT: mandatory profile cannot become fallback")


def check_routing(board, contract, item):
    rules = resolve_effective_rules(board, contract)
    if rules.rule_conflicts:
        raise ValueError(f"H0_RULE_CONFLICT: {rules.rule_conflicts}")
    if isinstance(item, (DiffPairV2Constraint, NetClassV2)):
        floor("width_mm", item.width_mm, rules.fab_min_track_width_mm)
    if isinstance(item, DiffPairV2Constraint):
        floor("gap_mm", item.gap_mm, rules.native_track_mm)
    if isinstance(item, NetClassV2):
        floor("clearance_mm", item.clearance_mm, rules.native_track_mm)
        floor("via_drill_mm", item.via_drill_mm, rules.via_min_drill_mm)
        floor("via_diameter_mm", item.via_diameter_mm, rules.via_min_diameter_mm)
        floor("via_diameter_mm", item.via_diameter_mm, item.via_drill_mm + 2*(rules.min_annular_ring_mm or 0))
        for kind in ("diameter", "drill"):
            limit = getattr(rules, f"via_max_{kind}_mm")
            if limit is not None and getattr(item, f"via_{kind}_mm") > limit:
                raise ValueError(f"H0_RULE_CONFLICT: via {kind} exceeds {limit}")
        if profile := item.width_profile:
            floor("nominal_width_mm", profile.nominal_width_mm, rules.fab_min_track_width_mm)
            if neck := profile.neck_down:
                floor("min_width_mm", neck.min_width_mm, rules.fab_min_track_width_mm)
                if neck.min_clearance_mm is not None:
                    floor("min_clearance_mm", neck.min_clearance_mm, rules.native_track_mm)
