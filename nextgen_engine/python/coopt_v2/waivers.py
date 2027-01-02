"""Compile verified, narrowly scoped statutory exceptions for all engines."""

import re
from math import isfinite

from .protocol import BoardIRv2, Contractv2, NeckDownPolicyV2, WidthProfileV2


WAIVER_DEFAULTS = {
    "relax_decoupling_mm": {"delta_mm": 0.5},
    "allow_extra_diff_via": {"extra_vias": 1},
    "allow_power_neck_down": {"min_width_mm": 0.20, "max_length_mm": 1.0},
}


def waiver_allowed(item, waived_rule: str, params: dict | None = None) -> bool:
    """Check the proposed exception against the target's declared authority."""
    strength = getattr(item, "strength", "S1")
    if strength in ("S1", "S2"):
        return True
    policy = getattr(item, "relax_policy", None)
    if strength != "H1" or not isinstance(policy, dict):
        return False
    rules = policy.get("allowed_rules", ())
    if policy.get("allow") is not True and not (
        isinstance(rules, (list, tuple, set)) and waived_rule in rules
    ):
        return False
    values = {**WAIVER_DEFAULTS.get(waived_rule, {}), **(params or {})}
    # The via compiler always adds exactly one, regardless of supplied parameters.
    if waived_rule == "allow_extra_diff_via" and (
        type(values["extra_vias"]) is not int or values["extra_vias"] != 1
    ):
        return False
    for bound, key in (("max_delta_mm", "delta_mm"), ("min_width_mm", "min_width_mm"),
                       ("max_extra_vias", "extra_vias"), ("max_length_mm", "max_length_mm")):
        if bound not in policy:
            continue
        limit, value = policy[bound], values.get(key)
        if any(type(v) is not int and (type(v) is not float or not isfinite(v)) for v in (limit, value)):
            return False
        if (value < limit if bound == "min_width_mm" else value > limit):
            return False
    return True


def eligible_passives(board: BoardIRv2, contract: Contractv2) -> set[str]:
    """Only movable, non-critical surface-mount passives may change sides."""
    if 2 not in board.active_copper_layers:
        return set()
    protected = set(contract.layer_policy.locked_layers)
    protected.update(lock.comp_ref for lock in contract.spatial_locks if lock.lock_type in {"fixed", "board_edge"})
    for group in contract.module_groups:
        protected.update(group.core_locked_members)
        if group.mode == "rigid":
            protected.update(group.members)
    for pair in contract.decoupling:
        protected.update((pair.cap_ref, pair.target_ic))
        protected.update(e.comp_id for e in (pair.cap_endpoint, pair.target_endpoint) if e)
    for pair in contract.diff_pairs:
        protected.update(pair.flow_chain)
        protected.update(stage.comp_id for stage in pair.stages)
        protected.update(e.comp_id for e in pair.endpoint_refs)
    return {
        c.id for c in board.components
        if not c.locked and not {c.id, c.designator} & protected
        and re.fullmatch(r"(?:R|C|L|FB)\d+\w*", c.designator, re.IGNORECASE)
        and not any(p.is_through_hole or p.hole_mm for p in c.pads)
    }


def bottom_exemptions(board, contract, refs):
    if not contract.equity_waivers:
        return set()
    eligible = eligible_passives(board, contract)
    # A user-specified BOTTOM lock with a matching explicit exemption is
    # supported for legacy contracts, independently of advisor eligibility.
    bottom_locks = {refs.get(k, k) for k, v in contract.layer_policy.locked_layers.items() if v == "BOTTOM"}
    policy = contract.layer_policy.policy
    return {
        refs.get(ref, ref) for waiver in contract.equity_waivers
        if waiver.verified and waiver_allowed(contract.layer_policy, waiver.waived_rule, waiver.parameters) and (
            waiver.waived_rule == "top_only_allow_bottom" and policy == "top_only"
            or waiver.waived_rule == "layer_preference_override" and policy == "prefer_top"
        )
        for ref in waiver.target_refs
    } & (eligible | bottom_locks)


def effective_contract(board: BoardIRv2, contract: Contractv2) -> Contractv2:
    """Return a private, idempotent view. Duplicate precedents never stack."""
    if not contract.equity_waivers:
        return contract
    groups, extra_vias, relax, neck_classes = set(), {}, {}, {}
    layers = []
    refs = {ref: c.id for c in board.components for ref in (c.designator, c.id)}
    for waiver in contract.equity_waivers:
        if not waiver.verified:
            continue
        if waiver.waived_rule == "rigid_to_elastic":
            groups.update(waiver.target_refs)
        elif waiver.waived_rule == "allow_extra_diff_via":
            for name in waiver.target_refs:
                extra_vias.setdefault(name, []).append(waiver.parameters)
        elif waiver.waived_rule == "allow_power_neck_down":
            min_w = waiver.parameters.get("min_width_mm", 0.20)
            max_l = waiver.parameters.get("max_length_mm", 1.0)
            if (type(min_w) in (int, float) and 0.15 <= min_w <= 0.5
                    and type(max_l) in (int, float) and 0.2 <= max_l <= 1.5):
                for name in waiver.target_refs:
                    neck_classes.setdefault(name, []).append((float(min_w), float(max_l)))
        elif waiver.waived_rule == "relax_decoupling_mm":
            delta = waiver.parameters.get("delta_mm", .5)
            if type(delta) in (int, float) and 0 < delta <= .5:
                for ref in waiver.target_refs:
                    if ref in refs:
                        key = refs[ref]
                        relax.setdefault(key, []).append(delta)
        elif waiver_allowed(contract.layer_policy, waiver.waived_rule, waiver.parameters):
            layers.append(waiver)
    decoupling = []
    for pair in contract.decoupling:
        key = pair.cap_endpoint.comp_id if pair.cap_endpoint else refs.get(pair.cap_ref)
        delta = max((v for v in relax.get(key, ())
                     if waiver_allowed(pair, "relax_decoupling_mm", {"delta_mm": v})), default=0)
        if delta:
            pair = pair.model_copy(update={"max_dist_mm": pair.max_dist_mm + delta})
        decoupling.append(pair)
    net_classes = []
    for nc in contract.net_classes:
        if nc.name in neck_classes and nc.width_mm > 0.25 and (
            nc.width_profile is None or nc.width_profile.neck_down is None
        ):
            for width, max_l in reversed(neck_classes[nc.name]):
                min_w = min(width, nc.width_mm)
                if waiver_allowed(nc, "allow_power_neck_down", {"min_width_mm": min_w, "max_length_mm": max_l}):
                    break
            else:
                net_classes.append(nc)
                continue
            nc = nc.model_copy(update={
                "width_profile": WidthProfileV2(
                    nominal_width_mm=nc.width_mm,
                    neck_down=NeckDownPolicyV2(
                        min_width_mm=min_w,
                        max_length_mm=max_l,
                        min_clearance_mm=None,
                        provenance="equity_waiver_pad_entry",
                    ),
                    enforcement="strict",
                    provenance="equity_waiver_pad_entry",
                )
            })
        net_classes.append(nc)
    return contract.model_copy(update={
        "equity_waivers": layers,
        "module_groups": [g.model_copy(update={"mode": "elastic"})
                          if g.pack_id in groups and waiver_allowed(g, "rigid_to_elastic") else g
                          for g in contract.module_groups],
        "diff_pairs": [p.model_copy(update={"max_vias": p.max_vias + 1})
                       if any(waiver_allowed(p, "allow_extra_diff_via", params)
                              for params in extra_vias.get(p.name, ())) else p
                       for p in contract.diff_pairs],
        "decoupling": decoupling,
        "net_classes": net_classes,
    })
