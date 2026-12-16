"""Compile verified, narrowly scoped statutory exceptions for all engines."""

import re

from .protocol import BoardIRv2, Contractv2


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
        if waiver.verified and (
            waiver.waived_rule == "top_only_allow_bottom" and policy == "top_only"
            or waiver.waived_rule == "layer_preference_override" and policy == "prefer_top"
        )
        for ref in waiver.target_refs
    } & (eligible | bottom_locks)


def effective_contract(board: BoardIRv2, contract: Contractv2) -> Contractv2:
    """Return a private, idempotent view. Duplicate precedents never stack."""
    if not contract.equity_waivers:
        return contract
    groups, extra_vias, relax = set(), set(), {}
    layers = []
    refs = {ref: c.id for c in board.components for ref in (c.designator, c.id)}
    for waiver in contract.equity_waivers:
        if not waiver.verified:
            continue
        if waiver.waived_rule == "rigid_to_elastic":
            groups.update(waiver.target_refs)
        elif waiver.waived_rule == "allow_extra_diff_via":
            extra_vias.update(waiver.target_refs)
        elif waiver.waived_rule == "relax_decoupling_mm":
            delta = waiver.parameters.get("delta_mm", .5)
            if type(delta) in (int, float) and 0 < delta <= .5:
                for ref in waiver.target_refs:
                    if ref in refs:
                        key = refs[ref]
                        relax[key] = max(relax.get(key, 0), delta)
        else:
            layers.append(waiver)
    decoupling = []
    for pair in contract.decoupling:
        key = pair.cap_endpoint.comp_id if pair.cap_endpoint else refs.get(pair.cap_ref)
        if key in relax:
            pair = pair.model_copy(update={"max_dist_mm": pair.max_dist_mm + relax[key]})
        decoupling.append(pair)
    return contract.model_copy(update={
        "equity_waivers": layers,
        "module_groups": [g.model_copy(update={"mode": "elastic"}) if g.pack_id in groups else g
                          for g in contract.module_groups],
        "diff_pairs": [p.model_copy(update={"max_vias": p.max_vias + 1}) if p.name in extra_vias else p
                       for p in contract.diff_pairs],
        "decoupling": decoupling,
    })
