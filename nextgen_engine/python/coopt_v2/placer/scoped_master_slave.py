"""Bounded placement enumeration with an independently audited routing slave."""

from dataclasses import dataclass, field
from time import monotonic
from typing import NamedTuple

from .._geometry import pose_digest
from .._timing import measure
from ..eval import AuditReportV2
from ..planner.channel_graph import current_cuts
from ..planner.placement import component_refs, pose_map, resolve_mobility_policies
from ..protocol import BBox2D, BendersCut, PlacementPlanV2, RoutingOutputV2
from ..protocol.rules import resolve_effective_rules
from ..protocol.spi import dispatch_deadline
from .cpsat_placer import CPSATPlacementEngineV2, NoLegalPlacement, _blocks


@dataclass
class _Scope:
    members: set[str]
    source_audit: AuditReportV2 | None = None
    sync_pairs: list[tuple[str, str]] = field(default_factory=list)
    exclusions: list[dict[str, tuple[float, float, float]]] = field(default_factory=list)


class ScopedResult(NamedTuple):
    placement: PlacementPlanV2
    routing: RoutingOutputV2
    audit: AuditReportV2
    cuts_added: list[BendersCut]
    iterations: int


def _fingerprint(block, components, poses):
    """Order-independent multiset of relative poses, copper and drill geometries."""
    origin = poses[block.anchor]
    rows = []
    for i, (x, y) in block.offsets.items():
        pads = sorted((p.local_copper().normalize().wkb, p.local_hole().normalize().wkb)
                      for p in components[i].pads)
        rows.append((round(x, 6), round(y, 6), (poses[i].angle_deg - origin.angle_deg) % 360,
                     poses[i].layer, tuple(pads)))
    return tuple(sorted(rows))


def _select_scope(request, witness, max_blocks, sync_isomorphic):
    board = request.board
    refs = component_refs(board)
    poses = pose_map(board, request.previous_placement)
    original = pose_map(board, None)
    x, y, u, v = witness.region_bbox.bounds
    a, b, c, d = request.local_window.bounds
    direct = {refs.get(i) for i in witness.blocking_comp_ids + witness.object_refs}
    components = {comp.id: comp for comp in board.components}
    linked = {i for i, comp in components.items() if any(p.net in witness.object_refs for p in comp.pads)}

    def priority(block):
        ids = block.offsets.keys()
        distance = min((2*poses[i].x_mm-x-u)**2 + (2*poses[i].y_mm-y-v)**2 for i in ids)
        return (not (ids & direct or block.pack_id in witness.object_refs), not (ids & linked),
                distance, block.anchor)

    blocks = [block for block in _blocks(request, refs, original, poses, set())
              if not block.fixed and all(a <= poses[i].x_mm <= c and b <= poses[i].y_mm <= d
                                         for i in block.offsets)]
    selected = sorted(blocks, key=priority)[:min(4, max_blocks)]
    if len(selected) < 2:
        return None
    scope = _Scope(set().union(*(block.offsets for block in selected)))
    if sync_isomorphic:
        first = {}
        for block in selected:
            if block.pack_id:
                key = _fingerprint(block, components, original)
                anchor = first.setdefault(key, block.anchor)
                if anchor != block.anchor:
                    scope.sync_pairs.append((anchor, block.anchor))
    return scope


def _positions(poses, ids):
    return {i: (poses[i].x_mm, poses[i].y_mm, poses[i].angle_deg) for i in sorted(ids)}


def proven_cuts(board, plan, witnesses, existing, contract=None):
    refs = component_refs(board)
    poses = pose_map(board, plan)
    if contract is not None:
        existing = current_cuts(board, contract, plan, existing)
    seen = {cut.cut_id for cut in existing}
    candidates = []
    digest = ""
    for witness in witnesses:
        if (witness.evidence_level != "CAPACITY_CUT_PROOF" or witness.kind == "solver_timeout"
                or not witness.blocking_comp_ids or not all(i in refs for i in witness.blocking_comp_ids)):
            continue
        ids = {refs[i] for i in witness.blocking_comp_ids}
        key = f"{witness.signature}:{pose_digest(poses, ids)}"
        if key not in seen:
            if contract is not None and not witness.rule_digest and not digest:
                digest = resolve_effective_rules(board, contract).effective_rule_digest
            candidates.append(BendersCut(cut_id=key, witness=witness, blocking_poses=_positions(poses, ids),
                                         rule_digest=witness.rule_digest or digest,
                                         dependent_comp_poses=witness.dependent_comp_poses))
    if contract is not None:
        candidates = current_cuts(board, contract, plan, candidates)
    for cut in candidates:
        if cut.cut_id not in seen:
            seen.add(cut.cut_id)
            yield cut


def solve_scoped_master_slave(request, router, best, witness, *, time_budget_s, max_blocks=4,
                              max_iterations=3, sync_isomorphic: bool = False, trial_log=None, stop=None,
                              pour_realization_mode="disabled"):
    """Return the incumbent unchanged on exhaustion. Only proof cuts escape this call."""
    from ..orchestrator.coopt_v2 import accepts_trial, colliding_routing_nets, repair_cap, route_and_audit

    deadline = min(monotonic() + time_budget_s, stop if stop is not None else float("inf"))
    board, contract = request.board, request.contract
    unchanged = ScopedResult(best.placement, best.routing, best.audit, [], 0)
    if max_iterations < 1 or max_blocks < 2 or monotonic() >= deadline:
        return unchanged

    active = {p.net for c in board.components for p in c.pads if p.net}
    if request.target_nets is not None:
        active.intersection_update(request.target_nets)
    if not active:
        return unchanged
    window = request.local_window
    if window is None:
        # Match the scheduler's local reroute radius even on high-fanout nets.
        x, y, u, v = witness.region_bbox.bounds
        cx, cy = (x + u) / 2, (y + v) / 2
        window = BBox2D.from_bounds((cx - 6, cy - 6, cx + 6, cy + 6))
    valid = current_cuts(board, contract, best.placement, [*best.benders_cuts, *request.benders_cuts])
    cuts = {c.cut_id: c for c in valid}
    request = request.model_copy(update=dict(mode="optimize", previous_placement=best.placement,
                                             local_window=window, benders_cuts=list(cuts.values())))
    scope = _select_scope(request, witness, max_blocks, sync_isomorphic)
    if scope is None:
        return unchanged
    scope.source_audit = best.source_audit
    added = []
    attempts = 0
    policies = resolve_mobility_policies(board, contract)
    before = pose_map(board, best.placement)
    master = CPSATPlacementEngineV2()
    for step in range(min(3, max_iterations)):
        remaining = deadline - monotonic()
        if remaining < .002:
            break
        local = request.model_copy(update=dict(time_budget_s=min(2., remaining * .45),
                                               benders_cuts=[*request.benders_cuts, *added]))
        try:
            with measure("placement_ms"):
                plan = master.place(local, scope=scope)
        except NoLegalPlacement:
            break
        poses = pose_map(board, plan)
        moved = {i for i in scope.members if poses[i] != before[i]}
        nets = set(witness.object_refs)
        if not nets.intersection(active):
            # Some geometry witnesses identify only a blocking component.
            nets.update(p.net for c in board.components if c.id in scope.members
                        and (c.id in witness.object_refs or c.designator in witness.object_refs)
                        for p in c.pads)
        nets.update(p.net for c in board.components if c.id in moved for p in c.pads)
        if moved:
            nets.update(colliding_routing_nets(board, contract, best.routing.result, poses, moved, active))
        for i in moved & policies.keys():
            nets.update(policies[i].electrical_dependencies)
        for pair in contract.diff_pairs:
            linked = {pair.positive_net, pair.negative_net}
            if pair.name in witness.object_refs or nets & linked:
                nets.update(linked)
        subset = sorted(nets & active)
        remaining = deadline - monotonic()
        if remaining < .002:
            break
        if not subset:
            scope.exclusions.append(_positions(poses, scope.members))
            continue
        attempts += 1
        try:
            with dispatch_deadline(deadline):
                routing, audit = route_and_audit(
                    router, board, contract, plan, request.target_nets, request.target_endpoints,
                    ablation=request.ablation, affected_nets=subset, previous=best.routing.result, window=window,
                    iteration=request.iteration, pour_realization_mode=pour_realization_mode,
                    time_budget_s=min(repair_cap(board, pour_realization_mode), remaining * .8),
                    unlocks=request.rigid_edge_unlocks, stop=deadline,
                )
        except TimeoutError:
            routing, audit = None, None
            accept, reason, deltas = False, "timeout", {}
        else:
            accept, reason, deltas = accepts_trial(best.audit, audit, best.source_audit)
        if monotonic() >= deadline:
            accept, reason = False, "timeout"
        if trial_log is not None:
            trial_log.append(dict(round=request.iteration, action="scoped_master_slave", accepted=accept,
                                  rejection_reason=reason, nets=subset, score=audit.lexicographic_key() if audit is not None else None,
                                  witness=witness.signature, deltas=deltas, master_iteration=step+1))
        if accept:
            return ScopedResult(plan, routing, audit, added, attempts)
        if routing is not None:
            added.extend(proven_cuts(board, plan, routing.feedback.witnesses, local.benders_cuts, contract))
        scope.exclusions.append(_positions(poses, scope.members))
    return ScopedResult(best.placement, best.routing, best.audit, added, attempts)
