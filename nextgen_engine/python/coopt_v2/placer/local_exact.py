"""Bounded coupled placement around parallel escapes. No exclusions survive a call."""

from dataclasses import dataclass
from math import ceil, floor
from time import monotonic

from shapely.geometry import box

from .._geometry import courtyard_world, footprint_to_world, silkscreen_overlaps
from ..planner.channel_graph import _rules
from ..planner.placement import component_refs, pose_map, resolve_mobility_policies
from ..planner.topology import _port_map
from ..protocol import BBox2D
from .cpsat_placer import CPSATPlacementEngineV2, NoLegalPlacement, S, _blocks
from .scoped_master_slave import _Scope, _positions


@dataclass
class _Corridor:
    axis: int
    low: float
    high: float
    members: set[str]

    def constrain(self, model, bounds):
        # Reserve the entire bundle at every gate, allowing either wall to move.
        for i in sorted(self.members):
            below = model.new_bool_var("below_bundle")
            model.add(bounds[i][self.axis+2] <= floor(self.low*S)).only_enforce_if(below)
            model.add(bounds[i][self.axis] >= ceil(self.high*S)).only_enforce_if(below.Not())


def _bundle(request, poses, victims, center):
    board, contract = request.board, request.contract
    spans = {}
    for net, ports in _port_map(board, poses, request.target_nets, request.target_endpoints).items():
        if len(ports) < 2:
            continue
        xs, ys = zip(*(port.xy for port in ports))
        spans[net] = ((min(xs), max(xs)), (min(ys), max(ys)))
    if not victims.intersection(spans):
        return
    primary = min(victims.intersection(spans))
    along = max(range(2), key=lambda a: spans[primary][a][1]-spans[primary][a][0])
    across = 1-along
    start, end = spans[primary][along]
    crossing = min(max(center[along], start + (end-start)/4), end - (end-start)/4)
    mid = sum(spans[primary][across])/2
    pitch = sum(_rules(board, contract, primary))
    lanes = sorted((sum(span[across])/2, net) for net, span in spans.items()
                   if span[along][0] <= crossing <= span[along][1]
                   and abs(sum(span[across])/2-mid) <= 4*pitch
                   and span[across][1]-span[across][0] <= span[along][1]-span[along][0])
    rules = [_rules(board, contract, n) for _, n in lanes]
    # Keep the endpoint ordering and reserve at least the sum of widths,
    # adjacent clearances and both outside margins, even for coincident exits.
    demand = sum(w for w, _ in rules) + rules[0][1] + rules[-1][1]
    demand += sum(max(a[1], b[1]) for a, b in zip(rules, rules[1:]))
    low = min(y-w/2-gap for (y, _), (w, gap) in zip(lanes, rules))
    high = max(y+w/2+gap for (y, _), (w, gap) in zip(lanes, rules))
    extra = max(0., demand-(high-low))/2
    return across, crossing, low-extra, high+extra, {n for _, n in lanes}, start, end


def local_exact_candidates(request, best, witness, stop):
    from ..orchestrator.coopt_v2 import colliding_routing_nets

    if request.ablation.get("ablate_local_exact") or not witness:
        return []
    deadline = min(stop, monotonic() + min(1., (stop-monotonic())*.3))
    board, contract = request.board, request.contract
    before = pose_map(board, best.placement)
    open_nets = set(best.routing.feedback.unrouted_nets)
    victims = open_nets.intersection(witness.object_refs) or open_nets
    x, y, u, v = witness.region_bbox.bounds
    bundle = _bundle(request, before, victims, ((x+u)/2, (y+v)/2))
    if not bundle:
        return []
    axis, crossing, low, high, nets, start, end = bundle
    mid = (low+high)/2
    cx, cy = (crossing, mid) if axis else (mid, crossing)
    window = request.local_window or BBox2D.from_bounds((cx-8, cy-8, cx+8, cy+8))
    local = request.model_copy(update=dict(previous_placement=best.placement, mode="optimize",
                                           local_window=window))
    region = box(*window.bounds)
    components = {c.id: c for c in board.components}
    previous_overlaps = silkscreen_overlaps(components, before)
    gates = []
    for block in _blocks(local, component_refs(board), pose_map(board, None), before, set()):
        if monotonic() >= deadline:
            return []
        if block.fixed:
            continue
        blockers = set()
        for i in block.offsets:
            c, p = components[i], before[i]
            if not region.covers(courtyard_world(c, p)):
                break
            pads = [footprint_to_world(pad.local_copper(), p) for pad in c.pads]
            if not all(region.covers(shape) for shape in pads):
                break
            for pad, shape in zip(c.pads, pads):
                if pad.net in nets or shape.is_empty:
                    continue
                b = shape.bounds
                if (b[axis] < high and b[axis+2] > low
                        and b[1-axis] < end and b[3-axis] > start):
                    blockers.add(i)
        else:
            if blockers:
                distance = min((before[i].x_mm-cx)**2+(before[i].y_mm-cy)**2 for i in blockers)
                gates.append((distance, block.anchor, block.offsets.keys(), blockers))
    if len(gates) < 2:
        return []
    selected = sorted(gates)[:4]
    scope = _Scope(set().union(*(g[2] for g in selected)), source_audit=best.source_audit)
    corridor = _Corridor(axis, low, high, set().union(*(g[3] for g in selected)))
    active = {p.net for c in board.components for p in c.pads if p.net}
    if request.target_nets is not None:
        active.intersection_update(request.target_nets)
    policies = resolve_mobility_policies(board, contract)
    engine = CPSATPlacementEngineV2()
    candidates = []
    for _ in range(4):
        remaining = deadline-monotonic()
        if remaining < .005:
            break
        local.time_budget_s = remaining
        try:
            plan = engine.place(local, scope=scope, corridor=corridor)
        except NoLegalPlacement:
            break
        poses = pose_map(board, plan)
        scope.exclusions.append(_positions(poses, scope.members))
        moved = {i for i in poses if poses[i] != before[i]}
        if not moved <= scope.members or monotonic() >= deadline:
            continue
        if silkscreen_overlaps(components, poses, moved) - previous_overlaps:
            continue
        if any(not region.covers(courtyard_world(components[i], poses[i])) or
               any(not region.covers(footprint_to_world(p.local_copper(), poses[i]))
                   for p in components[i].pads) for i in moved):
            continue
        affected = nets | {p.net for i in moved for p in components[i].pads}
        affected.update(colliding_routing_nets(board, contract, best.routing.result, poses, moved, active))
        for i in moved & policies.keys():
            affected.update(policies[i].electrical_dependencies)
        for pair in contract.diff_pairs:
            linked = {pair.positive_net, pair.negative_net}
            if affected & linked:
                affected.update(linked)
        candidates.append((plan, affected & active, window))
    return candidates
