"""Bounded local conflicts and non-preemptive wall-clock scheduling."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import blake2s
from math import floor

from .._geometry import pad_center_world
from ..planner.placement import component_refs, pose_map
from ..protocol import BBox2D, ConflictWitness

_MAX_SPAN_MM = 12.0
_MAX_ENDPOINTS = 12
_PRIORITY = {"diff_pair_sweep_blocked": 0, "keepout_clearance": 1, "copper_clearance": 1,
             "unconnected_endpoint": 2, "decoupling_detour": 3, "pad_escape_blocked": 4,
             "diff_pair_polarity_cross": 5, "channel_overflow": 6, "solver_timeout": 7}


def priority(witness, audit):
    if witness.evidence_level == "CAPACITY_CUT_PROOF":
        return -1
    if witness.kind == "diff_pair_polarity_cross" and any(not p.flow_chain_pass for p in audit.diff_pair_reports):
        return 1
    return _PRIORITY[witness.kind]


@dataclass
class ConflictCluster:
    bounds: tuple[float, float, float, float]
    blockers: set[str]
    endpoints: set[str]
    witnesses: list[ConflictWitness]
    members: list[tuple[tuple[float, float, float, float], set[str]]] = field(init=False)

    def __post_init__(self):
        self.members = [(self.bounds, self.blockers.copy())]

    @property
    def signature(self):
        # Ignore witness order, router-generated witness IDs and price changes.
        x, y, u, v = self.bounds
        cell = (floor((x + u) / 2), floor((y + v) / 2))
        resources = sorted(self.blockers or self.endpoints)
        layers = sorted({layer for w in self.witnesses for layer in w.layer_ids})
        return blake2s(repr((cell, resources, layers)).encode(), digest_size=12).hexdigest()

    def merge(self, other):
        if not self.blockers.intersection(other.blockers):
            return False
        a, b, c, d = self.bounds
        x, y, u, v = other.bounds
        if c < x or d < y or u < a or v < b:
            return False
        bounds = min(a, x), min(b, y), max(c, u), max(d, v)
        if (max(bounds[2] - bounds[0], bounds[3] - bounds[1]) > _MAX_SPAN_MM
                or len(self.endpoints | other.endpoints) > _MAX_ENDPOINTS):
            return False
        # The group's envelope and blocker union are only a broad phase.
        # The two predicates must hold for the very same pair of witnesses.
        if not any(ax <= bx1 and bx <= ax1 and ay <= by1 and by <= ay1 and ra.intersection(rb)
                   for (ax, ay, ax1, ay1), ra in self.members
                   for (bx, by, bx1, by1), rb in other.members):
            return False
        self.members.extend(other.members)
        self.bounds = bounds
        self.blockers.update(other.blockers)
        self.endpoints.update(other.endpoints)
        self.witnesses.extend(other.witnesses)
        return True


def conflict_clusters(board, plan, witnesses, audit, routing):
    """Split aggregate net reports at physical terminals before linking local blockers."""
    refs = component_refs(board)
    poses = pose_map(board, plan)
    pads = defaultdict(list)
    missing = set(audit.unconnected_endpoints)
    for comp in board.components:
        counts = Counter(p.pad_number for p in comp.pads)
        for index, pad in enumerate(comp.pads):
            if pad.net:
                name = f"{comp.designator}.{pad.pad_number}"
                if counts[pad.pad_number] > 1:
                    name += f"/{pad.pad_id or index}"
                pads[pad.net].append((name, comp.id, pad_center_world(pad, poses[comp.id])))
    copper = {obj.id for obj in (*routing.tracks, *routing.vias)}
    nets = set(pads) | {n.name for n in board.nets}
    clusters = []
    seen = set()
    for w in sorted(witnesses, key=lambda w: (priority(w, audit), -w.overflow_mm, w.signature)):
        involved = nets.intersection(w.object_refs)
        # Net IDs, including global supplies, never qualify as shared blockers.
        blockers = (set(w.blocking_object_ids) | copper.intersection(w.object_refs)
                    | {refs.get(k, k) for k in w.blocking_comp_ids}) - nets
        x, y, u, v = w.region_bbox.bounds
        terminals = [(name, ref, pt) for net in sorted(involved) for name, ref, pt in pads[net]
                     if x <= pt.x <= u and y <= pt.y <= v]
        if w.kind in {"unconnected_endpoint", "pad_escape_blocked", "solver_timeout"}:
            terminals = [t for t in terminals if t[0] in missing] or terminals
        split = (max(u - x, v - y) > _MAX_SPAN_MM or len(terminals) > _MAX_ENDPOINTS
                 or any(len(pads[n]) >= 8 for n in involved) and len(terminals) > 1)
        if split and terminals:
            for name, ref, pt in terminals:
                nearby = {k for k in blockers if k in poses
                          and abs(poses[k].x_mm - pt.x) <= 3 and abs(poses[k].y_mm - pt.y) <= 3}
                bounds = (pt.x - .3, pt.y - .3, pt.x + .3, pt.y + .3)
                local = w.model_copy(update=dict(
                    signature=f"{w.signature}/{name}", region_bbox=BBox2D.from_bounds(bounds),
                    blocking_comp_ids=sorted(nearby), object_refs=sorted(involved | {ref})))
                key = (w.kind, name, tuple(sorted(nearby)), tuple(sorted(w.layer_ids)))
                if key not in seen:
                    seen.add(key)
                    clusters.append(ConflictCluster(bounds, nearby, {name}, [local]))
        else:
            key = (w.kind, w.signature, tuple(sorted(blockers)))
            if key in seen:
                continue
            seen.add(key)
            ends = {t[0] for t in terminals} or {w.constraint_id or w.signature}
            if split:
                # A broad corridor/proof with no terminals cannot bridge other clusters.
                x, y = (x + u) / 2, (y + v) / 2
                u, v = x, y
                blockers.clear()
            clusters.append(ConflictCluster((x, y, u, v), blockers, ends, [w]))

    groups = []
    for cluster in clusters:
        remaining = []
        for group in groups:
            if not cluster.merge(group):
                remaining.append(group)
        groups = [*remaining, cluster]
    return groups


@dataclass
class Service:
    elapsed_ms: float = 0
    last_round: int = 0
    failures: int = 0
    cooldown_until: int = 0


@dataclass
class FairScheduler:
    history: dict[str, Service] = field(default_factory=lambda: defaultdict(Service))

    def select(self, clusters, audit, iteration, limit=4):
        def rank(c):
            state = self.history[c.signature]
            age = iteration - state.last_round
            cost = state.elapsed_ms / 1000 + 0.25 * min(priority(w, audit) for w in c.witnesses) - age
            return (state.last_round != 0, cost, -max(w.overflow_mm for w in c.witnesses), c.signature)

        ordered = sorted(clusters, key=rank)
        chosen = {}
        for cluster in ordered:
            key = cluster.signature
            if iteration >= self.history[key].cooldown_until and key not in chosen:
                chosen[key] = cluster
                if len(chosen) == limit:
                    break
        return list(chosen.values())

    def charge(self, signature, iteration, elapsed_ms, improved):
        state = self.history[signature]
        state.elapsed_ms += elapsed_ms
        state.last_round = iteration
        state.failures = 0 if improved else state.failures + 1
        if improved:
            state.cooldown_until = 0
        if state.failures >= 2:
            state.cooldown_until = iteration + 2
            state.failures = 0
