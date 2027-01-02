"""Advisors propose only. Placement, routing and independent audit decide acceptance."""

import hashlib
from collections import Counter
from math import hypot
from pathlib import Path
from time import perf_counter

from ..planner.placement import component_refs, fixed_components
from ..planner.urban import derive_urban_zone_hints
from ..protocol import EquityWaiver, ZoneHint
from ..waivers import WAIVER_DEFAULTS as _PARAMS, eligible_passives, waiver_allowed
from .client import OpenAICompatibleClient, compact, estimate_tokens, estimate_usage, parse_object
from .models import AdvisorConfig, AdvisorDecisionLog, TokenUsage

_URBAN = 'Return JSON {"zones":[{"hint_id":"...","targets":["pack_id"],"preferred_zone":"NORTH|SOUTH|EAST|WEST|CENTER"}]}.'
_RANK = 'Rank competitive choices by intent, then lower delta. Return JSON {"case":"same case","try_first":"choice id"}.'
_EQUITY = 'Choose one allowed exception. Return JSON {"case":"same case","waived_rule":"rule","target_refs":["target"]}.'


def blocking_nets_for_witness(board, routing, witness, *, radius_mm: float = 1.35) -> tuple[list[str], list[str]]:
    """Return concrete nearby foreign copper IDs and net names around a blocked witness."""
    if routing is None or witness is None or witness.region_bbox is None:
        return [], []
    known_nets = {p.net for c in board.components for p in c.pads if p.net}
    known_nets.update(n.name for n in board.nets)
    layers = set(witness.layer_ids)
    own_nets = {r for r in witness.object_refs if r in known_nets}
    x0, y0, x1, y1 = witness.region_bbox.bounds
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hits: list[tuple[float, str, str]] = []

    def _pt_box_dist(px: float, py: float) -> float:
        return hypot(max(x0 - px, 0.0, px - x1), max(y0 - py, 0.0, py - y1))

    for track in getattr(routing, "tracks", ()):
        if not track.net or track.net in own_nets or (layers and track.layer_id not in layers):
            continue
        ax, ay, bx, by = track.start_x_mm, track.start_y_mm, track.end_x_mm, track.end_y_mm
        if (max(ax, bx) < x0 - radius_mm or min(ax, bx) > x1 + radius_mm
                or max(ay, by) < y0 - radius_mm or min(ay, by) > y1 + radius_mm):
            continue
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        u = 0.0 if l2 == 0.0 else max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / l2))
        px, py = ax + u * dx, ay + u * dy
        dist = min(_pt_box_dist(ax, ay), _pt_box_dist(bx, by), _pt_box_dist(px, py))
        if dist <= radius_mm:
            hits.append((dist, track.id, track.net))
    for via in getattr(routing, "vias", ()):
        span = via.conductive_span or via.layer_ids
        if layers and span and layers.isdisjoint(span):
            continue
        if not via.net or via.net in own_nets:
            continue
        dist = _pt_box_dist(via.x_mm, via.y_mm)
        if dist <= radius_mm:
            hits.append((dist, via.id, via.net))
    hits.sort(key=lambda item: (round(item[0], 4), item[1]))
    obj_ids, nets = [], []
    for _, oid, net in hits:
        if oid and oid not in obj_ids and len(obj_ids) < 12:
            obj_ids.append(oid)
        if net not in nets and len(nets) < 8:
            nets.append(net)
    return obj_ids, nets


def _digest(payload):
    return hashlib.sha256(compact(payload).encode()).hexdigest()


def _preference(choice, intents):
    action = choice["action"]
    penalties = {
        "retain_verified_module_layout": choice["disturbs_verified_module"],
        "minimize_vias": not ("same_layer" in action or "rotate" in action),
        "prioritize_diff_pair": not ("uncross" in action or "diff_pair" in action),
    }
    return tuple(penalties[i] for i in intents if i in penalties)


def _docket(board, contract, witness, failed, intents, *, routing=None, audit=None):
    refs = component_refs(board)
    fixed = fixed_components(board, contract)
    x0, y0, x1, y1 = witness.region_bbox.bounds
    blockers = set(witness.blocking_comp_ids)
    involved = blockers | set(witness.object_refs)
    movable = [c for c in board.components if c.id not in fixed]
    nearby = sorted(movable, key=lambda c: (
        not bool({c.id, c.designator} & blockers),
        (2*c.x_mm-x0-x1)**2 + (2*c.y_mm-y0-y1)**2, c.id))[:8]
    affected = {refs.get(r) for r in involved}
    affected.update(c.id for c in board.components if any(p.net in involved for p in c.pads))
    groups = [g.pack_id for g in contract.module_groups
              if g.mode == "rigid" and waiver_allowed(g, "rigid_to_elastic") and (
        g.pack_id in involved or any(refs.get(r) in affected for r in g.members))][:8]
    eligible = eligible_passives(board, contract)
    passives = [c.id for c in nearby if c.id in eligible and c.layer == "TOP"]
    _, blocking_nets = blocking_nets_for_witness(board, routing, witness)
    allowed = {}
    if witness.kind == "decoupling_detour":
        allowed["relax_decoupling_mm"] = [
            d.cap_endpoint.comp_id if d.cap_endpoint else d.cap_ref for d in contract.decoupling
            if waiver_allowed(d, "relax_decoupling_mm") and (
                refs.get(d.cap_ref, d.cap_ref) in affected or (d.cap_endpoint and d.cap_endpoint.comp_id in affected))
        ][:8]
    allowed["allow_extra_diff_via"] = [p.name for p in contract.diff_pairs
                                       if {p.name, p.positive_net, p.negative_net} & involved
                                       and waiver_allowed(p, "allow_extra_diff_via")][:8]
    if contract.layer_policy.policy == "top_only" and waiver_allowed(contract.layer_policy, "top_only_allow_bottom"):
        allowed["top_only_allow_bottom"] = passives
    allowed["rigid_to_elastic"] = groups
    if contract.layer_policy.policy == "prefer_top" and waiver_allowed(contract.layer_policy, "layer_preference_override"):
        allowed["layer_preference_override"] = passives
    choked_nets = set(involved) | set(blocking_nets)
    if audit is not None:
        choked_nets.update(getattr(audit, "unrouted_nets", ()))
    neck_candidates = [
        nc.name for nc in contract.net_classes
        if nc.width_mm > 0.25 and (nc.width_profile is None or nc.width_profile.neck_down is None)
        and (set(nc.nets) & choked_nets)
        and waiver_allowed(nc, "allow_power_neck_down")
    ][:6]
    if neck_candidates:
        allowed["allow_power_neck_down"] = neck_candidates
    used = {(w.waived_rule, ref) for w in contract.equity_waivers if w.verified for ref in w.target_refs}
    options = {rule: [t for t in targets if (rule, t) not in used] for rule, targets in allowed.items()}
    docket = dict(case=witness.signature[:10], kind=witness.kind, conflict=witness.object_refs[:8],
                  bbox=[round(v, 3) for v in witness.region_bbox.bounds], overflow_mm=witness.overflow_mm,
                  nearby=[dict(id=c.id, ref=c.designator, xy=[round(c.x_mm, 2), round(c.y_mm, 2)],
                               side=c.layer) for c in nearby],
                  failed=list(failed)[:6], intent=list(intents)[:4],
                  allowed={k: v for k, v in options.items() if v})
    if blocking_nets:
        docket["blocking_nets"] = blocking_nets[:6]
    if audit is not None and getattr(audit, "unconnected_endpoints", None):
        docket["unconnected"] = list(audit.unconnected_endpoints)[:8]
    return docket


class TwoTierAdvisor:
    """One session per board. For offline replay, put a matching *.patch.json
    next to the emitted *.prompt.json and rerun with the same harness_dir.
    """

    def __init__(self, config: AdvisorConfig | None = None, responder=None, client=None, *, harness_dir=None):
        self.config = config or AdvisorConfig()
        self.client = client or OpenAICompatibleClient(self.config, responder)
        self.harness_dir = Path(harness_dir) if harness_dir else None
        self.reset()

    def reset(self):
        self.decisions: list[AdvisorDecisionLog] = []
        self.calls = Counter()
        self._cache = {}

    @property
    def total_tokens(self):
        return sum(d.tokens.total_tokens for d in self.decisions)

    def _ask(self, tier, signature, system, payload, rule):
        self.calls[tier] += 1
        start = perf_counter()
        log = AdvisorDecisionLog(tier=tier, case_signature=signature, request_payload=payload, response_payload={})
        self.decisions.append(log)
        try:
            if self.config.mode == "rule":
                log.response_payload = rule()
                log.tokens = estimate_usage(system, payload, log.response_payload)
            elif self.config.mode == "harness" and self.harness_dir:
                self.harness_dir.mkdir(parents=True, exist_ok=True)
                name = f"{tier}-{_digest(payload)[:20]}"
                prompt = self.harness_dir / (name + ".prompt.json")
                prompt.write_text(compact(dict(system=system, payload=payload)), encoding="utf-8")
                patch = self.harness_dir / (name + ".patch.json")
                if not patch.exists():
                    log.rationale = "Awaiting harness patch"
                    return None
                log.response_payload = parse_object(patch.read_text(encoding="utf-8-sig"))
                log.tokens = estimate_usage(system, payload, log.response_payload)
            elif self.config.mode == "harness" and getattr(self.client, "responder", None) is None:
                log.rationale = "Awaiting harness responder"
                return None
            else:
                log.response_payload, log.tokens = self.client.chat_json(system, compact(payload))
        except (ValueError, TypeError, OSError) as exc:
            log.rationale = f"Advisor unavailable or invalid response ({type(exc).__name__})"
            return None
        finally:
            log.elapsed_ms = round((perf_counter() - start) * 1000, 3)
        log.rationale = "Rejected invalid advisor patch"
        return log

    def advise_urban_zones(self, board, contract) -> list[ZoneHint] | None:
        """Return new hints only. An explicit component hint protects its entire target."""
        if self.config.mode == "off" or not self.config.enable_pass0_urban or self.calls["pass0_urban"]:
            return None
        refs = component_refs(board)
        packs = {g.pack_id: g.members for g in contract.module_groups}
        roles = {}
        for endpoint in contract.endpoint_refs:
            roles.setdefault(endpoint.comp_id, set()).add(endpoint.role)
        payload = dict(count=len(board.components), modules=[], chains=[], locked_edges=[])
        for key, items in (
            ("chains", ([p.name, p.flow_chain or [s.designator for s in p.stages]] for p in contract.diff_pairs)),
            ("locked_edges", ([l.comp_ref, l.edge] for l in contract.spatial_locks if l.lock_type == "board_edge")),
            ("modules", (dict(pack_id=k, count=len(ms), roles=sorted({
                role for m in ms for role in roles.get(refs.get(m), {"generic"})
            })) for k, ms in packs.items())),
        ):
            for item in items:
                payload[key].append(item)
                if estimate_tokens(payload) + estimate_tokens(_URBAN) >= 2000:
                    payload[key].pop()
                    break

        def rule():
            extra = derive_urban_zone_hints(board, contract)[len(contract.zone_hints):]
            return dict(zones=[h.model_dump(exclude_defaults=True) for h in extra])

        log = self._ask("pass0_urban", _digest(payload), _URBAN, payload, rule)
        if not log or not isinstance(log.response_payload.get("zones"), list):
            return None

        def members(targets):
            return {refs.get(m, m) for t in targets for m in packs.get(t, [t])}

        claimed = members(t for h in contract.zone_hints for t in h.targets)
        ids = {h.hint_id for h in contract.zone_hints}
        hints = []
        for data in log.response_payload["zones"]:
            try:
                hint = ZoneHint.model_validate(data)
            except ValueError:
                continue
            targets = members(hint.targets)
            if (not targets or not hint.hint_id or hint.hint_id in ids or targets & claimed
                    or any(t not in packs and t not in refs for t in hint.targets + hint.repel_from)):
                continue
            ids.add(hint.hint_id)
            claimed.update(targets)
            hints.append(hint)
        if hints:
            log.rationale = "Validated additional floorplan preferences"
        return hints

    def rank_stagnation_choices(self, witness, repeat_count, choices, intents=None) -> str | None:
        if self.config.mode == "off" or not choices:
            return None
        intents = tuple(self.config.design_intents if intents is None else intents)
        rows = [dict(id=c["id"], action=c["action"],
                     disturbs_verified_module=c.get("disturbs_verified_module", "rigid_group" in c["action"]),
                     delta_overflow_mm=round(c.get("delta_overflow_mm", 0), 4)) for c in choices]
        ids = {c["id"] for c in rows}
        if len(ids) != len(rows) or not all(isinstance(i, str) and i for i in ids):
            return None
        best = min(c["delta_overflow_mm"] for c in rows)
        close = [c for c in rows if c["delta_overflow_mm"] <= best + .100001]
        if repeat_count < 2 and (not intents or len(close) < 2):
            return None
        key = witness.signature, tuple(sorted(ids)), intents
        if key in self._cache:
            cached = self._cache[key].model_copy(deep=True, update=dict(
                cache_hit=True, tokens=TokenUsage(), elapsed_ms=0., applied=False, verified_improved=False))
            self.decisions.append(cached)
            return cached.response_payload["try_first"]
        if self.calls["level1_rank"] >= self.config.max_l1_calls:
            return None
        preferred = min(close, key=lambda c: (_preference(c, intents), c["delta_overflow_mm"]))
        payload = dict(case=witness.signature[:10], repeat=repeat_count, conflict=witness.object_refs[:5],
                       overflow_mm=round(witness.overflow_mm, 4), intent=list(intents), choices=rows)
        while estimate_tokens(payload) + estimate_tokens(_RANK) >= 300:
            if len(payload["conflict"]) > 1:
                payload["conflict"].pop()
            elif len(rows) > 2:
                rows.remove(next(c for c in reversed(rows) if c != preferred))
            else:
                return None
        log = self._ask("level1_rank", witness.signature, _RANK, payload,
                        lambda: dict(case=payload["case"], try_first=preferred["id"]))
        if not log:
            return None
        reply = log.response_payload
        selection = reply.get("try_first")
        if reply.get("case") != payload["case"] or selection not in [c["id"] for c in rows]:
            return None
        log.rationale = "Prioritize competitive choice under declared intents"
        self._cache[key] = log
        return selection

    def issue_equity_waiver(self, board, contract, witness, failed_actions, intents=None,
                            *, routing=None, audit=None) -> EquityWaiver | None:
        """Caller certifies exhausted legal trials or a deadlock with zero legal escapes."""
        if self.config.mode == "off" or self.calls["level2_equity"] >= self.config.max_l2_calls:
            return None
        intents = self.config.design_intents if intents is None else intents
        payload = _docket(board, contract, witness, failed_actions, intents, routing=routing, audit=audit)
        options = payload["allowed"]
        if not options:
            return None
        while estimate_tokens(payload) + estimate_tokens(_EQUITY) >= 1000:
            if len(payload.get("nearby", [])) > 3:
                payload["nearby"].pop()
            elif len(payload.get("unconnected", [])) > 3:
                payload["unconnected"].pop()
            elif len(payload.get("blocking_nets", [])) > 3:
                payload["blocking_nets"].pop()
            else:
                return None
        rule = next(iter(options))
        log = self._ask("level2_equity", witness.signature, _EQUITY, payload,
                        lambda: dict(case=payload["case"], waived_rule=rule, target_refs=options[rule][:1]))
        if not log:
            return None
        patch = log.response_payload
        rule, targets = patch.get("waived_rule"), patch.get("target_refs")
        if (patch.get("case", payload["case"]) != payload["case"] or not isinstance(rule, str)
                or not isinstance(targets, list) or len(targets) != 1 or targets[0] not in options.get(rule, [])
                or patch.get("parameters", _PARAMS.get(rule, {})) != _PARAMS.get(rule, {})
                or patch.get("verified", False) is not False):
            return None
        log.rationale = f"Trial {rule} for {targets[0]} after legal escapes exhausted"
        return EquityWaiver(waiver_id=f"equity-{_digest(patch)[:16]}", case_signature=witness.signature,
                            target_refs=targets, waived_rule=rule, parameters=_PARAMS.get(rule, {}),
                            issued_by=self.config.mode, rationale=log.rationale)
