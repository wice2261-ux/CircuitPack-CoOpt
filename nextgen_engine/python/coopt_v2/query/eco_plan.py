"""Read-only ECO impact, scope derivation, and dry-run preview queries (Q10 plan_eco)."""

from __future__ import annotations

from time import monotonic
from typing import Any

from .._geometry import courtyard_world
from ..eval.copper import copper_primitives
from ..eval.views import ElectricalConnectivityView, ResourceDependencyView
from ..orchestrator.coopt_v2 import colliding_routing_nets
from ..orchestrator.eco import derive_eco_scope, run_controlled_eco
from ..planner.placement import pose_map
from ..protocol import BBox2D, EcoRequest, RoutingResultV2
from .space import _bbox


def _resolve_comp_ids(board, refs):
    by_ref = {}
    for c in board.components:
        by_ref[c.id] = c.id
        if c.designator and c.designator not in by_ref:
            by_ref[c.designator] = c.id
    resolved = []
    unknowns = []
    for ref in refs or ():
        cid = by_ref.get(ref)
        if cid is None:
            unknowns.append(f"unresolved_ref:{ref}")
        elif cid not in resolved:
            resolved.append(cid)
    return resolved, unknowns


def _build_eco_request(
    session,
    *,
    eco_request: dict[str, Any] | None,
    comp_refs: list[str] | None,
    nets: list[str] | None,
    bbox: list[float] | dict[str, float] | None,
    protected_comp_refs: list[str] | None,
    protected_nets: list[str] | None,
    max_unfreeze_hops: int,
    max_unfreeze_comps: int,
    time_budget_s: float,
    populate_missing_digest: bool = False,
) -> EcoRequest:
    clamped_budget = min(max(float(time_budget_s), 0.1), 5.0)
    if eco_request is not None:
        raw = dict(eco_request)
        if populate_missing_digest and not raw.get("base_board_digest"):
            raw["base_board_digest"] = session.board_digest
        if "time_budget_s" in raw:
            raw["time_budget_s"] = min(max(float(raw["time_budget_s"]), 0.1), 5.0)
        else:
            raw["time_budget_s"] = clamped_budget
        return EcoRequest.model_validate(raw)

    window = BBox2D.from_bounds(_bbox(bbox).bounds) if bbox is not None else None
    kwargs: dict[str, Any] = {
        "target_comp_refs": list(comp_refs or ()),
        "target_nets": list(nets or ()),
        "local_window": window,
        "protected_comp_refs": list(protected_comp_refs or ()),
        "protected_nets": list(protected_nets or ()),
        "max_unfreeze_hops": max_unfreeze_hops,
        "max_unfreeze_comps": max_unfreeze_comps,
        "time_budget_s": clamped_budget,
    }
    if populate_missing_digest:
        kwargs["base_board_digest"] = session.board_digest
    return EcoRequest(**kwargs)


class EcoPlanMixin:
    def plan_eco(
        self,
        mode,
        comp_refs=None,
        nets=None,
        object_refs=None,
        bbox=None,
        intent_ids=None,
        protected_comp_refs=None,
        protected_nets=None,
        eco_request=None,
        max_unfreeze_hops=1,
        max_unfreeze_comps=12,
        time_budget_s=1.5,
        cursor=None,
        limit=20,
    ):
        if mode == "affected_nets":
            return self._eco_affected_nets(comp_refs, nets, bbox, cursor, limit)
        if mode == "removal_impact":
            return self._eco_removal_impact(object_refs, comp_refs, nets, cursor, limit)
        if mode == "derive_scope":
            return self._eco_derive_scope(
                comp_refs=comp_refs,
                nets=nets,
                bbox=bbox,
                protected_comp_refs=protected_comp_refs,
                protected_nets=protected_nets,
                eco_request=eco_request,
                max_unfreeze_hops=max_unfreeze_hops,
                max_unfreeze_comps=max_unfreeze_comps,
                time_budget_s=time_budget_s,
            )
        if mode == "preview_eco":
            return self._eco_preview(
                comp_refs=comp_refs,
                nets=nets,
                bbox=bbox,
                protected_comp_refs=protected_comp_refs,
                protected_nets=protected_nets,
                eco_request=eco_request,
                max_unfreeze_hops=max_unfreeze_hops,
                max_unfreeze_comps=max_unfreeze_comps,
                time_budget_s=time_budget_s,
            )
        raise ValueError(f"Unsupported plan_eco mode: {mode}")

    def _eco_affected_nets(self, comp_refs, nets, bbox, cursor, limit):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        poses = pose_map(board, session.placement)
        routing = getattr(session.routing, "result", session.routing)
        if routing is None:
            routing = RoutingResultV2.from_board(board)
        else:
            routing = routing.model_copy(deep=True)

        target_cids, unknowns = _resolve_comp_ids(board, comp_refs)
        target_set = set(target_cids)
        if bbox is not None:
            clip = _bbox(bbox)
            for c in board.components:
                if courtyard_world(c, poses[c.id]).intersects(clip):
                    target_set.add(c.id)

        reasons: dict[str, set[str]] = {}

        def _add(net_name: str, reason: str) -> None:
            if net_name:
                reasons.setdefault(net_name, set()).add(reason)

        for n in nets or ():
            _add(n, "explicit_net")

        comps_by_id = {c.id: c for c in board.components}
        for cid in target_set:
            comp = comps_by_id[cid]
            for p in comp.pads:
                if p.net:
                    _add(p.net, f"direct_comp:{comp.designator or comp.id}")

        # Colliding routing nets
        all_nets = ({n.name for n in board.nets} | {p.net for c in board.components for p in c.pads}) - {""}
        if target_set:
            for col_net in colliding_routing_nets(board, contract, routing, poses, target_set, all_nets):
                _add(col_net, "colliding_routing")

        # MobilityPolicy.electrical_dependencies
        for pol in contract.mobility_policies:
            pol_cid = pol.comp_id if pol.comp_id in comps_by_id else None
            if pol_cid in target_set:
                for dep in getattr(pol, "electrical_dependencies", ()) or ():
                    if dep in all_nets:
                        _add(dep, "mobility_electrical_dependency")

        # Coupled diff-pair partners
        changed = True
        while changed:
            changed = False
            for pair in (*board.diff_pairs, *contract.diff_pairs):
                if pair.positive_net in reasons or pair.negative_net in reasons:
                    for n in (pair.positive_net, pair.negative_net):
                        if n and n not in reasons:
                            _add(n, f"diff_pair_partner:{pair.name}")
                            changed = True

        items = [
            {"net": net_name, "reasons": sorted(rset)}
            for net_name, rset in sorted(reasons.items())
        ]
        return self.page(
            items, cursor, limit, "affected_nets",
            evidence_level="ELECTRICAL_CONNECTIVITY",
            assumptions=["Includes direct component nets, colliding routing nets, diff-pair partners, and mobility dependencies."],
            unknowns=unknowns,
        )

    def _eco_removal_impact(self, object_refs, comp_refs, nets, cursor, limit):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        routing = getattr(session.routing, "result", session.routing)
        if routing is None:
            routing = RoutingResultV2.from_board(board)
        else:
            routing = routing.model_copy(deep=True)

        poses = pose_map(board, session.placement)
        copper = copper_primitives(board, poses, routing)
        electrical = ElectricalConnectivityView(copper)
        dep_view = ResourceDependencyView(electrical, contract)

        comp_ids, unknowns = _resolve_comp_ids(board, comp_refs)
        comp_id_set = set(comp_ids)
        net_set = set(nets or ())
        requested_obj = set(object_refs or ())

        all_refs = sorted({obj.ref for obj in electrical.certain.copper})
        selected_refs: list[str] = []
        if requested_obj or comp_id_set or net_set:
            known_set = set(all_refs)
            for ref in sorted(requested_obj):
                if ref in known_set:
                    selected_refs.append(ref)
                else:
                    unknowns.append(f"unresolved_object_ref:{ref}")
            for obj in electrical.certain.copper:
                if obj.ref in selected_refs:
                    continue
                if net_set and obj.net in net_set:
                    selected_refs.append(obj.ref)
                elif comp_id_set and obj.endpoint and obj.endpoint[0] in comp_id_set:
                    selected_refs.append(obj.ref)
            selected_refs = sorted(set(selected_refs))
        else:
            selected_refs = all_refs

        items = []
        for ref in selected_refs:
            impact = dep_view.removal_impact(ref)
            items.append({
                "object_ref": ref,
                "explicit_users": sorted(impact.explicit_users),
                "physical_dependents": sorted(impact.physical_dependents),
                "affected_constraints": sorted(impact.affected_constraints),
            })

        return self.page(
            items, cursor, limit, "impacts",
            evidence_level="ELECTRICAL_CONNECTIVITY",
            assumptions=["Computed from ElectricalConnectivityView and ResourceDependencyView over current copper."],
            unknowns=unknowns,
        )

    def _eco_derive_scope(
        self,
        *,
        comp_refs,
        nets,
        bbox,
        protected_comp_refs,
        protected_nets,
        eco_request,
        max_unfreeze_hops,
        max_unfreeze_comps,
        time_budget_s,
    ):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        placement = session.placement.model_copy(deep=True) if session.placement is not None else None
        routing = getattr(session.routing, "result", session.routing)
        routing = routing.model_copy(deep=True) if routing is not None else None

        req = _build_eco_request(
            session,
            eco_request=eco_request,
            comp_refs=comp_refs,
            nets=nets,
            bbox=bbox,
            protected_comp_refs=protected_comp_refs,
            protected_nets=protected_nets,
            max_unfreeze_hops=max_unfreeze_hops,
            max_unfreeze_comps=max_unfreeze_comps,
            time_budget_s=time_budget_s,
            populate_missing_digest=False,
        )
        scope = derive_eco_scope(board, contract, req, placement=placement, routing=routing)
        data = scope.model_dump(mode="json")
        data.update({
            "base_board_digest": session.board_digest,
            "base_contract_digest": session.contract_digest,
            "base_rule_digest": session.rule_digest,
        })
        return self.result(
            data,
            evidence_level="EXACT_GEOMETRY",
            assumptions=["Read-only ECO scope derivation; digests are ready for cpco resume --eco-patch."],
        )

    def _eco_preview(
        self,
        *,
        comp_refs,
        nets,
        bbox,
        protected_comp_refs,
        protected_nets,
        eco_request,
        max_unfreeze_hops,
        max_unfreeze_comps,
        time_budget_s,
    ):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        placement = session.placement.model_copy(deep=True) if session.placement is not None else None
        routing = getattr(session.routing, "result", session.routing)
        routing = routing.model_copy(deep=True) if routing is not None else None

        req = _build_eco_request(
            session,
            eco_request=eco_request,
            comp_refs=comp_refs,
            nets=nets,
            bbox=bbox,
            protected_comp_refs=protected_comp_refs,
            protected_nets=protected_nets,
            max_unfreeze_hops=max_unfreeze_hops,
            max_unfreeze_comps=max_unfreeze_comps,
            time_budget_s=time_budget_s,
            populate_missing_digest=True,
        )

        started = monotonic()
        eco_res = run_controlled_eco(
            board,
            contract,
            req,
            baseline_placement=placement,
            baseline_routing=routing,
            require_base_digest=False,
            allow_placement_reopt=True,
        )
        elapsed_s = monotonic() - started
        report = eco_res.report
        unknowns: list[str] = []
        if elapsed_s > req.time_budget_s:
            unknowns.append("preview_eco_budget_exhausted")

        data = {
            "accepted": report.accepted,
            "rollback_applied": report.rollback_applied,
            "rejection_reasons": list(report.rejection_reasons),
            "unfrozen_comp_ids": list(report.unfrozen_comp_ids),
            "protected_comp_ids": list(report.protected_comp_ids),
            "disturbed_protected_comps": list(report.disturbed_protected_comps),
            "protected_route_violations": list(report.protected_route_violations),
            "regressed_intent_ids": list(report.regressed_intent_ids),
            "rerouted_nets": list(report.rerouted_nets),
            "before_summary": report.before_summary,
            "after_summary": report.after_summary,
            "elapsed_ms": report.elapsed_ms,
        }
        return self.result(
            data,
            status="partial" if unknowns else "ok",
            evidence_level="EXACT_GEOMETRY",
            assumptions=["Dry-run ECO executed on private deep copies; session and disk files are untouched."],
            unknowns=unknowns,
        )
