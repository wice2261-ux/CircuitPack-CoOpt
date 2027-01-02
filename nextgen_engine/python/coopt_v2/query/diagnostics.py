"""Read-only projections of the physical audit, router evidence and release gate."""

from collections import defaultdict
import json

from .._geometry import pad_center_world
from ..adapters._intent_primitives import compile_primitive
from ..eval.auditor import _DEFECT_FIELDS, _defect_references
from ..protocol.rules import resolve_effective_rules
from ..waivers import bottom_exemptions
from .components import mobility

_POLICY_FIELDS = ("layer_policy_violations", "board_edge_violations", "rigid_drift_violations")


def _ordered(rows):
    return sorted(rows, key=lambda row: json.dumps(row, sort_keys=True))


def _violations(audit):
    rows = []

    def add(tier, category, detail, refs):
        rows.append(dict(severity=f"Tier-{tier}", category=category, detail=detail, refs=sorted(set(refs))))

    if not audit.pin_net_invariant:
        add(0, "pin_net_invariant", False, [])
    for field in _DEFECT_FIELDS:
        for entry in getattr(audit, field):
            add(int(field in _POLICY_FIELDS), field, entry, _defect_references(entry))
    for ref in audit.unconnected_endpoints:
        add(1, "unconnected_endpoint", ref, [ref])
    for item in audit.decoupling_reports:
        for check in ("geom_pass", "routed_pass"):
            if not getattr(item, check):
                add(1, f"decoupling_{check}", item.model_dump(mode="json"), [item.cap_ref, item.target_ic])
    for pair in audit.diff_pair_reports:
        refs = [pair.positive_net, pair.negative_net]
        for check in ("via_pass", "flow_chain_pass"):
            if not getattr(pair, check):
                add(1, f"diff_pair_{check}", pair.model_dump(mode="json"), refs)
        for check in ("polarity_crossings", "bypass_violations"):
            for entry in getattr(pair, check):
                add(1, f"diff_pair_{check}", entry, refs)
        for crossing in pair.projection_crossings:
            add(2, "projection_crossing", crossing, refs)
    for entry in audit.ambiguities:
        add(2, "ambiguity", entry, [])
    return sorted(rows, key=lambda r: (r["severity"], r["category"], r["refs"], json.dumps(r["detail"], sort_keys=True)))


def _object_index(session, components):
    index = defaultdict(list)

    def register(ids, kind, ref, net, layer, x, y):
        row = dict(object_kind=kind, ref=ref, net=net, layer_id=layer, x_mm=x, y_mm=y)
        for key in set(ids):
            if key:
                index[key].append(row)

    for comp in components:
        register([comp.id, comp.designator], "component", comp.designator, "", comp.layer_id, comp.x_mm, comp.y_mm)
        for pad in comp.pads:
            center = pad_center_world(pad, comp)
            ref = f"{comp.designator}.{pad.pad_number}"
            ids = [ref, pad.pad_id, f"{comp.id}.{pad.pad_number}"]
            if pad.pad_id:
                ids.extend([comp.id + pad.pad_id, f"{comp.id}:{pad.pad_id}", f"{ref}/{pad.pad_id}"])
            layer = comp.layer_id if pad.layer_id in (1, 2) and not pad.is_through_hole else pad.layer_id
            register(ids, "pad", ref, pad.net, layer, center.x, center.y)
    board = session.board.with_placed_regions(session.placement, session.contract)
    for region in board.geometry_regions:
        point = region.polygon.representative_point()
        kind = "pour" if region.kind == "copper_zone" else region.kind
        if region.feature_role == "derived_teardrop" or region.region_id.startswith("cpco_td_"):
            kind = "teardrop"
        register([region.region_id], kind, region.region_id, region.net,
                 next(iter(region.layer_ids), None), point.x, point.y)
    routing = getattr(session.routing, "result", session.routing)
    for field in ("tracks", "vias"):
        # A route can override source copper by ID, including generated stitching and guard features.
        objects = {obj.id: obj for obj in getattr(board, field)}
        objects.update((obj.id, obj) for obj in getattr(routing, field, []))
        for obj in objects.values():
            if field == "tracks":
                register([obj.id], "track", obj.id, obj.net, obj.layer_id, obj.start_x_mm, obj.start_y_mm)
            else:
                layers = obj.layer_ids or obj.conductive_span or board.active_copper_layers
                register([obj.id], "via", obj.id, obj.net, next(iter(layers), None), obj.x_mm, obj.y_mm)
    return index


def _native_ids(item):
    if isinstance(item, str):
        return [item]
    if not isinstance(item, dict):
        raise ValueError("Expected a native DRC item or object ID")
    ids = []
    for key in ("refs", "object_ids", "objects", "obj1", "obj2", "object_id", "objectId", "id"):
        if key == "id" and ids:
            break
        value = item.get(key)
        for ref in value if isinstance(value, list) else [value]:
            if isinstance(ref, dict):
                ref = ref.get("object_id") or ref.get("id") or ref.get("ref")
            if ref:
                ids.append(str(ref))
    return list(dict.fromkeys(ids))


def _component_refs(source):
    fields = ("comp_ref", "comp_id", "cap_ref", "target_ic", "anchor_ref", "designator", "owner_ref")
    refs = {source.get(key) for key in fields}
    for key in ("members", "targets", "flow_chain", "locked_layers", "target_refs", "subject_refs", "object_refs"):
        refs.update(source.get(key, []))
    for endpoint in [source.get("cap_endpoint"), source.get("target_endpoint"),
                     *source.get("endpoint_refs", []), *source.get("stages", [])]:
        if endpoint:
            refs.update([endpoint.get("comp_id"), endpoint.get("designator")])
    return refs - {None, ""}


def _matches_report(kind, source, report):
    if kind == "diff_pairs":
        return source["name"] == report.get("pair_name")
    if kind != "decoupling" or "cap_ref" not in report:
        return False
    if source.get("intent_id"):
        return source["intent_id"] == report["constraint_id"]
    cap, target = source.get("cap_endpoint") or {}, source.get("target_endpoint") or {}
    return (source["cap_ref"] or cap.get("designator"), source["target_ic"] or target.get("designator"),
            target.get("pad_number") or source["target_pin"], source["power_net"]) == (
                report["cap_ref"], report["target_ic"], report["target_pin"], report["power_net"])


def _trace(session, components, audit, intent_id, comp_ref):
    if not intent_id and not comp_ref:
        raise ValueError("explain_intent requires intent_id, constraint_id or comp_ref")
    aliases = {key: c for c in components for key in (c.id, c.designator)}
    refs = {comp_ref} if comp_ref else set()
    if comp_ref in aliases:
        refs.update([aliases[comp_ref].id, aliases[comp_ref].designator])
    component_nets = {pad.net for pad in aliases[comp_ref].pads if pad.net} if comp_ref in aliases else set()
    sources = []
    reports = [r.model_dump(mode="json") for r in [*audit.decoupling_reports, *audit.diff_pair_reports]]
    selected = [r for r in reports if (intent_id and r["constraint_id"] == intent_id)
                or (not intent_id and refs.intersection(_component_refs(r)))]
    categories = set()
    for kind, values in session.contract.model_dump(mode="json").items():
        if kind == "intent_meta":
            values = list(values.values())
        for source in values if isinstance(values, list) else [values]:
            if not isinstance(source, dict):
                continue
            linked = [r for r in reports if _matches_report(kind, source, r)]
            ids = {source.get(k) for k in ("intent_id", "pack_id", "hint_id", "waiver_id", "name")}
            if intent_id:
                if intent_id not in ids and not any(r["constraint_id"] == intent_id for r in linked):
                    continue
            elif not (refs.intersection(_component_refs(source))
                      or (kind == "diff_pairs" and component_nets.intersection(
                          [source["positive_net"], source["negative_net"]]))
                      or (kind == "net_classes" and component_nets.intersection(source["nets"]))):
                continue
            sources.append(dict(kind=kind, parameters=source))
            selected.extend(r for r in linked if r not in selected)
            if kind == "spatial_locks":
                categories.add({"fixed": "fixed_comp_violations", "board_edge": "board_edge_violations",
                                "forbid_zone": "component_keepout_violations"}[source["lock_type"]])
            elif kind == "module_groups":
                categories.add("rigid_drift_violations")
            elif kind == "layer_policy":
                categories.add("layer_policy_violations")
            elif kind == "component_keepouts":
                categories.update(["component_keepout_violations", "copper_keepout_violations"])
            elif kind == "net_classes":
                categories.update(["track_width_violations", "copper_clearance_violations"])

    source_ids = {s["parameters"].get("intent_id") for s in sources} - {None, ""}
    evaluations = []
    for e in audit.intent_evaluations:
        members = _component_refs(e.target) | set(e.violated_refs) | set(e.frozen_by_solver)
        if (intent_id and e.intent_id == intent_id) or (
            not intent_id and (e.intent_id in source_ids or refs.intersection(members))
        ):
            evaluations.append(e.model_dump(mode="json"))
    if intent_id:
        refs = set()
        for e in evaluations:
            refs.update(_component_refs(e["target"]))
            refs.update(e["violated_refs"])
            refs.update(e["frozen_by_solver"])
        for source in sources:
            refs.update(_component_refs(source["parameters"]))
            if source["kind"] == "module_groups":
                refs.add(source["parameters"]["pack_id"])
            if source["kind"] == "net_classes":
                refs.update(source["parameters"]["nets"])
        for report in selected:
            refs.update(_component_refs(report))
    matched = {aliases[r].id: aliases[r] for r in refs if r in aliases}
    for c in matched.values():
        refs.update([c.id, c.designator])
        refs.update(f"{c.designator}.{p.pad_number}" for p in c.pads)
    refs.update(r.region_id for r in session.board.geometry_regions if r.bound_comp_id in matched)
    policies = {c.designator: mobility(session, c) for _, c in sorted(matched.items())}
    reasons = {reason for p in policies.values() for reason in p["fixed_reasons"]}
    violations = []
    for row in _violations(audit):
        if intent_id and row["category"] not in categories:
            continue
        detail = row["detail"] if isinstance(row["detail"], dict) else {}
        if (refs.intersection(row["refs"]) or intent_id in row["refs"]
                or refs.intersection(detail.get("nets", ())) or detail.get("net") in refs
                or (intent_id and row["category"] == "layer_policy_violations")):
            violations.append(row)
    failed = any(row["severity"] != "Tier-2" for row in violations)
    unknown = False
    for r in selected:
        if "geom_pass" in r:
            failed |= not r["geom_pass"] or (not r["length_uncertain"] and not r["routed_pass"])
            unknown |= r["length_uncertain"]
        else:
            failed |= not r["via_pass"] or not r["flow_chain_pass"] or bool(
                r["unconnected_endpoints"] or r["polarity_crossings"] or r["bypass_violations"]
                or r["same_layer_copper_conflicts"])
            unknown |= not r["total_endpoints"]
    status = "UNVERIFIED"
    if failed:
        status = "VIOLATED"
    elif not (sources or selected or policies or violations):
        status = "NOT_FOUND"
    elif not unknown and (selected or categories.intersection({
        "layer_policy_violations", "board_edge_violations", "fixed_comp_violations", "rigid_drift_violations"
    })):
        status = "SATISFIED"
    metrics = getattr(session.placement, "metrics", {})
    # Keep all measurements for a component, projecting the most severe row for convenience.
    priority = ("CONFLICTED", "VIOLATED", "PARTIALLY_SATISFIED", "UNSUPPORTED", "UNVERIFIED", "SATISFIED")
    evaluations.sort(key=lambda e: (priority.index(e["status"]), e["intent_id"]))
    primary = evaluations[0] if evaluations else {}
    status = primary.get("status", status)
    frozen = set(metrics.get("frozen_comp_ids", []))
    if "frozen_comp_ids" not in metrics:
        frozen.update(i for e in evaluations for i in e["frozen_by_solver"])
    for cid, part in matched.items():
        policies[part.designator]["frozen_by_solver"] = cid in frozen
    reasons.update(reason for e in evaluations for reason in e["blocking_reasons"])
    unknowns = [f"intent:{status}"] if status in {"NOT_FOUND", "UNVERIFIED"} else []
    if metrics.get("frozen_by_solver") and "frozen_comp_ids" not in metrics:
        unknowns.append("solver_freeze_count_only_no_component_attribution")
    return dict(status=status, source_parameters=_ordered(sources), residual=_ordered(selected), violations=violations,
                mobility=policies, placement_metrics=metrics, intent_evaluations=evaluations,
                frozen_by_solver=sorted(frozen.intersection(matched)),
                consumers=list(dict.fromkeys(c for e in evaluations for c in e["consumers"])),
                measured=primary.get("measured", {}), target=primary.get("target", {}),
                residual_mm=primary.get("residual_mm"), violated_refs=primary.get("violated_refs", []),
                blocking_reasons=sorted(reasons | {v["category"] for v in violations})), unknowns


def _infeasible(session, audit):
    """Report conflicting observations separately from any full-model proof."""
    board, contract = session.board, session.contract
    metrics = getattr(session.placement, "metrics", {})
    feedback = getattr(session.routing, "feedback", None)
    timeout_ids = [w.witness_id for w in feedback.witnesses if w.kind == "solver_timeout"] if feedback else []
    causes = [key for key in ("polish_active", "frozen_comp_ids", "solver_timeout") if metrics.get(key)]
    timeout = timeout_ids or (feedback and feedback.failure_counts_by_code.get("solver_timeout"))
    if timeout and "solver_timeout" not in causes:
        causes.append("solver_timeout")
    cores = []

    def add(kind, strength, reason, intent_id="", refs=()):
        cores.append(dict(kind=kind, strength=strength, reason=reason, intent_id=intent_id, refs=sorted(refs)))

    for conflict in resolve_effective_rules(board, contract).rule_conflicts:
        add("rule_conflict", "H0", conflict)
    for e in audit.intent_evaluations:
        if e.strength in {"H0", "H1"} and e.status in {"VIOLATED", "CONFLICTED"}:
            add(e.kind, e.strength, e.status, e.intent_id, e.violated_refs)

    # Reuse the compiler's canonical component/group expansion and pitch checks on imported contracts.
    trial = contract.model_copy(deep=True)
    for item in contract.intents:
        try:
            compile_primitive(board, trial, item)
        except ValueError as exc:
            add(item.kind, "H0" if "H0_RULE_CONFLICT" in str(exc) else item.strength, str(exc), item.intent_id)

    refs = {r: c.id for c in board.components for r in (c.id, c.designator)}
    fixed = {c.id for c in board.components if c.locked}
    fixed.update(refs.get(s.comp_ref) for s in contract.spatial_locks if s.lock_type == "fixed")
    fixed.update(refs.get(p.comp_ref) for p in contract.mobility_policies if p.mode == "fixed")
    policy = contract.layer_policy
    exempt = bottom_exemptions(board, contract, refs)
    layers = {refs.get(r, r): layer for r, layer in policy.locked_layers.items()}
    for cid, layer in layers.items():
        if policy.policy == "top_only" and layer == "BOTTOM" and cid not in exempt:
            add("layer_policy", policy.strength, "top_only conflicts with BOTTOM lock", policy.intent_id, [cid])
    parts = {c.id: c for c in board.components if c.id in fixed}
    for cid, c in parts.items():
        layer = layers.get(cid, "TOP" if policy.policy == "top_only" and cid not in exempt else c.layer)
        if layer != c.layer:
            add("layer_policy", policy.strength, "Fixed component on prohibited layer", policy.intent_id, [cid])
    for p in contract.mobility_policies:
        part = parts.get(refs.get(p.comp_ref))
        if part and p.allowed_translation_region:
            x, y, u, v = p.allowed_translation_region.bounds
            if not (x <= part.x_mm <= u and y <= part.y_mm <= v):
                add("mobility_policy", p.strength, "Fixed outside translation region", p.intent_id, [part.id])
    for violation in audit.component_keepout_violations:
        cid = violation["comp_id"]
        if cid in fixed:
            add("fixed_keepout", "H0", "Fixed component inside keepout", violation["region_id"], [cid])
    for e in audit.intent_evaluations:
        if e.kind == "region_constraint" and e.status == "VIOLATED":
            affected = fixed.intersection(refs.get(r, r) for r in e.violated_refs)
            if affected:
                add(e.kind, e.strength, "Fixed component violates region", e.intent_id, affected)

    return dict(conflict_cores=_ordered(cores), non_global_causes=causes,
                global_infeasibility_proven=not causes and metrics.get("global_infeasibility_proven") is True,
                polish_active=bool(metrics.get("polish_active")), frozen_comp_ids=metrics.get("frozen_comp_ids", []),
                solver_timeout_witness_ids=sorted(timeout_ids))


class DiagnosticsMixin:
    def inspect_diagnostics(self, mode="violations", intent_id=None, comp_ref=None, native_drc_items=None,
                            cursor=None, limit=20, constraint_id=None):
        session = self.session
        if mode == "native_drc":
            summary = session.native_drc_summary or {}
            items = native_drc_items
            if items is None:
                items = summary.get("items", summary.get("native_drc_items",
                                    summary.get("violations", summary.get("affected_refs"))))
            if items is None:
                return self.result({"items": []}, unknowns=["no_native_drc_items_attached"], evidence_level="UNVERIFIED")
            if not isinstance(items, list):
                raise ValueError("native_drc_items must be a list")
            index = _object_index(session, self.components)
            rows, unknowns = [], set()
            for item in items:
                objects = []
                ids = _native_ids(item)
                if not ids:
                    unknowns.add("native_drc_item_missing_object_ids")
                for key in ids:
                    matches = index.get(key, [])
                    if not matches:
                        unknowns.add(f"unmapped_object_id:{key}")
                    elif len(matches) > 1:
                        unknowns.add(f"ambiguous_object_id:{key}")
                    objects.extend(dict(object_id=key, **row) for row in _ordered(matches))
                rows.append(dict(item=item, objects=objects))
            return self.page(_ordered(rows), cursor, limit, "items", unknowns=sorted(unknowns))

        audit = session.ensure_audit()
        if mode == "violations":
            tier0, tier1 = audit.lexicographic_key()[:2]
            summary = dict(tier0=tier0, tier1=tier1, connected_endpoints=audit.connected_endpoints,
                           total_endpoints=audit.total_endpoints)
            return self.page(_violations(audit), cursor, limit, "violations", {"summary": summary},
                             unknowns=sorted(audit.unverified_manufacturing_checks))
        if mode == "hotspot":
            feedback = getattr(session.routing, "feedback", None)
            data = dict(unrouted_nets=sorted(audit.unrouted_nets),
                        unconnected_endpoints=sorted(audit.unconnected_endpoints),
                        witnesses=_ordered([w.model_dump(mode="json") for w in feedback.witnesses]) if feedback else [],
                        diff_pair_diagnostics=_ordered(feedback.diff_pair_diagnostics) if feedback else [],
                        failure_counts_by_code=feedback.failure_counts_by_code if feedback else {})
            return self.group_page(data, ["unrouted_nets", "unconnected_endpoints", "witnesses", "diff_pair_diagnostics"],
                                   cursor, limit, evidence_level="ELECTRICAL_CONNECTIVITY",
                                   unknowns=[] if feedback else ["no_routing_feedback_attached"])
        if mode == "infeasible":
            data = _infeasible(session, audit)
            return self.group_page(data, ["conflict_cores"], cursor, limit, evidence_level="MODEL_BASED_ESTIMATE",
                                   assumptions=["Local conflicts and audit failures alone do not prove infeasibility."])
        if mode == "residuals":
            data = dict(decoupling=_ordered([r.model_dump(mode="json") for r in audit.decoupling_reports]),
                        diff_pairs=_ordered([r.model_dump(mode="json") for r in audit.diff_pair_reports]),
                        placement_metrics=getattr(session.placement, "metrics", {}))
            data["intent_evaluations"] = _ordered([e.model_dump(mode="json") for e in audit.intent_evaluations])
            for key in ("frozen_comp_ids", "unfrozen_comp_ids", "residual_intent_ids"):
                data[key] = data["placement_metrics"].get(key, [])
            data.update({field: _ordered(getattr(audit, field)) for field in _POLICY_FIELDS})
            unknowns = [f"length_uncertain:{r.constraint_id}" for r in audit.decoupling_reports if r.length_uncertain]
            return self.group_page(data, ["decoupling", "diff_pairs", "intent_evaluations", *_POLICY_FIELDS], cursor, limit,
                                   unknowns=sorted(unknowns), evidence_level="ELECTRICAL_CONNECTIVITY")
        if mode == "explain_intent":
            if intent_id and constraint_id and intent_id != constraint_id:
                raise ValueError("intent_id and constraint_id must refer to the same constraint")
            data, unknowns = _trace(session, self.components, audit, intent_id or constraint_id, comp_ref)
            return self.group_page(data, ["intent_evaluations", "source_parameters", "residual", "violations"], cursor, limit,
                                   unknowns=unknowns, evidence_level="UNVERIFIED" if data["status"] in
                                   {"UNVERIFIED", "NOT_FOUND"} else "ELECTRICAL_CONNECTIVITY")
        raise ValueError(f"Unknown diagnostics mode: {mode}")

    def check_release_readiness(self, run_validate=None, run_native_drc=None):
        from cpco.orchestrator.coopt import evaluate_release_gate

        session = self.session
        audit = session.ensure_audit()
        data = evaluate_release_gate(
            audit, session.validation_summary, session.native_drc_summary,
            run_validate=session.run_validate if run_validate is None else run_validate,
            run_native_drc=session.run_native_drc if run_native_drc is None else run_native_drc,
        )
        data.update(manufacturing_status=audit.manufacturing_status,
                    unverified_manufacturing_checks=sorted(audit.unverified_manufacturing_checks))
        baseline = session.baseline_audit
        if baseline is not None:
            diff = audit.compare_defects(baseline).model_dump(mode="json")
            tier0, tier1 = audit.lexicographic_key()[:2]
            old0, old1 = baseline.lexicographic_key()[:2]
            data["defect_delta"] = dict(
                tier0_delta=tier0 - old0, tier1_delta=tier1 - old1,
                connected_endpoints_delta=audit.connected_endpoints - baseline.connected_endpoints,
                new_defects=diff["new"], resolved_defects=diff["resolved"], worsened_defects=diff["worsened"],
            )
        unknowns = [r for r in data["blocking_reasons"] if "unverified" in r or "not_verified" in r
                    or "unavailable" in r or "uncertain" in r]
        return self.result(data, unknowns=sorted(set(unknowns + audit.unverified_manufacturing_checks)),
                           evidence_level="UNVERIFIED" if unknowns else "ELECTRICAL_CONNECTIVITY")
