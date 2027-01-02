"""Read-only projections of the physical audit, router evidence and release gate."""

from collections import defaultdict
import json

from .._geometry import pad_center_world
from ..eval.auditor import _DEFECT_FIELDS, _defect_references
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
    refs = {source.get(key) for key in ("comp_ref", "comp_id", "cap_ref", "target_ic", "anchor_ref", "designator")}
    for key in ("members", "targets", "flow_chain", "locked_layers", "target_refs"):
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

    if intent_id:
        refs = set()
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
    unknowns = [f"intent:{status}"] if status in {"NOT_FOUND", "UNVERIFIED"} else []
    if metrics.get("frozen_by_solver"):
        unknowns.append("solver_freeze_count_only_no_component_attribution")
    return dict(status=status, source_parameters=_ordered(sources), residual=_ordered(selected), violations=violations,
                mobility=policies, placement_metrics=metrics,
                blocking_reasons=sorted(reasons | {v["category"] for v in violations})), unknowns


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
        if mode == "residuals":
            data = dict(decoupling=_ordered([r.model_dump(mode="json") for r in audit.decoupling_reports]),
                        diff_pairs=_ordered([r.model_dump(mode="json") for r in audit.diff_pair_reports]),
                        placement_metrics=getattr(session.placement, "metrics", {}))
            data.update({field: _ordered(getattr(audit, field)) for field in _POLICY_FIELDS})
            unknowns = [f"length_uncertain:{r.constraint_id}" for r in audit.decoupling_reports if r.length_uncertain]
            return self.group_page(data, ["decoupling", "diff_pairs", *_POLICY_FIELDS], cursor, limit,
                                   unknowns=sorted(unknowns), evidence_level="ELECTRICAL_CONNECTIVITY")
        if mode == "explain_intent":
            if intent_id and constraint_id and intent_id != constraint_id:
                raise ValueError("intent_id and constraint_id must refer to the same constraint")
            data, unknowns = _trace(session, self.components, audit, intent_id or constraint_id, comp_ref)
            return self.group_page(data, ["source_parameters", "residual", "violations"], cursor, limit,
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
