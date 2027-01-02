"""Domain-specific engineering analysis queries (Q09 analyze_domain)."""

from __future__ import annotations

from collections import defaultdict
from math import hypot
import re
from statistics import mean
from typing import Any

from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

from cpco.pack.clustering import is_ground_net, is_power_net

from .._geometry import courtyard_world, pad_center_world
from ..eval.copper import copper_primitives
from ..eval._intent_eval import primitive_evaluation
from ..eval.views import ElectricalConnectivityView, RoutedLengthView
from ..planner.placement import pose_map
from ..plugins import default_registry, extract_confirmed_stackup
from ..protocol import DiffPairV2Constraint, RoutingResultV2, TestAccess

_CAP_RE = re.compile(r"^(?:C|CP)\d", re.IGNORECASE)
_RF_TAG_RE = re.compile(r"(?:rf|ant|antenna|clk|clock|xtal|osc|ble|wifi|gps|lora|2\.4g|5g|50ohm)", re.IGNORECASE)


def _comp_lookup(components):
    by_id = {c.id: c for c in components}
    by_ref = {}
    for c in components:
        by_ref[c.id] = c
        if c.designator and c.designator not in by_ref:
            by_ref[c.designator] = c
    return by_id, by_ref


def _resolve_filter_comps(components, comp_refs):
    if comp_refs is None:
        return None, []
    _, by_ref = _comp_lookup(components)
    matched = set()
    unknowns = []
    for ref in comp_refs:
        comp = by_ref.get(ref)
        if comp is None:
            unknowns.append(f"unresolved_ref:{ref}")
        else:
            matched.add(comp.id)
    return matched, unknowns


def _pad_point(comp, pose, pad_number=None, net=None, pad_id=None):
    candidates = []
    for p in comp.pads:
        if pad_id and p.pad_id != pad_id:
            continue
        if pad_number is not None and p.pad_number != str(pad_number):
            continue
        if net is not None and p.net != net:
            continue
        candidates.append(pad_center_world(p, pose))
    if candidates:
        return candidates[0]
    if comp.pads:
        return pad_center_world(comp.pads[0], pose)
    return Point(pose.x_mm, pose.y_mm)


def _routing_for_session(session):
    routing = getattr(session.routing, "result", session.routing)
    if routing is None:
        return RoutingResultV2.from_board(session.board)
    return routing


def _infer_ground_net(board, contract):
    for gd in contract.ground_domains:
        if gd.ground_net:
            return gd.ground_net
    for rr in contract.return_references:
        if rr.reference_net:
            return rr.reference_net
    for n in board.nets:
        if (n.net_type or "").lower() == "ground" or is_ground_net(n.name):
            return n.name
    for c in board.components:
        for p in c.pads:
            if p.net and is_ground_net(p.net):
                return p.net
    return "GND"


def _resolve_plugin(domain: str, plugin_name: str | None = None):
    reg = default_registry()
    if plugin_name:
        plugin = reg.get(plugin_name)
        if plugin is None:
            raise ValueError(f"Unknown analysis plugin: {plugin_name}")
        return plugin
    plugins = reg.for_domain(domain)
    if not plugins:
        raise ValueError(f"No analysis plugin registered for domain: {domain}")
    return plugins[0]


class DomainAnalysisMixin:
    def analyze_domain(
        self,
        mode,
        comp_refs=None,
        nets=None,
        intent_id=None,
        reference_net=None,
        endpoints=None,
        rows=None,
        cols=None,
        confirmed_stackup=None,
        freq_ghz=None,
        target_z0_ohm=None,
        power_w_by_ref=None,
        theta_ja_by_ref=None,
        max_temp_c_by_ref=None,
        sink_currents_a=None,
        source_ref=None,
        ambient_temp_c=None,
        max_ir_drop_mv=None,
        obstacles=None,
        component_models=None,
        board_thickness_mm=None,
        min_clearance_mm=None,
        probe_side=None,
        min_probe_pitch_mm=None,
        min_pad_diameter_mm=None,
        plugin_name=None,
        cursor=None,
        limit=20,
    ):
        if mode == "decoupling":
            return self._domain_decoupling(comp_refs, nets, intent_id, cursor, limit)
        if mode == "loop":
            return self._domain_loop(comp_refs, nets, intent_id, endpoints, cursor, limit)
        if mode == "diff_pair":
            return self._domain_diff_pair(nets, intent_id, confirmed_stackup, cursor, limit)
        if mode == "return_path":
            return self._domain_return_path(nets, intent_id, reference_net, cursor, limit)
        if mode == "thermal":
            return self._domain_thermal(
                comp_refs, intent_id, power_w_by_ref, theta_ja_by_ref, max_temp_c_by_ref,
                ambient_temp_c, board_thickness_mm, plugin_name, cursor, limit,
            )
        if mode == "array":
            return self._domain_array(comp_refs, intent_id, rows, cols, cursor, limit)
        if mode == "rf":
            return self._domain_rf(
                comp_refs, nets, intent_id, freq_ghz, target_z0_ohm, confirmed_stackup,
                plugin_name, cursor, limit,
            )
        if mode == "impedance":
            return self._domain_impedance(
                nets, confirmed_stackup, target_z0_ohm, plugin_name, cursor, limit,
            )
        if mode == "pdn":
            return self._domain_pdn(
                nets, source_ref, sink_currents_a, ambient_temp_c, max_ir_drop_mv,
                confirmed_stackup, board_thickness_mm, plugin_name, cursor, limit,
            )
        if mode == "assembly_3d":
            return self._domain_assembly_3d(
                comp_refs, obstacles, component_models, board_thickness_mm,
                min_clearance_mm, plugin_name, cursor, limit,
            )
        if mode == "dft":
            return self._domain_dft(
                nets, intent_id, probe_side, min_probe_pitch_mm, min_pad_diameter_mm,
                cursor, limit,
            )
        raise ValueError(f"Unsupported analyze_domain mode: {mode}")

    def _domain_decoupling(self, comp_refs, nets, intent_id, cursor, limit):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        poses = pose_map(board, session.placement)
        routing = _routing_for_session(session)
        by_id, by_ref = _comp_lookup(board.components)
        filter_ids, unknowns = _resolve_filter_comps(board.components, comp_refs)
        net_set = set(nets) if nets is not None else None

        copper = copper_primitives(board, poses, routing)
        electrical = ElectricalConnectivityView(copper)
        length_view = RoutedLengthView(electrical)

        items: list[dict[str, Any]] = []
        declared_cap_ids: set[str] = set()
        for idx, dec in enumerate(contract.decoupling):
            rule_id = getattr(dec, "intent_id", None) or f"decoupling:{idx}"
            if intent_id is not None and rule_id != intent_id:
                continue
            cap = by_ref.get(dec.cap_ref)
            ic = by_ref.get(dec.target_ic)
            if cap is not None:
                declared_cap_ids.add(cap.id)
            if filter_ids is not None:
                c_ids = {c.id for c in (cap, ic) if c is not None}
                if not (c_ids & filter_ids):
                    continue
            if net_set is not None and dec.power_net not in net_set:
                continue

            geom_dist = None
            routed_len = None
            if cap is not None and ic is not None:
                cap_pt = _pad_point(
                    cap, poses[cap.id],
                    pad_number=dec.cap_endpoint.pad_number if dec.cap_endpoint else None,
                    net=dec.power_net or None,
                    pad_id=dec.cap_endpoint.pad_id if dec.cap_endpoint else None,
                )
                ic_pt = _pad_point(
                    ic, poses[ic.id],
                    pad_number=dec.target_pin or (dec.target_endpoint.pad_number if dec.target_endpoint else None),
                    net=dec.power_net or None,
                    pad_id=dec.target_endpoint.pad_id if dec.target_endpoint else None,
                )
                geom_dist = round(cap_pt.distance(ic_pt), 4)
                if dec.cap_endpoint is not None and dec.target_endpoint is not None:
                    measured = length_view.measure(dec.cap_endpoint, dec.target_endpoint)
                    if measured.length_mm is not None:
                        routed_len = round(measured.length_mm, 4)

            max_d = dec.max_dist_mm
            items.append({
                "intent_id": rule_id,
                "cap_ref": dec.cap_ref,
                "target_ic": dec.target_ic,
                "target_pin": dec.target_pin,
                "power_net": dec.power_net,
                "pad_geom_dist_mm": geom_dist,
                "routed_path_len_mm": routed_len,
                "max_dist_mm": max_d,
                "geom_pass": (geom_dist <= max_d + 1e-6) if geom_dist is not None else None,
                "routed_pass": (routed_len <= max_d + 1e-6) if routed_len is not None else None,
            })

        # Candidate unpaired power capacitors
        unpaired: list[dict[str, Any]] = []
        for comp in sorted(board.components, key=lambda c: (c.designator, c.id)):
            if comp.id in declared_cap_ids:
                continue
            if filter_ids is not None and comp.id not in filter_ids:
                continue
            is_cap = bool(_CAP_RE.match(comp.designator or "")) or (getattr(comp, "role", "") or "").lower() in {"decoupling", "capacitor"}
            if not is_cap:
                continue
            pad_nets = {p.net for p in comp.pads if p.net}
            gnd_nets = [n for n in pad_nets if is_ground_net(n)]
            pwr_nets = [n for n in pad_nets if not is_ground_net(n) and is_power_net(n)]
            if gnd_nets and pwr_nets:
                if net_set is not None and not (set(pwr_nets) & net_set):
                    continue
                unpaired.append({
                    "comp_id": comp.id,
                    "designator": comp.designator,
                    "power_nets": sorted(pwr_nets),
                    "ground_nets": sorted(gnd_nets),
                })

        return self.page(
            items, cursor, limit, "decoupling",
            data={"unpaired_power_caps": unpaired},
            evidence_level="EXACT_GEOMETRY",
            assumptions=["Pad geometric distance is Euclidean between pad centers; routed length requires routed copper."],
            unknowns=unknowns,
        )

    def _domain_loop(self, comp_refs, nets, intent_id, endpoints, cursor, limit):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        poses = pose_map(board, session.placement)
        routing = _routing_for_session(session)
        _, by_ref = _comp_lookup(board.components)
        filter_ids, unknowns = _resolve_filter_comps(board.components, comp_refs)
        net_set = set(nets) if nets is not None else None

        tracks_by_net: dict[str, list[Any]] = defaultdict(list)
        vias_by_net: dict[str, list[Any]] = defaultdict(list)
        for t in routing.tracks:
            if t.net:
                tracks_by_net[t.net].append(t)
        for v in routing.vias:
            if v.net:
                vias_by_net[v.net].append(v)

        def _measure_loop(loop_id: str, ep_specs: list[dict[str, Any]], max_l1: float | None = None,
                          max_vias: int | None = None, prefer_same_side: bool | None = None) -> dict[str, Any]:
            pts: list[tuple[float, float]] = []
            layers: set[str] = set()
            loop_nets: set[str] = set()
            resolved_eps: list[dict[str, Any]] = []
            for ep in ep_specs:
                ref = ep.get("comp_ref", "")
                comp = by_ref.get(ref)
                if comp is None:
                    unknowns.append(f"unresolved_ref:{ref}")
                    continue
                pose = poses[comp.id]
                layers.add(pose.layer)
                pt = _pad_point(comp, pose, pad_number=ep.get("pad_number"), net=ep.get("net"))
                pts.append((pt.x, pt.y))
                if ep.get("net"):
                    loop_nets.add(ep["net"])
                else:
                    for p in comp.pads:
                        if p.net and (ep.get("pad_number") is None or p.pad_number == str(ep.get("pad_number"))):
                            loop_nets.add(p.net)
                resolved_eps.append({"comp_ref": comp.designator or comp.id, "x_mm": round(pt.x, 4), "y_mm": round(pt.y, 4), "layer": pose.layer})

            perimeter_l1 = 0.0
            span_x = 0.0
            span_y = 0.0
            bbox_area = 0.0
            if len(pts) >= 2:
                for i in range(len(pts)):
                    a = pts[i]
                    b = pts[(i + 1) % len(pts)]
                    perimeter_l1 += abs(a[0] - b[0]) + abs(a[1] - b[1])
                xs, ys = zip(*pts)
                span_x = max(xs) - min(xs)
                span_y = max(ys) - min(ys)
                bbox_area = span_x * span_y

            routed_len = 0.0
            via_count = 0
            has_tracks = False
            for net in loop_nets:
                for t in tracks_by_net.get(net, ()):
                    has_tracks = True
                    routed_len += hypot(t.end_x_mm - t.start_x_mm, t.end_y_mm - t.start_y_mm)
                via_count += len(vias_by_net.get(net, ()))

            return {
                "intent_id": loop_id,
                "endpoints": resolved_eps,
                "nets": sorted(loop_nets),
                "perimeter_l1_mm": round(perimeter_l1, 4),
                "span_x_mm": round(span_x, 4),
                "span_y_mm": round(span_y, 4),
                "bbox_area_proxy_mm2": round(bbox_area, 4),
                "same_side": len(layers) <= 1,
                "routed_length_mm": round(routed_len, 4) if has_tracks else None,
                "via_count": via_count if has_tracks else 0,
                "max_perimeter_l1_mm": max_l1,
                "max_vias": max_vias,
                "prefer_same_side": prefer_same_side,
            }

        items: list[dict[str, Any]] = []
        if endpoints:
            ep_specs = []
            for ep in endpoints:
                if isinstance(ep, str):
                    ep_specs.append({"comp_ref": ep})
                elif isinstance(ep, dict):
                    ep_specs.append(ep)
            items.append(_measure_loop("ad_hoc_loop", ep_specs))
        else:
            for loop in contract.current_loops:
                if intent_id is not None and loop.intent_id != intent_id:
                    continue
                loop_cids = {by_ref[ep.comp_ref].id for ep in loop.endpoints if ep.comp_ref in by_ref}
                if filter_ids is not None and not (loop_cids & filter_ids):
                    continue
                loop_nets = {ep.net for ep in loop.endpoints if ep.net}
                if net_set is not None and not (loop_nets & net_set):
                    continue
                ep_specs = [{"comp_ref": ep.comp_ref, "pad_number": ep.pin or None, "net": ep.net or None} for ep in loop.endpoints]
                items.append(_measure_loop(
                    loop.intent_id, ep_specs,
                    max_l1=loop.max_loop_l1_mm,
                    max_vias=loop.max_vias,
                    prefer_same_side=loop.prefer_same_side,
                ))
            if not items and comp_refs and intent_id is None:
                items.append(_measure_loop("ad_hoc_loop", [{"comp_ref": r} for r in comp_refs]))

        return self.page(
            items, cursor, limit, "loops",
            evidence_level="EXACT_GEOMETRY",
            assumptions=["bounding_box_area_is_geometric_proxy_not_em_inductance"],
            unknowns=unknowns,
        )

    def _domain_diff_pair(self, nets, intent_id, confirmed_stackup, cursor, limit):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        net_set = set(nets) if nets is not None else None

        # If ad-hoc 2-net pair requested and not already declared, add to private contract copy
        if nets and len(nets) == 2 and intent_id is None:
            existing = {(p.positive_net, p.negative_net) for p in contract.diff_pairs}
            if (nets[0], nets[1]) not in existing and (nets[1], nets[0]) not in existing:
                contract.diff_pairs.append(
                    DiffPairV2Constraint(
                        name=f"ad_hoc:{nets[0]}/{nets[1]}",
                        positive_net=nets[0],
                        negative_net=nets[1],
                    )
                )

        from ..eval import audit_board_v2
        routing = _routing_for_session(session)
        audit = audit_board_v2(board, session.placement, routing, contract, baseline_board=board)
        audit_by_name = {item.pair_name: item for item in audit.diff_pair_reports}

        items: list[dict[str, Any]] = []
        for pair in contract.diff_pairs:
            if intent_id is not None and pair.name != intent_id and getattr(pair, "intent_id", None) != intent_id:
                continue
            if net_set is not None and not ({pair.positive_net, pair.negative_net} & net_set):
                continue
            aud = audit_by_name.get(pair.name)
            if aud is not None:
                items.append({
                    "name": aud.pair_name,
                    "positive_net": aud.positive_net,
                    "negative_net": aud.negative_net,
                    "positive_length_mm": aud.positive_length_mm,
                    "negative_length_mm": aud.negative_length_mm,
                    "skew_mm": aud.skew_mm,
                    "max_skew_mm": aud.max_skew_mm,
                    "skew_pass": aud.skew_pass,
                    "target_gap_mm": aud.target_gap_mm,
                    "observed_gap_mm": aud.observed_gap_mm,
                    "coupling_ratio": aud.coupling_ratio,
                    "coupling_pass": aud.coupling_pass,
                    "via_count": aud.via_count,
                    "polarity_crossings": aud.polarity_crossings,
                    "flow_chain_pass": aud.flow_chain_pass,
                })
            else:
                items.append({
                    "name": pair.name,
                    "positive_net": pair.positive_net,
                    "negative_net": pair.negative_net,
                    "positive_length_mm": None,
                    "negative_length_mm": None,
                    "skew_mm": None,
                    "max_skew_mm": pair.max_skew_mm,
                    "skew_pass": None,
                    "target_gap_mm": pair.gap_mm,
                    "observed_gap_mm": None,
                    "coupling_ratio": None,
                    "coupling_pass": None,
                    "via_count": 0,
                    "polarity_crossings": 0,
                    "flow_chain_pass": None,
                })

        eff_stackup = confirmed_stackup if confirmed_stackup is not None else contract.confirmed_stackup
        confirmed, _ = extract_confirmed_stackup(board, eff_stackup)
        if confirmed is not None and items:
            imp_plugin = _resolve_plugin("impedance")
            imp_res = imp_plugin.analyze(
                board,
                contract=contract,
                placement=session.placement,
                routing=routing,
                confirmed_stackup=confirmed,
                nets=nets,
            )
            imp_by_name = {
                str(it.get("name") or it.get("diff_pair_name") or ""): it
                for it in imp_res.items
                if it.get("mode") == "differential"
            }
            for row in items:
                if row["name"] in imp_by_name:
                    row["impedance"] = imp_by_name[row["name"]]

        return self.page(
            items, cursor, limit, "diff_pairs",
            evidence_level="EXACT_GEOMETRY",
            assumptions=["Differential skew and coupling ratio are measured from routed copper centerlines."],
        )

    def _domain_return_path(self, nets, intent_id, reference_net, cursor, limit):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        routing = _routing_for_session(session)
        net_set = set(nets) if nets is not None else None
        inferred_ref = reference_net or _infer_ground_net(board, contract)

        pours_by_layer: dict[int, list[Any]] = defaultdict(list)
        for r in board.geometry_regions:
            if r.kind == "copper_zone":
                for lid in r.layer_ids:
                    pours_by_layer[lid].append(r)

        def _analyze_net(sig_net: str, ref_net: str, ref_layers: list[int] | None,
                         max_split: float | None = None, max_via_dist: float | None = None,
                         rule_id: str | None = None) -> dict[str, Any]:
            target_layers = list(ref_layers) if ref_layers else [
                lid for lid, rs in pours_by_layer.items() if any(r.net == ref_net for r in rs)
            ]
            ref_polys = [
                r.polygon for lid in target_layers for r in pours_by_layer.get(lid, ())
                if r.net == ref_net
            ]
            ref_union = unary_union(ref_polys) if ref_polys else None

            sig_tracks = [t for t in routing.tracks if t.net == sig_net]
            total_len = 0.0
            covered_len = 0.0
            split_len = 0.0
            for t in sig_tracks:
                seg = LineString([(t.start_x_mm, t.start_y_mm), (t.end_x_mm, t.end_y_mm)])
                seg_len = seg.length
                total_len += seg_len
                if ref_union is not None and seg_len > 0:
                    cov = seg.intersection(ref_union).length
                    covered_len += cov
                    split_len += max(0.0, seg_len - cov)
                elif seg_len > 0:
                    split_len += seg_len

            sig_vias = [v for v in routing.vias if v.net == sig_net]
            ref_vias = [v for v in routing.vias if v.net == ref_net]
            nearest_dists = []
            for sv in sig_vias:
                if ref_vias:
                    nearest_dists.append(min(hypot(sv.x_mm - rv.x_mm, sv.y_mm - rv.y_mm) for rv in ref_vias))

            return {
                "intent_id": rule_id,
                "signal_net": sig_net,
                "reference_net": ref_net,
                "reference_layer_ids": sorted(target_layers),
                "total_signal_length_mm": round(total_len, 4),
                "pour_coverage_ratio": round(covered_len / total_len, 4) if total_len > 0 else None,
                "split_crossing_mm": round(split_len, 4) if total_len > 0 else 0.0,
                "layer_transition_vias": len(sig_vias),
                "nearest_return_via_dist_mm": round(max(nearest_dists), 4) if nearest_dists else None,
                "max_split_crossing_mm": max_split,
                "max_return_via_dist_mm": max_via_dist,
            }

        items: list[dict[str, Any]] = []
        if contract.return_references:
            for rr in contract.return_references:
                if intent_id is not None and rr.intent_id != intent_id:
                    continue
                for sig in rr.signal_nets:
                    if net_set is not None and sig not in net_set:
                        continue
                    items.append(_analyze_net(
                        sig, reference_net or rr.reference_net, rr.reference_layer_ids,
                        max_split=rr.max_split_crossing_mm,
                        max_via_dist=rr.max_return_via_dist_mm,
                        rule_id=rr.intent_id,
                    ))
        if not items and nets:
            for sig in nets:
                items.append(_analyze_net(sig, inferred_ref, None))

        return self.page(
            items, cursor, limit, "return_paths",
            evidence_level="EXACT_GEOMETRY",
            assumptions=["Reference plane coverage and split crossings are measured geometrically against copper_zone polygons."],
        )

    def _domain_thermal(
        self, comp_refs, intent_id, power_w_by_ref, theta_ja_by_ref, max_temp_c_by_ref,
        ambient_temp_c, board_thickness_mm, plugin_name, cursor, limit,
    ):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        poses = pose_map(board, session.placement)
        routing = _routing_for_session(session)
        _, by_ref = _comp_lookup(board.components)
        filter_ids, unknowns = _resolve_filter_comps(board.components, comp_refs)

        courtyards = {c.id: courtyard_world(c, poses[c.id]) for c in board.components}
        pours = [r for r in board.geometry_regions if r.kind == "copper_zone"]
        vias = list(routing.vias)

        def _pour_and_vias_near(shape):
            buf = shape.buffer(2.0)
            area = sum(buf.intersection(r.polygon).area for r in pours if buf.intersects(r.polygon))
            v_count = sum(1 for v in vias if buf.covers(Point(v.x_mm, v.y_mm)))
            return round(area, 4), v_count

        items: list[dict[str, Any]] = []
        for rel in contract.thermal_relations:
            if intent_id is not None and rel.intent_id != intent_id:
                continue
            src_comps = [by_ref[r] for r in rel.heat_source_refs if r in by_ref]
            sen_comps = [by_ref[r] for r in rel.sensitive_refs if r in by_ref]
            if filter_ids is not None and not ({c.id for c in (*src_comps, *sen_comps)} & filter_ids):
                continue
            dists = [courtyards[s.id].distance(courtyards[t.id]) for s in src_comps for t in sen_comps if s.id != t.id]
            obs_sep = round(min(dists), 4) if dists else None
            src_union = unary_union([courtyards[s.id] for s in src_comps]) if src_comps else None
            pour_area, via_cnt = _pour_and_vias_near(src_union) if src_union is not None else (0.0, 0)
            items.append({
                "intent_id": rel.intent_id,
                "heat_source_refs": list(rel.heat_source_refs),
                "sensitive_refs": list(rel.sensitive_refs),
                "min_separation_mm": rel.min_separation_mm,
                "observed_separation_mm": obs_sep,
                "separation_pass": (obs_sep >= rel.min_separation_mm - 1e-6) if (obs_sep is not None and rel.min_separation_mm is not None) else None,
                "nearby_pour_area_mm2": pour_area,
                "thermal_via_count": via_cnt,
            })

        if not items and comp_refs and intent_id is None:
            selected = [by_ref[r] for r in comp_refs if r in by_ref]
            for c in selected:
                shape = courtyards[c.id]
                others = [courtyards[o.id].distance(shape) for o in board.components if o.id != c.id]
                pour_area, via_cnt = _pour_and_vias_near(shape)
                items.append({
                    "intent_id": None,
                    "heat_source_refs": [c.designator or c.id],
                    "sensitive_refs": [],
                    "min_separation_mm": None,
                    "observed_separation_mm": round(min(others), 4) if others else None,
                    "separation_pass": None,
                    "nearby_pour_area_mm2": pour_area,
                    "thermal_via_count": via_cnt,
                })

        if power_w_by_ref is not None or plugin_name is not None:
            plugin = _resolve_plugin("thermal", plugin_name)
            opts: dict[str, Any] = {
                "power_w_by_ref": power_w_by_ref,
                "theta_ja_by_ref": theta_ja_by_ref,
                "max_temp_c_by_ref": max_temp_c_by_ref,
            }
            if ambient_temp_c is not None:
                opts["ambient_temp_c"] = ambient_temp_c
            if board_thickness_mm is not None:
                opts["board_thickness_mm"] = board_thickness_mm
            plugin_res = plugin.analyze(
                board,
                contract=contract,
                placement=session.placement,
                routing=routing,
                **opts,
            )
            merged_unknowns = list(dict.fromkeys([*unknowns, *plugin_res.unknowns]))
            return self.page(
                items, cursor, limit, "thermal_relations",
                data={
                    "thermal_network": {
                        "plugin_name": plugin_res.plugin_name,
                        "passed": plugin_res.passed,
                        "metrics": plugin_res.metrics,
                        "nodes": plugin_res.items,
                    },
                },
                evidence_level=plugin_res.evidence_level,
                assumptions=[
                    "Geometric courtyard separation, nearby copper pour area (2mm halo), and via count.",
                    *plugin_res.assumptions,
                ],
                unknowns=merged_unknowns,
            )

        unknowns.append("missing_power_dissipation_for_thermal_network")
        return self.page(
            items, cursor, limit, "thermal_relations",
            evidence_level="HEURISTIC_ESTIMATE",
            assumptions=["Geometric courtyard separation, nearby copper pour area (2mm halo), and via count only."],
            unknowns=unknowns,
        )

    def _domain_array(self, comp_refs, intent_id, rows, cols, cursor, limit):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        poses = pose_map(board, session.placement)
        _, by_ref = _comp_lookup(board.components)
        filter_ids, unknowns = _resolve_filter_comps(board.components, comp_refs)

        def _measure_array(arr_id: str | None, member_refs: list[str], arr_rows: int | None, arr_cols: int | None):
            comps = [by_ref[r] for r in member_refs if r in by_ref]
            if not comps:
                return None
            xs = [poses[c.id].x_mm for c in comps]
            ys = [poses[c.id].y_mm for c in comps]
            cx, cy = mean(xs), mean(ys)
            ux = sorted({round(x, 3) for x in xs})
            uy = sorted({round(y, 3) for y in ys})
            px = round(mean([b - a for a, b in zip(ux, ux[1:])]), 4) if len(ux) >= 2 else None
            py = round(mean([b - a for a, b in zip(uy, uy[1:])]), 4) if len(uy) >= 2 else None
            residuals = {}
            for c in comps:
                p = poses[c.id]
                # Residual to nearest fitted grid line
                dx = min((abs(p.x_mm - gx) for gx in ux), default=0.0)
                dy = min((abs(p.y_mm - gy) for gy in uy), default=0.0)
                residuals[c.designator or c.id] = round(hypot(dx, dy), 4)
            angles = {round(poses[c.id].angle_deg % 360.0, 2) for c in comps}
            return {
                "intent_id": arr_id,
                "members": [c.designator or c.id for c in comps],
                "rows": arr_rows or len(uy),
                "cols": arr_cols or len(ux),
                "fitted_center_mm": [round(cx, 4), round(cy, 4)],
                "pitch_x_mm": px,
                "pitch_y_mm": py,
                "member_residuals_mm": residuals,
                "max_residual_mm": max(residuals.values(), default=0.0),
                "sensitive_center_aligned": max(residuals.values(), default=0.0) <= 0.1,
                "orientation_uniform": len(angles) <= 1,
            }

        items: list[dict[str, Any]] = []
        for arr in contract.symmetry_arrays:
            if intent_id is not None and arr.intent_id != intent_id:
                continue
            arr_cids = {by_ref[r].id for r in arr.members if r in by_ref}
            if filter_ids is not None and not (arr_cids & filter_ids):
                continue
            row = _measure_array(arr.intent_id, list(arr.members), arr.rows, arr.cols)
            if row is not None:
                items.append(row)

        if not items and comp_refs and intent_id is None:
            row = _measure_array("ad_hoc_array", list(comp_refs), rows, cols)
            if row is not None:
                items.append(row)

        return self.page(
            items, cursor, limit, "arrays",
            evidence_level="EXACT_GEOMETRY",
            assumptions=["Array pitch and residuals are fitted from current component center poses."],
            unknowns=unknowns,
        )

    def _domain_rf(
        self, comp_refs, nets, intent_id, freq_ghz, target_z0_ohm, confirmed_stackup,
        plugin_name, cursor, limit,
    ):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        poses = pose_map(board, session.placement)
        routing = _routing_for_session(session)
        _, by_ref = _comp_lookup(board.components)
        filter_ids, unknowns = _resolve_filter_comps(board.components, comp_refs)

        courtyards = {c.id: courtyard_world(c, poses[c.id]) for c in board.components}
        keepouts = [r for r in board.geometry_regions if r.kind == "keepout"]
        pours = [r for r in board.geometry_regions if r.kind == "copper_zone"]
        vias = list(routing.vias)

        items: list[dict[str, Any]] = []
        for sb in contract.shield_boundaries:
            if intent_id is not None and sb.intent_id != intent_id:
                continue
            if sb.bbox is not None:
                region = box(*sb.bbox.bounds)
            elif sb.polygon_mm:
                from shapely.geometry import Polygon
                region = Polygon(sb.polygon_mm)
            else:
                continue
            ko_clear = min((region.distance(k.polygon) for k in keepouts), default=None)
            pour_prox = min((region.distance(p.polygon) for p in pours), default=None)
            fence_vias = sum(
                1 for v in vias
                if v.net == sb.ground_net and region.boundary.distance(Point(v.x_mm, v.y_mm)) <= max(sb.margin_mm, 1.0)
            )
            items.append({
                "ref_or_id": sb.intent_id,
                "kind": "shield_boundary",
                "ground_net": sb.ground_net,
                "keepout_clearance_mm": round(ko_clear, 4) if ko_clear is not None else None,
                "copper_pour_proximity_mm": round(pour_prox, 4) if pour_prox is not None else None,
                "shield_fence_via_count": fence_vias,
                "matching_chain_l1_mm": None,
            })

        if not items and intent_id is None:
            if filter_ids is not None:
                rf_comps = [c for c in board.components if c.id in filter_ids]
            else:
                rf_comps = [
                    c for c in board.components
                    if _RF_TAG_RE.search(f"{c.designator} {c.value} {getattr(c, 'role', '')} {' '.join(getattr(c, 'tags', ()) or ())}")
                ]
            for c in sorted(rf_comps, key=lambda x: (x.designator, x.id)):
                shape = courtyards[c.id]
                ko_clear = min((shape.distance(k.polygon) for k in keepouts), default=None)
                pour_prox = min((shape.distance(p.polygon) for p in pours), default=None)
                fence_vias = sum(
                    1 for v in vias
                    if is_ground_net(v.net) and shape.buffer(2.0).covers(Point(v.x_mm, v.y_mm))
                )
                pts = [pad_center_world(p, poses[c.id]) for p in c.pads if p.net and not is_ground_net(p.net)]
                chain_l1 = (
                    round(sum(abs(a.x - b.x) + abs(a.y - b.y) for a, b in zip(pts, pts[1:])), 4)
                    if len(pts) >= 2 else None
                )
                items.append({
                    "ref_or_id": c.designator or c.id,
                    "kind": "rf_component",
                    "ground_net": None,
                    "keepout_clearance_mm": round(ko_clear, 4) if ko_clear is not None else None,
                    "copper_pour_proximity_mm": round(pour_prox, 4) if pour_prox is not None else None,
                    "shield_fence_via_count": fence_vias,
                    "matching_chain_l1_mm": chain_l1,
                })

        if freq_ghz is not None or plugin_name is not None:
            plugin = _resolve_plugin("rf", plugin_name)
            eff_stackup = confirmed_stackup if confirmed_stackup is not None else contract.confirmed_stackup
            opts: dict[str, Any] = {
                "freq_ghz": freq_ghz,
                "confirmed_stackup": eff_stackup,
                "nets": nets,
                "comp_refs": comp_refs,
            }
            if target_z0_ohm is not None:
                opts["target_z0_ohm"] = target_z0_ohm
            plugin_res = plugin.analyze(
                board,
                contract=contract,
                placement=session.placement,
                routing=routing,
                **opts,
            )
            merged_unknowns = list(dict.fromkeys([*unknowns, *plugin_res.unknowns]))
            evidence = plugin_res.evidence_level if plugin_res.evidence_level != "UNVERIFIED" else "HEURISTIC_ESTIMATE"
            return self.page(
                items, cursor, limit, "rf_items",
                data={
                    "rf_physics": {
                        "plugin_name": plugin_res.plugin_name,
                        "passed": plugin_res.passed,
                        "metrics": plugin_res.metrics,
                        "lines": plugin_res.items,
                    },
                },
                evidence_level=evidence,
                assumptions=[
                    "Geometric keepout clearance, copper pour proximity, shield fence via count, and L1 pad chain.",
                    *plugin_res.assumptions,
                ],
                unknowns=merged_unknowns,
            )

        unknowns.append("missing_frequency_ghz_for_rf_physics")
        return self.page(
            items, cursor, limit, "rf_items",
            evidence_level="HEURISTIC_ESTIMATE",
            assumptions=["Geometric keepout clearance, copper pour proximity, shield fence via count, and L1 pad chain only."],
            unknowns=unknowns,
        )

    def _domain_impedance(self, nets, confirmed_stackup, target_z0_ohm, plugin_name, cursor, limit):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        routing = _routing_for_session(session)
        plugin = _resolve_plugin("impedance", plugin_name)
        eff_stackup = confirmed_stackup if confirmed_stackup is not None else contract.confirmed_stackup
        opts: dict[str, Any] = {
            "confirmed_stackup": eff_stackup,
            "nets": nets,
        }
        if target_z0_ohm is not None:
            opts["default_target_z0_ohm"] = target_z0_ohm
        res = plugin.analyze(
            board,
            contract=contract,
            placement=session.placement,
            routing=routing,
            **opts,
        )
        return self.page(
            res.items, cursor, limit, "items",
            data={
                "plugin_name": res.plugin_name,
                "passed": res.passed,
                "metrics": res.metrics,
            },
            evidence_level=res.evidence_level,
            assumptions=res.assumptions,
            unknowns=res.unknowns,
        )

    def _domain_pdn(
        self, nets, source_ref, sink_currents_a, ambient_temp_c, max_ir_drop_mv,
        confirmed_stackup, board_thickness_mm, plugin_name, cursor, limit,
    ):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        routing = _routing_for_session(session)
        plugin = _resolve_plugin("pdn", plugin_name)
        eff_stackup = confirmed_stackup if confirmed_stackup is not None else contract.confirmed_stackup
        opts: dict[str, Any] = {
            "nets": nets,
            "source_ref": source_ref,
            "sink_currents_a": sink_currents_a,
            "confirmed_stackup": eff_stackup,
        }
        if nets and len(nets) == 1:
            opts["net"] = nets[0]
        if ambient_temp_c is not None:
            opts["ambient_temp_c"] = ambient_temp_c
        if max_ir_drop_mv is not None:
            opts["max_ir_drop_mv"] = max_ir_drop_mv
        if board_thickness_mm is not None:
            opts["board_thickness_mm"] = board_thickness_mm
        res = plugin.analyze(
            board,
            contract=contract,
            placement=session.placement,
            routing=routing,
            **opts,
        )
        return self.page(
            res.items, cursor, limit, "items",
            data={
                "plugin_name": res.plugin_name,
                "passed": res.passed,
                "metrics": res.metrics,
            },
            evidence_level=res.evidence_level,
            assumptions=res.assumptions,
            unknowns=res.unknowns,
        )

    def _domain_assembly_3d(
        self, comp_refs, obstacles, component_models, board_thickness_mm,
        min_clearance_mm, plugin_name, cursor, limit,
    ):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        routing = _routing_for_session(session)
        plugin = _resolve_plugin("assembly_3d", plugin_name)

        merged_obstacles = list(obstacles) if obstacles is not None else []
        merged_models = list(component_models) if component_models is not None else []
        eff_thickness = board_thickness_mm
        eff_clearance = min_clearance_mm
        if not merged_obstacles and not merged_models and contract.assembly_3d_checks:
            for chk in contract.assembly_3d_checks:
                merged_obstacles.extend(chk.obstacles)
                merged_models.extend(chk.component_models)
                if eff_thickness is None:
                    eff_thickness = chk.board_thickness_mm
                if eff_clearance is None:
                    eff_clearance = chk.min_clearance_mm

        opts: dict[str, Any] = {
            "obstacles": merged_obstacles,
            "component_models": merged_models,
            "target_refs": comp_refs,
        }
        if eff_thickness is not None:
            opts["board_thickness_mm"] = eff_thickness
        if eff_clearance is not None:
            opts["min_clearance_mm"] = eff_clearance

        res = plugin.analyze(
            board,
            contract=contract,
            placement=session.placement,
            routing=routing,
            **opts,
        )
        return self.page(
            res.items, cursor, limit, "items",
            data={
                "plugin_name": res.plugin_name,
                "passed": res.passed,
                "metrics": res.metrics,
            },
            evidence_level=res.evidence_level,
            assumptions=res.assumptions,
            unknowns=res.unknowns,
        )

    def _domain_dft(
        self, nets, intent_id, probe_side, min_probe_pitch_mm, min_pad_diameter_mm,
        cursor, limit,
    ):
        session = self.session
        board = session.board.model_copy(deep=True)
        contract = session.contract.model_copy(deep=True)
        poses = pose_map(board, session.placement)
        routing = _routing_for_session(session)
        courtyards = {c.id: courtyard_world(c, poses[c.id]) for c in board.components}

        specs: list[TestAccess] = []
        for ta in contract.test_accesses:
            if intent_id is not None and ta.intent_id != intent_id:
                continue
            specs.append(ta)

        if not specs and intent_id is None:
            target_nets = list(nets) if nets else sorted({
                n.name for n in board.nets if n.name
            } | {
                p.net for c in board.components for p in c.pads if p.net
            })
            if target_nets:
                specs.append(TestAccess(
                    intent_id="ad_hoc_dft",
                    target_nets=target_nets,
                    probe_side=probe_side or "BOTTOM",
                    min_probe_pitch_mm=min_probe_pitch_mm if min_probe_pitch_mm is not None else 1.27,
                    min_pad_diameter_mm=min_pad_diameter_mm if min_pad_diameter_mm is not None else 0.8,
                ))

        items: list[dict[str, Any]] = []
        for spec in specs:
            ev = primitive_evaluation(
                spec, board, poses, courtyards,
                routing=routing, contract=contract, placement=session.placement,
            )
            items.append(ev.model_dump(mode="json"))

        return self.page(
            items, cursor, limit, "items",
            evidence_level="EXACT_GEOMETRY",
            assumptions=["DFT probe access evaluates exposed pads/vias, probe pitch, and component courtyard shadowing."],
        )
