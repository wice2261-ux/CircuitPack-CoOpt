"""Independent placement, copper DRC, and connectivity verification."""

from collections import Counter, defaultdict
from math import cos, dist, fsum, radians, sin
from statistics import mean

from pydantic import Field
from shapely import STRtree
from shapely.geometry import box
from shapely.ops import unary_union

from .._geometry import courtyard_world, pose_digest
from .._timing import measure
from ..protocol import BoardIRv2, ComponentPoseV2, Contractv2, PlacementPlanV2, RoutingResultV2
from ..protocol import DefectDiff, DefectKey, LengthMetricKind, resolve_mobility_policies
from ..protocol.board import ProtocolModel
from ..protocol.intents import IntentEvaluation
from ..protocol.spi import PourRealizationMode
from ..protocol.constraints import policy_fixed_ids
from ..protocol.rules import resolve_effective_rules
from ..waivers import bottom_exemptions, effective_contract
from ._intent_eval import evaluate_intents, evaluation_id, primitive_evaluation
from ._manufacturing import ViaPadInteraction as ViaPadInteraction
from ._manufacturing import check_layer_operations, check_manufacturing, check_preserved, digest
from .copper import CONTACT_TOL_MM, GEOMETRY_EPS_MM, copper_gap, copper_primitives, nearby_copper, track_length_mm
from .views import ElectricalConnectivityView, IntendedTopologyView, RoutedLengthView
from .pour import realize_pours_conservative

_OVERLAP_AREA_MM2 = 1e-4
_RIGID_TRANSLATION_TOL_MM = 1e-4
_RIGID_ANGLE_TOL_DEG = 0.02


class DecouplingAuditItem(ProtocolModel):
    cap_ref: str
    target_ic: str
    target_pin: str
    power_net: str
    pad_geom_dist_mm: float | None
    routed_path_len_mm: float | None
    max_dist_mm: float
    max_routed_len_mm: float
    geom_pass: bool
    routed_pass: bool
    length_uncertain: bool = False
    constraint_id: str = ""
    parameter_digest: str = ""
    endpoint_digest: str = ""


class DiffPairAuditItem(ProtocolModel):
    pair_name: str
    positive_net: str
    negative_net: str
    via_count: int
    vias_per_net: dict[str, int]
    max_vias: int
    via_pass: bool
    track_layer_distribution: dict[int, int]
    connected_endpoints: int
    total_endpoints: int
    endpoint_connectivity_ratio: float
    unconnected_endpoints: list[str]
    constraint_id: str = ""
    flow_chain_pass: bool
    same_layer_copper_conflicts: list[dict] = Field(default_factory=list)
    projection_crossings: list[dict] = Field(default_factory=list)
    bypass_violations: list[dict] = Field(default_factory=list)
    polarity_crossings: list[tuple[str, str]] = Field(default_factory=list)
    positive_length_mm: float | None = Field(default=None, exclude_if=lambda v: v is None)
    negative_length_mm: float | None = Field(default=None, exclude_if=lambda v: v is None)
    skew_mm: float | None = Field(default=None, exclude_if=lambda v: v is None)
    max_skew_mm: float | None = Field(default=None, exclude_if=lambda v: v is None)
    skew_pass: bool = True
    target_gap_mm: float | None = Field(default=None, exclude_if=lambda v: v is None)
    observed_gap_mm: float | None = Field(default=None, exclude_if=lambda v: v is None)
    coupling_ratio: float | None = Field(default=None, exclude_if=lambda v: v is None)
    coupling_pass: bool = True


class AuditReportV2(ProtocolModel):
    intent_evaluations: list[IntentEvaluation] = Field(default_factory=list, exclude_if=lambda v: not v)
    project_name: str = ""
    pin_net_invariant: bool = True
    overlap_pairs: list[tuple[str, str]] = Field(default_factory=list)
    out_of_board_comps: list[str] = Field(default_factory=list)
    component_keepout_violations: list[dict] = Field(default_factory=list)
    copper_keepout_violations: list[dict] = Field(default_factory=list)
    copper_clearance_violations: list[dict] = Field(default_factory=list)
    track_width_violations: list[dict] = Field(default_factory=list)
    copper_out_of_board_violations: list[dict] = Field(default_factory=list)
    invalid_copper_layers: list[dict] = Field(default_factory=list)
    fixed_comp_violations: list[str] = Field(default_factory=list)
    locked_copper_violations: list[str] = Field(default_factory=list)
    drill_clearance_violations: list[dict] = Field(default_factory=list)
    via_in_pad_violations: list[dict] = Field(default_factory=list)
    preserved_feature_violations: list[dict] = Field(default_factory=list)
    manufacturing_status: str = "unresolved"
    unverified_manufacturing_checks: list[str] = Field(default_factory=list)
    effective_rule_digest: str = ""
    preserved_features_digest: str = ""
    pin_net_digest: str = ""
    electrical_partition_digest: str = ""
    drill_inventory_digest: str = ""
    defect_geometry: dict[str, str] = Field(default_factory=dict)
    length_metric: LengthMetricKind = "trace_centerline_2d"
    certain_connected_endpoints: int = 0
    compat_connected_endpoints: int = 0
    ambiguous_contact_count: int = 0
    endpoints_dependent_on_ambiguous_contacts: list[str] = Field(default_factory=list)
    connected_endpoints: int = 0
    total_endpoints: int = 0
    endpoint_connectivity_ratio: float = 1
    unconnected_endpoints: list[str] = Field(default_factory=list)
    net_routed_ratio: float = 1
    unrouted_nets: list[str] = Field(default_factory=list)
    layer_policy_violations: list[str] = Field(default_factory=list)
    board_edge_violations: list[str] = Field(default_factory=list)
    rigid_drift_violations: list[dict] = Field(default_factory=list)
    decoupling_reports: list[DecouplingAuditItem] = Field(default_factory=list)
    diff_pair_reports: list[DiffPairAuditItem] = Field(default_factory=list)
    total_track_length_mm: float = 0
    via_count: int = 0
    bottom_component_count: int = 0
    template_mean_drift_mm: float = 0
    ambiguities: list[str] = Field(default_factory=list)

    def _defects(self):
        """Associate physical identity with severity, independently of traversal order."""
        result = {}
        for field in _DEFECT_FIELDS:
            for entry in getattr(self, field):
                info = entry if isinstance(entry, dict) else {}
                refs = tuple(sorted(_defect_references(entry)))
                geometry = [(ref, self.defect_geometry.get(ref)) for ref in refs]
                context = {k: info[k] for k in ("reason", "operation", "geometry_fingerprint") if k in info}
                if "layer_ids" in info:
                    context["layers"] = sorted(info["layer_ids"])
                key = DefectKey(rule_id=info.get("rule_id", field), feature_ids=refs,
                                layer_id=info.get("layer_id"),
                                geometry_fingerprint=digest([geometry, context]))
                result[key] = max(result.get(key, ()), _severity(info))
        if not self.pin_net_invariant:
            result[DefectKey(rule_id="pin_net_invariant", feature_ids=(),
                             geometry_fingerprint=self.pin_net_digest)] = (1,)
        return result

    def defect_identities(self) -> list[DefectKey]:
        return sorted(self._defects(), key=DefectKey.model_dump_json)

    def compare_defects(self, baseline_report: "AuditReportV2") -> DefectDiff:
        current, old = self._defects(), baseline_report._defects()
        changes = DefectDiff()
        unmatched = set(old) - current.keys()
        for key in sorted(current, key=DefectKey.model_dump_json):
            if key in old:
                bucket = changes.worsened if current[key] > old[key] else changes.inherited
            else:
                # A narrower clearance can change the geometry hash too. Match
                # only the same rule, objects and layer, never a different pair.
                worse = [k for k in unmatched if (k.rule_id, k.feature_ids, k.layer_id)
                         == (key.rule_id, key.feature_ids, key.layer_id) and current[key] > old[k]]
                if worse:
                    unmatched.remove(min(worse, key=DefectKey.model_dump_json))
                    bucket = changes.worsened
                else:
                    bucket = changes.new
            bucket.append(key)
        changes.resolved = sorted(unmatched, key=DefectKey.model_dump_json)
        return changes

    def semantic_digest(self) -> dict:
        """Order-independent release checks, including per-object and per-constraint identities."""
        constraints = defaultdict(list)
        for item in self.decoupling_reports:
            key = ("decoupling", item.cap_ref, item.target_ic, item.target_pin, item.power_net)
            constraints[item.constraint_id or digest(key)].append(digest(item.model_dump()))
        for pair in self.diff_pair_reports:
            data = pair.model_dump()
            for field, value in data.items():
                if isinstance(value, list):
                    data[field] = sorted(value, key=digest)
            constraints[pair.constraint_id or digest(("diff_pair", pair.pair_name))].append(digest(data))
        defects = self._defects()
        return dict(preserved_features_digest=self.preserved_features_digest,
                    pin_net_invariant=self.pin_net_invariant, pin_net_mapping=self.pin_net_digest,
                    electrical_partition_digest=self.electrical_partition_digest,
                    unconnected_endpoints=sorted(self.unconnected_endpoints),
                    defect_identity_set=sorted(digest(k.model_dump()) for k in defects),
                    defect_severities=sorted(digest([k.model_dump(), v]) for k, v in defects.items()),
                    constraint_results_by_id={k: sorted(v) for k, v in sorted(constraints.items())},
                    length_metric=self.length_metric, drill_inventory_digest=self.drill_inventory_digest,
                    effective_rule_digest=self.effective_rule_digest, manufacturing_status=self.manufacturing_status,
                    unverified_manufacturing_checks=sorted(self.unverified_manufacturing_checks))

    def lexicographic_key(self) -> tuple:
        """Ascending rank, with all hard and statutory results ahead of soft costs."""
        hard = int(not self.pin_net_invariant) + sum(map(len, (
            self.overlap_pairs, self.out_of_board_comps, self.component_keepout_violations,
            self.copper_keepout_violations, self.copper_clearance_violations, self.copper_out_of_board_violations,
            self.invalid_copper_layers, self.fixed_comp_violations, self.locked_copper_violations,
            self.drill_clearance_violations, self.via_in_pad_violations, self.preserved_feature_violations,
            self.track_width_violations,
        )))
        rule_violations = sum(map(len, (self.layer_policy_violations, self.board_edge_violations,
                                       self.rigid_drift_violations)))
        decoupling = sum((not item.geom_pass) + (not item.routed_pass) for item in self.decoupling_reports)
        pairs = sum((not item.via_pass) + (not item.flow_chain_pass) + len(item.polarity_crossings)
                    + len(item.bypass_violations) for item in self.diff_pair_reports)
        statute = self.total_endpoints - self.connected_endpoints + rule_violations + decoupling + pairs
        return (hard, statute, -self.endpoint_connectivity_ratio, -self.net_routed_ratio,
                self.total_track_length_mm, self.via_count, self.bottom_component_count, self.template_mean_drift_mm)


_DEFECT_FIELDS = tuple(name for name in AuditReportV2.model_fields if name.endswith("_violations")) + (
    "overlap_pairs", "out_of_board_comps", "invalid_copper_layers",
)


def _severity(info):
    actual = info.get("actual_mm", info.get("clearance_mm", 0))
    lower = info.get("required_clearance_mm", info.get("required_mm", info.get("min_mm")))
    if info.get("mask_bridge_mm") is not None:
        actual = info["mask_bridge_mm"]
    upper = info.get("max_mm")
    deficit = max(0, lower - actual if lower is not None else -actual,
                  actual - upper if upper is not None else 0)
    gap = -actual if "clearance_mm" in info or "mask_bridge_mm" in info else 0
    return (int(info.get("short", False)), round(deficit, 7), round(gap, 7),
            round(info.get("drift_mm", 0), 7), round(info.get("drift_deg", 0), 7))


def _defect_references(entry):
    if isinstance(entry, dict):
        yield from entry.get("objects", entry.get("feature_ids", ()))
        for name in ("object_ref", "region_id", "pad_ref", "comp_id", "via_id", "comp_ref", "pack_id"):
            if name in entry:
                yield entry[name]
    elif isinstance(entry, str):
        yield entry
    else:
        yield from entry


def _record_defect_geometry(report, poses, copper):
    keys = {key for field in _DEFECT_FIELDS for entry in getattr(report, field)
            for key in _defect_references(entry)}
    for key in keys.intersection(poses):
        report.defect_geometry[key] = pose_digest([poses[key]])
    pieces = defaultdict(list)
    for obj in copper:
        if obj.ref in keys:
            pieces[obj.ref].append(digest([obj.geometry.normalize().__geo_interface__, obj.net, sorted(obj.layers)]))
    for ref, parts in pieces.items():
        report.defect_geometry[ref] = digest(sorted(parts))


def _angle_delta(a, b):
    return (a - b + 180) % 360 - 180


def _pose_xy(pose):
    return pose.x_mm, pose.y_mm


def _outline(board):
    outlines = [region.polygon for region in board.geometry_regions if region.kind == "board_outline"]
    cutouts = [region.polygon for region in board.geometry_regions if region.kind == "cutout"]
    if not outlines and board.board_outline_bbox is not None:
        outlines = [box(*board.board_outline_bbox.bounds)]
    return (unary_union(outlines) if outlines else None), unary_union(cutouts)


def _placement_checks(board, baseline, poses, contract, outline, cutouts, report, rigid_edge_unlocks=(),
                      *, courtyards=None):
    by_id = {c.id: c for c in board.components}
    refs = {c.designator: c.id for c in board.components} | {c.id: c.id for c in board.components}
    originals = {c.id: ComponentPoseV2.from_component(c) for c in baseline.components}
    fallback = {c.id: ComponentPoseV2.from_component(c) for c in board.components}
    if courtyards is None:
        courtyards = {ref: courtyard_world(comp, poses[ref]) for ref, comp in by_id.items()}
    keepouts = [(r, r.polygon) for r in board.geometry_regions if r.kind == "keepout"]
    buffered_outline = outline.buffer(GEOMETRY_EPS_MM) if outline is not None else None
    fixed = {c.id for c in baseline.components if c.locked} | {c.id for c in board.components if c.locked}
    policies = resolve_mobility_policies(board, contract)
    fixed.update(policy_fixed_ids(contract, refs, policies))
    for ref, policy in policies.items():
        original, actual = originals.get(ref, fallback[ref]), poses[ref]
        if not policy.allowed_rotation:
            delta = abs(_angle_delta(actual.angle_deg, original.angle_deg))
            if delta > GEOMETRY_EPS_MM:
                report.rigid_drift_violations.append(dict(comp_id=ref, reason="rotation_locked", drift_deg=delta))
        if policy.max_drift_mm is not None:
            drift = dist(_pose_xy(actual), _pose_xy(original))
            if drift > policy.max_drift_mm + GEOMETRY_EPS_MM:
                report.rigid_drift_violations.append(dict(comp_id=ref, reason="max_drift", drift_mm=drift,
                                                         max_mm=policy.max_drift_mm, actual_mm=drift))
        if policy.allowed_translation_region is not None:
            x0, y0, x1, y1 = policy.allowed_translation_region.bounds
            x, y = _pose_xy(actual)
            excess = max(x0 - x, x - x1, y0 - y, y - y1)
            if excess > GEOMETRY_EPS_MM:
                report.rigid_drift_violations.append(dict(comp_id=ref, reason="translation_region", drift_mm=excess))
    original_overhang = set()
    exempt = bottom_exemptions(board, contract, refs)
    locked_layers = {refs.get(ref, ref): side for ref, side in contract.layer_policy.locked_layers.items()}
    from ..planner.mating import EDGES, mating_axis, opening_edge, plug_access_clear, resolve_edge_locks

    edge_checks = {}
    for index, lock in enumerate(resolve_edge_locks(board, contract.spatial_locks, outline)):
        ref = refs.get(lock.comp_ref)
        if lock.lock_type == "fixed":
            fixed.add(ref or lock.comp_ref)
        elif lock.lock_type == "board_edge":
            if ref is None or outline is None:
                report.board_edge_violations.append(lock.comp_ref)
                edge_checks[index] = dict(passed=False, reason="missing_component_or_outline")
                continue
            initial = courtyard_world(by_id[ref], originals.get(ref, fallback[ref]))
            if lock.allow_courtyard_overhang:
                fixed.add(ref)
                original_overhang.add(ref)
            old_distance = _edge_distances(initial.bounds, outline.bounds)
            edge = lock.edge if lock.edge in old_distance else min(old_distance, key=lambda e: abs(old_distance[e]))
            current = _edge_distances(courtyards[ref].bounds, outline.bounds)
            passed = abs(current[edge] - old_distance[edge]) <= lock.edge_tolerance_mm
            evidence = dict(edge=edge, gap_mm=current[edge], source_gap_mm=old_distance[edge],
                            edge_tolerance_mm=lock.edge_tolerance_mm)
            # Symmetric headers have no lateral mouth unless access was
            # explicitly requested. Their source-relative edge lock still applies.
            if lock.facing == "OUTWARD" and (mating_axis(by_id[ref]) or lock.mating_clearance_mm):
                pose, comp = poses[ref], by_id[ref]
                if lock.edge != edge:
                    lock = lock.model_copy(update={"edge": edge})
                opening = opening_edge(comp, pose.angle_deg, pose.layer)
                facing = mating_axis(comp) is None or opening == EDGES.index(edge)
                clear = plug_access_clear(comp, pose, lock, courtyards, poses, outline,
                                          max_inset=max(.02, lock.edge_tolerance_mm))
                evidence.update(opening_edge=EDGES[opening] if opening is not None else None,
                                outward=facing, plug_access_clear=clear)
                passed = passed and facing and clear
            if not passed:
                report.board_edge_violations.append(ref)
            edge_checks[index] = dict(evidence, passed=passed)
        elif lock.zone_bbox is not None:
            zone = box(*lock.zone_bbox.bounds)
            for ref_id, shape in courtyards.items():
                if (not lock.comp_ref or ref == ref_id) and shape.intersects(zone):
                    report.component_keepout_violations.append(dict(comp_id=ref_id, region_id=f"forbid_zone:{lock.comp_ref}"))
    report.board_edge_violations = list(dict.fromkeys(report.board_edge_violations))
    for ref in sorted(fixed):
        original, actual = originals.get(ref, fallback.get(ref)), poses.get(ref)
        if original is None or actual is None or actual.layer != original.layer or (
            dist(_pose_xy(actual), _pose_xy(original)) > GEOMETRY_EPS_MM
            or abs(_angle_delta(actual.angle_deg, original.angle_deg)) > GEOMETRY_EPS_MM
        ):
            report.fixed_comp_violations.append(ref)
    for ref, shape in courtyards.items():
        side = poses[ref].layer
        if (ref not in original_overhang and buffered_outline is not None and not buffered_outline.covers(shape)
                or shape.intersects(cutouts)):
            report.out_of_board_comps.append(ref)
        if (side == "BOTTOM" and contract.layer_policy.policy == "top_only" and ref not in exempt) or (
            ref in locked_layers and locked_layers[ref] != side
        ):
            report.layer_policy_violations.append(ref)
        for region, geometry in keepouts:
            if region.bound_comp_id == ref or ref in region.except_comp_ids:
                continue
            if region.applies_to([1 if side == "TOP" else 2]) and (
                not region.prohibit_types or "COMPONENT" in {p.upper() for p in region.prohibit_types}
            ) and shape.intersects(geometry):
                report.component_keepout_violations.append(dict(comp_id=ref, region_id=region.region_id))
    for index, item in enumerate(contract.intents):
        if item.kind != "region_constraint" or "COMPONENT" not in map(str.upper, item.prohibit_types):
            continue
        if item.mode == "keepin" and item.strength.startswith("S"):
            # Excess is reported as a soft residual, never a physical defect.
            continue
        check = primitive_evaluation(item, board, poses, courtyards)
        for ref in check.violated_refs:
            if item.scope == "component_bound" and any(
                d["comp_id"] == ref and d["region_id"].startswith(f"cpco_ko_{refs[item.owner_ref]}")
                for d in report.component_keepout_violations
            ):
                continue
            report.component_keepout_violations.append(dict(
                comp_id=ref, region_id=evaluation_id(item, index), reason=item.mode))
    report.layer_policy_violations.extend(sorted(set(locked_layers) - poses.keys()))
    for side in ("TOP", "BOTTOM"):
        ids = sorted(ref for ref, pose in poses.items() if pose.layer == side)
        if len(ids) < 2:
            continue
        shapes = [courtyards[ref] for ref in ids]
        a, b = STRtree(shapes).query(shapes, predicate="intersects")
        report.overlap_pairs.extend((ids[i], ids[j]) for i, j in zip(a, b)
                                    if i < j and shapes[i].intersection(shapes[j]).area >= _OVERLAP_AREA_MM2)
    report.overlap_pairs.sort()
    _check_templates(contract, refs, originals | {k: v for k, v in fallback.items() if k not in originals},
                     poses, report, {refs.get(r, r) for r in rigid_edge_unlocks}, policies)
    return edge_checks


def _edge_distances(bounds, outline):
    return dict(LEFT=bounds[0] - outline[0], BOTTOM=bounds[1] - outline[1],
                RIGHT=outline[2] - bounds[2], TOP=outline[3] - bounds[3])


def _check_templates(contract, refs, originals, poses, report, rigid_edge_unlocks, policies):
    drift_values = []
    for group in contract.module_groups:
        offsets = group.template_offsets_mm
        anchor = group.anchor_ref or next((ref for ref, (x, y, angle) in sorted(offsets.items())
                                          if x == y == 0 and angle % 360 == 0), "")
        # Resolve missing offsets against the source pose when an explicit
        # member needs a template. Unannotated groups retain legacy semantics.
        bound = [r for r in group.members if refs.get(r) in policies and (
            policies[refs[r]].mode == "rigid_member"
            or (group.mode == "rigid" and policies[refs[r]].mode == "elastic_member"))]
        if bound:
            anchor = anchor or group.members[0]
            if anchor in refs:
                a = originals[refs[anchor]]
                offsets = offsets.copy()
                defined = {refs.get(r) for r in offsets}
                for r in group.members:
                    if r in refs and refs[r] not in defined:
                        p = originals[refs[r]]
                        offsets[r] = (p.x_mm - a.x_mm, p.y_mm - a.y_mm, p.angle_deg - a.angle_deg)
        if not offsets:
            continue
        if anchor not in refs:
            if group.mode == "rigid":
                report.rigid_drift_violations.append(dict(pack_id=group.pack_id, reason="missing_template_anchor"))
            continue
        ref_id = refs[anchor]
        reference, pose = originals[ref_id], poses[ref_id]
        delta = _angle_delta(pose.angle_deg, reference.angle_deg)
        rotation = radians(delta if group.allow_rotation else 0)
        c, s = cos(rotation), sin(rotation)
        protected = {ref_id, *(refs.get(ref, ref) for ref in group.core_locked_members)}
        for ref, (dx, dy, da) in offsets.items():
            if ref not in refs:
                if group.mode == "rigid":
                    report.rigid_drift_violations.append(dict(pack_id=group.pack_id, comp_ref=ref, reason="missing_component"))
                continue
            member = poses[refs[ref]]
            expected_xy = pose.x_mm + dx * c - dy * s, pose.y_mm + dx * s + dy * c
            expected_angle = (pose.angle_deg if group.allow_rotation else reference.angle_deg) + da
            drift_mm = dist(_pose_xy(member), expected_xy)
            drift_deg = abs(_angle_delta(member.angle_deg, expected_angle))
            drift_values.append(drift_mm)
            tolerance = _RIGID_TRANSLATION_TOL_MM
            policy = policies.get(member.comp_id)
            if policy and policy.mode == "free":
                continue
            if (member.comp_id in rigid_edge_unlocks and member.comp_id != ref_id
                    and (policy or member.comp_id not in protected)
                    and group.supports_elastic_shift(member.designator, policy)):
                tolerance += (policy.max_drift_mm if policy and policy.max_drift_mm is not None
                              else group.edge_fallback_tolerance_mm)
            rigid = group.mode == "rigid" or (policy and policy.mode == "rigid_member")
            if rigid and (drift_mm > tolerance or drift_deg > _RIGID_ANGLE_TOL_DEG
                          or member.layer != originals[refs[ref]].layer):
                report.rigid_drift_violations.append(dict(pack_id=group.pack_id, comp_id=member.comp_id,
                                                         drift_mm=drift_mm, drift_deg=drift_deg))
    report.template_mean_drift_mm = mean(drift_values) if drift_values else 0


def _segment_identity(track):
    return (track.id, track.net, track.layer_id, track.width_mm, track.start_x_mm,
            track.start_y_mm, track.end_x_mm, track.end_y_mm, track.arc_angle_deg or 0)


def _neck_components(graph, narrow):
    """Walk only narrow copper. Full-width trunks and vias cannot relay a pad anchor."""
    indices = {i for i, obj in enumerate(graph.copper) if obj.kind == "TRACK" and obj.ref in narrow}
    links = defaultdict(set)
    anchored = set()
    for a, b in graph.contacts:
        if a in indices and b in indices:
            links[a].add(b)
            links[b].add(a)
        elif a in indices and graph.copper[b].kind == "PAD":
            anchored.add(a)
        elif b in indices and graph.copper[a].kind == "PAD":
            anchored.add(b)
    seen = set()
    while indices:
        stack = [indices.pop()]
        component = set()
        while stack:
            i = stack.pop()
            component.add(i)
            stack.extend(links[i] & indices)
            indices.difference_update(links[i])
        refs = {graph.copper[i].ref for i in component}
        seen.update(refs)
        yield sorted(refs), bool(component & anchored)
    for ref in sorted(narrow.keys() - seen):
        yield [ref], False


def _width_checks(baseline, routing, contract, graph, report):
    """Return per-track clearances only after independently certifying the entire neck."""
    original = {_segment_identity(track) for track in baseline.tracks}
    by_net = defaultdict(list)
    for track in routing.tracks:
        by_net[track.net].append(track)
    effective = {}
    for rule in contract.net_classes:
        profile = rule.width_profile
        nominal = profile.nominal_width_mm if profile else rule.width_mm
        neck = profile.neck_down if profile else None
        strict = profile is None or profile.enforcement == "strict"
        legacy = profile is None and rule.provenance == "legacy_derived_contract"
        for net in set(rule.nets):
            narrow = {}
            for t in by_net[net]:
                if t.width_mm + GEOMETRY_EPS_MM >= nominal or (legacy and _segment_identity(t) in original):
                    continue
                if neck and t.width_mm + GEOMETRY_EPS_MM >= neck.min_width_mm:
                    narrow[t.id] = t
                    continue
                if strict:
                    report.track_width_violations.append(dict(
                        object_ref=t.id, net=net, layer_id=t.layer_id, actual_mm=t.width_mm,
                        min_mm=neck.min_width_mm if neck else nominal,
                        reason="below_min_neck_width" if neck else "unauthorized_neck_down"))
            valid = set(narrow)
            if narrow:
                for refs, anchored in _neck_components(graph, narrow):
                    length = fsum(track_length_mm(narrow[ref]) for ref in refs)
                    info = dict(objects=refs, net=net, layer_id=narrow[refs[0]].layer_id)
                    if not anchored:
                        valid.difference_update(refs)
                        if strict:
                            report.track_width_violations.append(dict(**info, reason="unanchored_neck_down"))
                    if length > neck.max_length_mm + GEOMETRY_EPS_MM:
                        valid.difference_update(refs)
                        if strict:
                            report.track_width_violations.append(dict(
                                **info, reason="neck_length_exceeded", actual_mm=length, max_mm=neck.max_length_mm))
            for t in by_net[net]:
                gap = rule.clearance_mm
                if t.id in valid and neck.min_clearance_mm is not None:
                    gap = neck.min_clearance_mm
                effective[t.id] = max(effective.get(t.id, 0), gap)
    return effective


def _copper_checks(board, contract, copper, outline, cutouts, report, rules, track_clearances, generated_tracks):
    clearance = {}
    for rule in contract.net_classes:
        for net in rule.nets:
            clearance[net] = max(rule.clearance_mm, clearance.get(net, 0))
    radius = max(CONTACT_TOL_MM, board.default_clearance_mm, rules.native_track_mm,
                 rules.native_contact_mm, *clearance.values())
    active = set(board.active_copper_layers)
    keepouts = [(r, r.polygon, set(map(str.upper, r.prohibit_types)))
                for r in board.geometry_regions if r.kind == "keepout"]
    keepins = [(r, r.polygon) for r in board.geometry_regions if r.kind == "route_keepin"]
    buffered_outline = outline.buffer(GEOMETRY_EPS_MM - rules.copper_to_edge_mm) if outline is not None else None
    if rules.copper_to_edge_mm:
        cutouts = cutouts.buffer(rules.copper_to_edge_mm - GEOMETRY_EPS_MM)
    for item in copper:
        if item.kind in {"TRACK", "VIA"} or rules.copper_to_edge_mm:
            if (buffered_outline is not None and not buffered_outline.covers(item.geometry)) or item.geometry.intersects(cutouts):
                report.copper_out_of_board_violations.append(dict(object_ref=item.ref, kind=item.kind,
                                                                 layer_ids=list(item.layers)))
        if item.kind in {"TRACK", "VIA"}:
            if not item.layers or set(item.layers) - active:
                report.invalid_copper_layers.append(dict(object_ref=item.ref, layer_ids=list(item.layers)))
            for layer in item.layers:
                regions = [(r, p) for r, p in keepins if r.applies_to([layer])]
                if regions and not unary_union([p for _, p in regions]).covers(item.geometry):
                    report.copper_keepout_violations.append(dict(
                        object_ref=item.ref, kind=item.kind, layer_id=layer, region_id="route_keepin"))
        if item.kind == "PAD":
            continue
        kind = item.kind
        if kind == "COPPER" and item.feature_role == "derived_teardrop":
            kind = "TRACK"
        solid_fill = kind == "COPPER" and item.feature_role == "fixed_copper"
        for region, shape, prohibited in keepouts:
            if prohibited and kind not in prohibited and not (solid_fill and "FILL" in prohibited):
                continue
            layers = [layer for layer in item.layers if region.applies_to([layer])]
            if layers and item.geometry.intersects(shape):
                report.copper_keepout_violations.append(dict(object_ref=item.ref, kind=item.kind,
                                                             layer_ids=layers, region_id=region.region_id))

    def requirement(obj):
        if obj.kind == "TRACK" and obj.ref in track_clearances:
            return track_clearances[obj.ref]
        return clearance.get(obj.net, board.default_clearance_mm)

    for i, j, layer in nearby_copper(copper, radius):
        a, b = copper[i], copper[j]
        if a.net == b.net:
            continue
        gap = copper_gap(a, b)
        minimum = max(requirement(a), requirement(b))
        if ((a.kind == "TRACK" and a.ref in generated_tracks)
                or (b.kind == "TRACK" and b.ref in generated_tracks)):
            if a.kind == b.kind == "TRACK":
                minimum = max(minimum, rules.native_track_mm)
            elif a.kind in {"PAD", "VIA"} or b.kind in {"PAD", "VIA"}:
                minimum = max(minimum, rules.native_contact_mm)
        short = gap == 0
        # Footprint pin pitch is governed by the land pattern; still detect pad-to-pad shorts.
        if short or (a.kind != "PAD" or b.kind != "PAD") and gap + GEOMETRY_EPS_MM < minimum:
            a, b = sorted((a, b), key=lambda obj: (obj.kind, obj.ref))
            report.copper_clearance_violations.append(dict(
                objects=[a.ref, b.ref], kinds=[a.kind, b.kind], nets=[a.net, b.net], layer_id=layer,
                clearance_mm=gap, required_clearance_mm=minimum, short=short,
            ))
    report.copper_clearance_violations.sort(key=lambda rule: (rule["layer_id"], rule["objects"]))


def _weighted_median(values: list[tuple[float, float]]) -> float | None:
    if not values:
        return None
    pairs = sorted(values, key=lambda item: item[0])
    total = sum(w for _, w in pairs)
    if total <= 0:
        return pairs[0][0]
    acc = 0.0
    for val, w in pairs:
        acc += w
        if acc >= total * 0.5:
            return val
    return pairs[-1][0]


def _measure_diff_pair_skew_and_coupling(pair, lengths, routing):
    from shapely.geometry import LineString
    from .copper import _track_points

    def net_length(net, polarity):
        if len(pair.stages) >= 2:
            total = 0.0
            ok = True
            for src, dst in zip(pair.stages, pair.stages[1:]):
                out_eps = [e for e in src.endpoint_refs if e.role == f"diff_{polarity}_out" and e.net == net]
                in_eps = [e for e in dst.endpoint_refs if e.role == f"diff_{polarity}_in" and e.net == net]
                if not out_eps or not in_eps:
                    ok = False
                    break
                m = lengths.measure(out_eps[0], in_eps[0])
                if m.length_mm is None:
                    ok = False
                    break
                total += m.length_mm
            if ok:
                return total
        trks = [t for t in routing.tracks if t.net == net]
        return fsum(track_length_mm(t) for t in trks) if trks else None

    pos_len = net_length(pair.positive_net, "pos")
    neg_len = net_length(pair.negative_net, "neg")
    skew_mm = abs(pos_len - neg_len) if (pos_len is not None and neg_len is not None) else None
    skew_pass = (skew_mm is not None and skew_mm <= pair.max_skew_mm + 1e-9) if pair.max_skew_mm is not None else True

    pos_tracks = [t for t in routing.tracks if t.net == pair.positive_net]
    neg_by_layer = defaultdict(list)
    for t in routing.tracks:
        if t.net == pair.negative_net:
            neg_by_layer[t.layer_id].append((LineString(_track_points(t)), t.width_mm))
    gap_samples: list[tuple[float, float]] = []
    coupled_len = 0.0
    total_pos_len = 0.0
    couple_threshold = max(pair.gap_mm * 2.5, pair.gap_mm + 0.5)
    for tp in pos_tracks:
        tlen = track_length_mm(tp)
        if tlen <= 0:
            continue
        total_pos_len += tlen
        candidates = neg_by_layer.get(tp.layer_id)
        if not candidates:
            continue
        line_p = LineString(_track_points(tp))
        best_gap = min(max(0.0, line_p.distance(line_n) - 0.5 * (tp.width_mm + wn))
                       for line_n, wn in candidates)
        gap_samples.append((best_gap, tlen))
        if best_gap <= couple_threshold + 1e-9:
            coupled_len += tlen
    observed_gap = _weighted_median(gap_samples)
    coupling_ratio = (coupled_len / total_pos_len) if total_pos_len > 0 else None
    coupling_pass = (
        (observed_gap is not None and observed_gap <= pair.gap_mm * 2.0 + 0.15)
        if (pos_tracks and any(neg_by_layer.values()))
        else True
    )
    return {
        "positive_length_mm": pos_len,
        "negative_length_mm": neg_len,
        "skew_mm": skew_mm,
        "max_skew_mm": pair.max_skew_mm,
        "skew_pass": skew_pass,
        "target_gap_mm": pair.gap_mm,
        "observed_gap_mm": observed_gap,
        "coupling_ratio": coupling_ratio,
        "coupling_pass": coupling_pass,
    }


def _connectivity_checks(view, routing, contract, report, target_nets, target_endpoints):
    graph = view.certain
    lengths = RoutedLengthView(view)
    topology = IntendedTopologyView(view)
    compatible, _, _ = view.compat.connectivity(target_nets, target_endpoints)
    connected, unrouted_nets, multi_nets = graph.connectivity(target_nets, target_endpoints)
    names = {key: graph.copper[graph.endpoints[key][0]].ref
             for key in graph.selected_endpoints(target_nets, target_endpoints)}
    report.connected_endpoints = report.certain_connected_endpoints = len(connected)
    report.compat_connected_endpoints = len(compatible)
    report.ambiguous_contact_count = sum(e.physical_state == "numerically_ambiguous" for e in view.evidence)
    # Report every terminal whose reachable peers change, including the
    # already connected side of a historical bridge.
    peers = defaultdict(set)
    for key in names:
        for index in graph.endpoints[key]:
            peers[view.compat.root(index)].add(graph.root(index))
    report.endpoints_dependent_on_ambiguous_contacts = sorted(
        names[key] for key in names if any(len(peers[view.compat.root(i)]) > 1 for i in graph.endpoints[key])
    )
    report.total_endpoints = len(names)
    report.endpoint_connectivity_ratio = len(connected) / len(names) if names else 1.0
    report.unconnected_endpoints = sorted(names[key] for key in names.keys() - connected)
    report.unrouted_nets = unrouted_nets
    report.net_routed_ratio = (multi_nets - len(unrouted_nets)) / multi_nets if multi_nets else 1.0
    for pair in contract.decoupling:
        if target_nets is not None and pair.power_net not in target_nets:
            continue
        cap, target = pair.cap_endpoint, pair.target_endpoint
        a = graph.endpoint_indices(cap) if cap else []
        b = graph.endpoint_indices(target) if target else []
        geom_dist, routed_len = None, None
        uncertain = contract.length_metric != "trace_centerline_2d"
        max_routed = pair.max_routed_len_mm or pair.max_dist_mm
        if a and b:
            geom_dist = graph.copper[a[0]].center.distance(graph.copper[b[0]].center)
            if not uncertain:
                measurement = lengths.measure(cap, target)
                routed_len, uncertain = measurement.length_mm, measurement.uncertain
        cap_identity = (cap.comp_id, cap.pad_number, cap.pad_id) if cap else pair.cap_ref
        target_identity = ((target.comp_id, target.pad_number, target.pad_id) if target
                           else (pair.target_ic, pair.target_pin))
        endpoint_digest = digest(["decoupling", cap_identity, target_identity, pair.power_net])
        report.decoupling_reports.append(DecouplingAuditItem(
            constraint_id=pair.intent_id or endpoint_digest,
            endpoint_digest=endpoint_digest,
            parameter_digest=digest(["decoupling_params", pair.max_dist_mm, max_routed]),
            cap_ref=pair.cap_ref or (cap.designator if cap else ""),
            target_ic=pair.target_ic or (target.designator if target else ""),
            target_pin=target.pad_number if target else pair.target_pin, power_net=pair.power_net,
            pad_geom_dist_mm=geom_dist, routed_path_len_mm=routed_len, max_dist_mm=pair.max_dist_mm,
            max_routed_len_mm=max_routed, geom_pass=geom_dist is not None and geom_dist <= pair.max_dist_mm + 1e-9,
            routed_pass=routed_len is not None and routed_len <= max_routed + 1e-9, length_uncertain=uncertain,
        ))
    for pair in contract.diff_pairs:
        nets = (pair.positive_net, pair.negative_net)
        if target_nets is not None and not set(nets).intersection(target_nets):
            continue
        counts = {net: sum(via.net == net for via in routing.vias) for net in nets}
        distribution = Counter(track.layer_id for track in routing.tracks if track.net in nets)
        relevant = {endpoint for endpoint in names if endpoint[-1] in nets}
        present = len(relevant & connected)
        chain_pass, crossings, bypasses = topology.check(pair)
        conflicts = [v for v in report.copper_clearance_violations if set(v["nets"]) == set(nets)]
        skew_metrics = _measure_diff_pair_skew_and_coupling(pair, lengths, routing)
        report.diff_pair_reports.append(DiffPairAuditItem(
            constraint_id=digest(["diff_pair", pair.name, nets, pair.flow_chain,
                                  [sorted(digest(e.model_dump()) for e in s.endpoint_refs) for s in pair.stages]]),
            pair_name=pair.name, positive_net=pair.positive_net, negative_net=pair.negative_net,
            via_count=sum(counts.values()), vias_per_net=counts, max_vias=pair.max_vias,
            via_pass=max(counts.values()) <= pair.max_vias,
            track_layer_distribution=dict(sorted(distribution.items())),
            connected_endpoints=present, total_endpoints=len(relevant),
            endpoint_connectivity_ratio=present / len(relevant) if relevant else 0.0,
            unconnected_endpoints=sorted(names[key] for key in relevant - connected),
            flow_chain_pass=chain_pass, polarity_crossings=crossings, bypass_violations=bypasses,
            same_layer_copper_conflicts=conflicts, projection_crossings=_projections(graph, *nets),
            **skew_metrics,
        ))
    return lengths


def _projections(graph, positive, negative):
    """Intersect actual centre lines, including discretized arcs. Never a Tier 0 test."""
    by_net = defaultdict(list)
    for obj in graph.copper:
        if obj.centerline is not None and obj.net in (positive, negative):
            by_net[obj.net].append(obj)
    neg = by_net[negative]
    tree = STRtree([obj.centerline for obj in neg])
    events = []
    for a in by_net[positive]:
        for index in tree.query(a.centerline, predicate="crosses"):
            b = neg[index]
            if a.layers == b.layers:
                continue
            intersection = a.centerline.intersection(b.centerline)
            for point in getattr(intersection, "geoms", [intersection]):
                if point.geom_type == "Point":
                    events.append(dict(objects=[a.ref, b.ref], layer_ids=[a.layers[0], b.layers[0]],
                                       x_mm=point.x, y_mm=point.y))
    return sorted(events, key=lambda e: (e["objects"], e["x_mm"], e["y_mm"]))


@measure("audit_ms")
def audit_board_v2(
    board: BoardIRv2, placement: PlacementPlanV2 | None = None, routing: RoutingResultV2 | None = None,
    contract: Contractv2 | None = None, *, baseline_board: BoardIRv2 | None = None,
    target_nets=None, target_endpoints=(), rigid_edge_unlocks=(),
    pour_realization_mode: PourRealizationMode = "disabled",
) -> AuditReportV2:
    """Audit proposed or current geometry in millimeters against the baseline board."""
    baseline = baseline_board if baseline_board is not None else board
    contract = contract if contract is not None else Contractv2()
    if any(not p.cap_endpoint or not p.target_endpoint for p in contract.decoupling) or any(
        p.flow_chain and not p.stages for p in contract.diff_pairs
    ):
        from ..adapters.resolve import resolve_contract_v2
        contract, _ = resolve_contract_v2(board, contract)
    contract = effective_contract(board, contract)
    original = baseline is board and placement is None and routing is None
    routing = routing if routing is not None else RoutingResultV2.from_board(board)
    poses = {c.id: ComponentPoseV2.from_component(c) for c in board.components}
    reported_pins = board.pin_net_identity()
    pin_net_invariant = reported_pins == baseline.pin_net_identity()
    if placement is not None:
        for pose in placement.poses:
            if pose.comp_id not in poses:
                raise ValueError(f"Placement refers to unknown component {pose.comp_id!r}")
            if pose.designator and pose.designator != poses[pose.comp_id].designator:
                pin_net_invariant = False
            poses[pose.comp_id] = pose
    report = AuditReportV2(project_name=board.project_name, length_metric=contract.length_metric,
                           pin_net_invariant=pin_net_invariant,
                           pin_net_digest=digest(reported_pins), ambiguities=contract.ambiguities)
    outline, cutouts = _outline(board)
    courtyards = {c.id: courtyard_world(c, poses[c.id]) for c in board.components}
    edge_checks = _placement_checks(board, baseline, poses, contract, outline, cutouts, report, rigid_edge_unlocks,
                                    courtyards=courtyards)
    preview = (realize_pours_conservative(board, placement, routing, contract)
               if pour_realization_mode == "conservative_preview" else None)
    copper = list(copper_primitives(board, poses, routing, preview_fills=preview,
                                    native_verified=pour_realization_mode == "native_verified"))
    rules = resolve_effective_rules(board, contract)
    check_preserved(board, baseline, routing, report)
    check_layer_operations(baseline, contract, routing, copper, report)
    check_manufacturing(board, poses, routing, copper, outline, cutouts, rules, report)
    baseline_copper = copper if original else copper_primitives(
        baseline, {c.id: ComponentPoseV2.from_component(c) for c in baseline.components},
        baseline,
    )
    graph = ElectricalConnectivityView(copper, baseline_copper=baseline_copper)
    clearances = _width_checks(baseline, routing, contract, graph.certain, report)
    generated_tracks = {t.id for t in routing.tracks if t.ownership == "router_generated"}
    _copper_checks(board, contract, copper, outline, cutouts, report, rules, clearances, generated_tracks)
    report.electrical_partition_digest = digest(graph.electrical_partition())
    lengths = _connectivity_checks(graph, routing, contract, report, target_nets, target_endpoints)
    locked = {item.id: item for item in (*baseline.tracks, *baseline.vias) if item.locked}
    routes = {item.id: item for item in (*routing.tracks, *routing.vias)}
    locked_regions = {r.region_id: r for r in baseline.geometry_regions if r.kind == "copper_zone" and r.locked
                      and r.mutation_policy != "derived_rebuildable"}
    regions = {r.region_id: r for r in board.geometry_regions if r.kind == "copper_zone"}
    report.locked_copper_violations = sorted(
        [ref for ref, item in locked.items() if routes.get(ref) != item]
        + [ref for ref, item in locked_regions.items() if regions.get(ref) != item]
    )
    report.total_track_length_mm = fsum(track_length_mm(track) for track in routing.tracks)
    report.via_count = len(routing.vias)
    report.bottom_component_count = sum(pose.layer == "BOTTOM" for pose in poses.values())
    evaluate_intents(board, contract, placement, poses, courtyards, outline, report, copper, target_nets, edge_checks,
                     routing=routing, lengths=lengths)
    _record_defect_geometry(report, poses, copper)
    return report
