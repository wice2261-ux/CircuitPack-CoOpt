"""Independent placement, copper DRC, and connectivity verification."""

from collections import Counter, defaultdict
from itertools import pairwise
from math import cos, dist, fsum, radians, sin
from statistics import mean

from pydantic import Field
from shapely import STRtree
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from .._geometry import courtyard_world
from ..protocol import BoardIRv2, ComponentPoseV2, Contractv2, PlacementPlanV2, RoutingResultV2
from ..protocol.board import ProtocolModel
from .copper import CONTACT_TOL_MM, GEOMETRY_EPS_MM, CopperGraph, copper_primitives, nearby_copper, track_length_mm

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
    flow_chain_pass: bool
    polarity_crossings: list[tuple[str, str]] = Field(default_factory=list)


class AuditReportV2(ProtocolModel):
    project_name: str = ""
    pin_net_invariant: bool = True
    overlap_pairs: list[tuple[str, str]] = Field(default_factory=list)
    out_of_board_comps: list[str] = Field(default_factory=list)
    component_keepout_violations: list[dict] = Field(default_factory=list)
    copper_keepout_violations: list[dict] = Field(default_factory=list)
    copper_clearance_violations: list[dict] = Field(default_factory=list)
    copper_out_of_board_violations: list[dict] = Field(default_factory=list)
    invalid_copper_layers: list[dict] = Field(default_factory=list)
    fixed_comp_violations: list[str] = Field(default_factory=list)
    locked_copper_violations: list[str] = Field(default_factory=list)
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

    def lexicographic_key(self) -> tuple:
        """Ascending rank, with all hard and statutory results ahead of soft costs."""
        hard = int(not self.pin_net_invariant) + sum(map(len, (
            self.overlap_pairs, self.out_of_board_comps, self.component_keepout_violations,
            self.copper_keepout_violations, self.copper_clearance_violations, self.copper_out_of_board_violations,
            self.invalid_copper_layers, self.fixed_comp_violations, self.locked_copper_violations,
        )))
        rule_violations = sum(map(len, (self.layer_policy_violations, self.board_edge_violations,
                                       self.rigid_drift_violations)))
        decoupling = sum((not item.geom_pass) + (not item.routed_pass) for item in self.decoupling_reports)
        pairs = sum((not item.via_pass) + (not item.flow_chain_pass) + len(item.polarity_crossings)
                    for item in self.diff_pair_reports)
        statute = self.total_endpoints - self.connected_endpoints + rule_violations + decoupling + pairs
        return (hard, statute, -self.endpoint_connectivity_ratio, -self.net_routed_ratio,
                self.total_track_length_mm, self.via_count, self.bottom_component_count, self.template_mean_drift_mm)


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


def bottom_exemptions(contract, refs):
    return {refs.get(ref, ref) for waiver in contract.equity_waivers
            if waiver.verified and waiver.waived_rule == "top_only_allow_bottom"
            for ref in waiver.target_refs}


def _placement_checks(board, baseline, poses, contract, outline, cutouts, report, rigid_edge_unlocks=()):
    by_id = {c.id: c for c in board.components}
    refs = {c.designator: c.id for c in board.components} | {c.id: c.id for c in board.components}
    originals = {c.id: ComponentPoseV2.from_component(c) for c in baseline.components}
    fallback = {c.id: ComponentPoseV2.from_component(c) for c in board.components}
    courtyards = {ref: courtyard_world(comp, poses[ref]) for ref, comp in by_id.items()}
    keepouts = [(r, r.polygon) for r in board.geometry_regions if r.kind == "keepout"]
    buffered_outline = outline.buffer(GEOMETRY_EPS_MM) if outline is not None else None
    fixed = {c.id for c in baseline.components if c.locked} | {c.id for c in board.components if c.locked}
    original_overhang = set()
    exempt = bottom_exemptions(contract, refs)
    locked_layers = {refs.get(ref, ref): side for ref, side in contract.layer_policy.locked_layers.items()}
    for lock in contract.spatial_locks:
        ref = refs.get(lock.comp_ref)
        if lock.lock_type == "fixed":
            fixed.add(ref or lock.comp_ref)
        elif lock.lock_type == "board_edge":
            if ref is None or outline is None:
                report.board_edge_violations.append(lock.comp_ref)
                continue
            initial = courtyard_world(by_id[ref], originals.get(ref, fallback[ref]))
            if lock.allow_courtyard_overhang:
                fixed.add(ref)
                original_overhang.add(ref)
            old_distance = _edge_distances(initial.bounds, outline.bounds)
            edge = lock.edge if lock.edge in old_distance else min(old_distance, key=lambda e: abs(old_distance[e]))
            current = _edge_distances(courtyards[ref].bounds, outline.bounds)
            if abs(current[edge] - old_distance[edge]) > lock.edge_tolerance_mm:
                report.board_edge_violations.append(ref)
        elif lock.zone_bbox is not None:
            zone = box(*lock.zone_bbox.bounds)
            for ref_id, shape in courtyards.items():
                if (not lock.comp_ref or ref == ref_id) and shape.intersects(zone):
                    report.component_keepout_violations.append(dict(comp_id=ref_id, region_id=f"forbid_zone:{lock.comp_ref}"))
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
            if region.applies_to([1 if side == "TOP" else 2]) and (
                not region.prohibit_types or "COMPONENT" in {p.upper() for p in region.prohibit_types}
            ) and shape.intersects(geometry):
                report.component_keepout_violations.append(dict(comp_id=ref, region_id=region.region_id))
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
                     poses, report, set(rigid_edge_unlocks))


def _edge_distances(bounds, outline):
    return dict(LEFT=bounds[0] - outline[0], BOTTOM=bounds[1] - outline[1],
                RIGHT=outline[2] - bounds[2], TOP=outline[3] - bounds[3])


def _check_templates(contract, refs, originals, poses, report, rigid_edge_unlocks):
    drift_values = []
    for group in contract.module_groups:
        offsets = group.template_offsets_mm
        if not offsets:
            continue
        anchor = group.anchor_ref or next((ref for ref, (x, y, angle) in sorted(offsets.items())
                                          if x == y == 0 and angle % 360 == 0), "")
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
            if (group.allow_edge_fallback_elastic and member.comp_id in rigid_edge_unlocks
                    and member.comp_id not in protected and member.designator.startswith(("C", "R", "L", "FB"))):
                tolerance = group.edge_fallback_tolerance_mm + _RIGID_TRANSLATION_TOL_MM
            if group.mode == "rigid" and (drift_mm > tolerance or drift_deg > _RIGID_ANGLE_TOL_DEG
                                          or member.layer != originals[refs[ref]].layer):
                report.rigid_drift_violations.append(dict(pack_id=group.pack_id, comp_id=member.comp_id,
                                                         drift_mm=drift_mm, drift_deg=drift_deg))
    report.template_mean_drift_mm = mean(drift_values) if drift_values else 0


def _copper_checks(board, contract, copper, outline, cutouts, report):
    clearance = {}
    for rule in contract.net_classes:
        for net in rule.nets:
            clearance[net] = max(rule.clearance_mm, clearance.get(net, 0))
    radius = max(CONTACT_TOL_MM, board.default_clearance_mm, *clearance.values())
    active = set(board.active_copper_layers)
    keepouts = [(r, r.polygon) for r in board.geometry_regions if r.kind == "keepout"]
    keepins = [(r, r.polygon) for r in board.geometry_regions if r.kind == "route_keepin"]
    buffered_outline = outline.buffer(GEOMETRY_EPS_MM) if outline is not None else None
    for item in copper:
        if item.kind in {"TRACK", "VIA"}:
            if not item.layers or set(item.layers) - active:
                report.invalid_copper_layers.append(dict(object_ref=item.ref, layer_ids=list(item.layers)))
            if (buffered_outline is not None and not buffered_outline.covers(item.geometry)) or item.geometry.intersects(cutouts):
                report.copper_out_of_board_violations.append(dict(object_ref=item.ref, kind=item.kind,
                                                                 layer_ids=list(item.layers)))
            for layer in item.layers:
                regions = [(r, p) for r, p in keepins if r.applies_to([layer])]
                if regions and not unary_union([p for _, p in regions]).covers(item.geometry):
                    report.copper_keepout_violations.append(dict(
                        object_ref=item.ref, kind=item.kind, layer_id=layer, region_id="route_keepin"))
        if item.kind == "PAD":
            continue
        for region, shape in keepouts:
            prohibited = {flag.upper() for flag in region.prohibit_types}
            layers = [layer for layer in item.layers if region.applies_to([layer])]
            if layers and (not prohibited or item.kind in prohibited or "COPPER" in prohibited) and (
                item.geometry.intersects(shape)
            ):
                report.copper_keepout_violations.append(dict(object_ref=item.ref, kind=item.kind,
                                                             layer_ids=layers, region_id=region.region_id))

    contacts = set()
    for i, j, layer in nearby_copper(copper, radius):
        a, b = copper[i], copper[j]
        gap = a.geometry.distance(b.geometry)
        if a.net and a.net == b.net:
            if gap <= CONTACT_TOL_MM:
                contacts.add((i, j))
            continue
        if not a.net and not b.net:
            continue
        minimum = max(clearance.get(a.net, board.default_clearance_mm), clearance.get(b.net, board.default_clearance_mm))
        short = a.geometry.intersects(b.geometry)
        # Footprint pin pitch is governed by the land pattern; still detect pad-to-pad shorts.
        if short or (a.kind != "PAD" or b.kind != "PAD") and gap + GEOMETRY_EPS_MM < minimum:
            report.copper_clearance_violations.append(dict(
                objects=[a.ref, b.ref], kinds=[a.kind, b.kind], nets=[a.net, b.net], layer_id=layer,
                clearance_mm=gap, required_clearance_mm=minimum, short=short,
            ))
    report.copper_clearance_violations.sort(key=lambda rule: (rule["layer_id"], rule["objects"]))
    return CopperGraph(copper, sorted(contacts))


def _connectivity_checks(graph, routing, contract, report, target_nets, target_endpoints):
    connected, unrouted_nets, multi_nets = graph.connectivity(target_nets, target_endpoints)
    names = {key: graph.copper[graph.endpoints[key][0]].ref
             for key in graph.selected_endpoints(target_nets, target_endpoints)}
    report.connected_endpoints = len(connected)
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
        max_routed = pair.max_routed_len_mm or pair.max_dist_mm
        if a and b:
            geom_dist = graph.copper[a[0]].center.distance(graph.copper[b[0]].center)
            routed_len = graph.routed_distance(cap, target)
        report.decoupling_reports.append(DecouplingAuditItem(
            cap_ref=pair.cap_ref or (cap.designator if cap else ""),
            target_ic=pair.target_ic or (target.designator if target else ""),
            target_pin=target.pad_number if target else pair.target_pin, power_net=pair.power_net,
            pad_geom_dist_mm=geom_dist, routed_path_len_mm=routed_len, max_dist_mm=pair.max_dist_mm,
            max_routed_len_mm=max_routed, geom_pass=geom_dist is not None and geom_dist <= pair.max_dist_mm,
            routed_pass=routed_len is not None and routed_len <= max_routed,
        ))
    for pair in contract.diff_pairs:
        nets = (pair.positive_net, pair.negative_net)
        if target_nets is not None and not set(nets).intersection(target_nets):
            continue
        counts = {net: sum(via.net == net for via in routing.vias) for net in nets}
        distribution = Counter(track.layer_id for track in routing.tracks if track.net in nets)
        relevant = {endpoint for endpoint in names if endpoint[-1] in nets}
        present = len(relevant & connected)
        chain_pass, crossings = _diff_pair_chain(pair, graph)
        report.diff_pair_reports.append(DiffPairAuditItem(
            pair_name=pair.name, positive_net=pair.positive_net, negative_net=pair.negative_net,
            via_count=sum(counts.values()), vias_per_net=counts, max_vias=pair.max_vias,
            via_pass=max(counts.values()) <= pair.max_vias,
            track_layer_distribution=dict(sorted(distribution.items())),
            connected_endpoints=present, total_endpoints=len(relevant),
            endpoint_connectivity_ratio=present / len(relevant) if relevant else 0.0,
            unconnected_endpoints=sorted(names[key] for key in relevant - connected),
            flow_chain_pass=chain_pass, polarity_crossings=crossings,
        ))


def _diff_pair_chain(pair, graph):
    passes = not pair.flow_chain or (
        len(pair.stages) == len(pair.flow_chain)
        and all(ref in (stage.comp_id, stage.designator) for ref, stage in zip(pair.flow_chain, pair.stages))
    )
    crossings = []
    for index, stage in enumerate(pair.stages[1:-1], start=1):
        outside = [endpoint for j, other in enumerate(pair.stages) if j != index
                   for endpoint in other.endpoint_refs]
        for polarity in ("pos", "neg"):
            incoming = [e for e in stage.endpoint_refs if e.role == f"diff_{polarity}_in"]
            outgoing = [e for e in stage.endpoint_refs if e.role == f"diff_{polarity}_out"]
            if (len(incoming) != 1 or len(outgoing) != 1
                    or graph.routed_distance(incoming[0], outgoing[0], avoid=outside) is None):
                passes = False
    for index, (stage, next_stage) in enumerate(pairwise(pair.stages)):
        other_endpoints = [endpoint for j, other in enumerate(pair.stages) if j not in (index, index + 1)
                           for endpoint in other.endpoint_refs]
        centers = []
        for polarity in ("pos", "neg"):
            outgoing = [e for e in stage.endpoint_refs if e.role == f"diff_{polarity}_out"]
            incoming = [e for e in next_stage.endpoint_refs if e.role == f"diff_{polarity}_in"]
            if len(outgoing) != 1 or len(incoming) != 1:
                passes = False
                continue
            a, b = graph.endpoint_indices(outgoing[0]), graph.endpoint_indices(incoming[0])
            if not a or not b:
                passes = False
                continue
            if graph.routed_distance(outgoing[0], incoming[0], avoid=other_endpoints) is None:
                passes = False
            centers.append((graph.copper[a[0]].center, graph.copper[b[0]].center))
        if len(centers) == 2 and LineString(centers[0]).crosses(LineString(centers[1])):
            crossings.append((stage.designator, next_stage.designator))
    return passes, crossings


def audit_board_v2(
    board: BoardIRv2, placement: PlacementPlanV2 | None = None, routing: RoutingResultV2 | None = None,
    contract: Contractv2 | None = None, *, baseline_board: BoardIRv2 | None = None,
    target_nets=None, target_endpoints=(), rigid_edge_unlocks=(),
) -> AuditReportV2:
    """Audit proposed or current geometry in millimeters against the baseline board."""
    baseline = baseline_board if baseline_board is not None else board
    contract = contract if contract is not None else Contractv2()
    if any(not p.cap_endpoint or not p.target_endpoint for p in contract.decoupling) or any(
        p.flow_chain and not p.stages for p in contract.diff_pairs
    ):
        from ..adapters.resolve import resolve_contract_v2
        contract, _ = resolve_contract_v2(board, contract)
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
    report = AuditReportV2(project_name=board.project_name, pin_net_invariant=pin_net_invariant,
                           ambiguities=contract.ambiguities)
    outline, cutouts = _outline(board)
    _placement_checks(board, baseline, poses, contract, outline, cutouts, report, rigid_edge_unlocks)
    copper = list(copper_primitives(board, poses, routing))
    graph = _copper_checks(board, contract, copper, outline, cutouts, report)
    _connectivity_checks(graph, routing, contract, report, target_nets, target_endpoints)
    locked = {item.id: item for item in (*baseline.tracks, *baseline.vias) if item.locked}
    routes = {item.id: item for item in (*routing.tracks, *routing.vias)}
    locked_regions = {r.region_id: r for r in baseline.geometry_regions if r.kind == "copper_zone" and r.locked}
    regions = {r.region_id: r for r in board.geometry_regions if r.kind == "copper_zone"}
    report.locked_copper_violations = sorted(
        [ref for ref, item in locked.items() if routes.get(ref) != item]
        + [ref for ref, item in locked_regions.items() if regions.get(ref) != item]
    )
    report.total_track_length_mm = fsum(track_length_mm(track) for track in routing.tracks)
    report.via_count = len(routing.vias)
    report.bottom_component_count = sum(pose.layer == "BOTTOM" for pose in poses.values())
    return report
