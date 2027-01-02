"""Bridge the full-power CoOpt-v2 Python/Rust engine into the trunk cpco SPI."""

from __future__ import annotations

from math import hypot

from cpco.engines.geometry import (
    bbox_escape_vectors,
    bbox_intersects,
    component_forbidden_bboxes,
    component_local_bbox,
    component_world_bbox,
)
from cpco.ir import (
    BBox2D,
    BoardIR,
    ConstraintContract,
    TrackSegment,
    ViaInstance,
)
from cpco.spi.engine import IdentityPlacementEngine, PlacementEngine, RoutingEngine
from cpco.spi.models import (
    ComponentPose,
    CongestionHotspot,
    DecouplingDetour,
    DiffPairViolation,
    PlacementPlan,
    PlacementRequest,
    RoutingFeedback,
    RoutingOutput,
    RoutingRequest,
    RoutingResult,
)

from coopt_v2.eval import AuditReportV2, audit_board_v2
from coopt_v2.placer.alignment import apply_tex_box_glue_alignment
from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2, NoLegalPlacement
from coopt_v2.planner.placement import PlacementScorer, PortChannelPlacerV2, translate
from coopt_v2.protocol import (
    AnchorHintV2,
    BBox2D as BBox2DV2,
    BoardIRv2,
    ComponentKeepoutV2,
    ComponentPoseV2,
    ComponentV2,
    Contractv2,
    DecouplingV2Constraint,
    DiffPairV2,
    DiffPairV2Constraint,
    GeometryRegion,
    LayerSpecV2,
    LayerPolicyV2,
    ModuleGroupV2,
    NetClassV2,
    NetV2,
    PadV2,
    PlacementPlanV2,
    PlacementRequestV2,
    RoutingOutputV2,
    RoutingRequestV2,
    RoutingResultV2,
    SpatialLockV2,
    TrackV2,
    ViaV2,
)
from coopt_v2.router import resolve_routing_engine


def _rect_poly(box: BBox2D) -> list[tuple[float, float]]:
    return [
        (box.min_x_mm, box.min_y_mm),
        (box.max_x_mm, box.min_y_mm),
        (box.max_x_mm, box.max_y_mm),
        (box.min_x_mm, box.max_y_mm),
    ]


def _v2_box(box: BBox2D | None) -> BBox2DV2 | None:
    if box is None:
        return None
    return BBox2DV2(
        min_x_mm=box.min_x_mm, min_y_mm=box.min_y_mm,
        max_x_mm=box.max_x_mm, max_y_mm=box.max_y_mm,
    )


def _v1_box(box: BBox2DV2) -> BBox2D:
    return BBox2D(
        min_x_mm=box.min_x_mm, min_y_mm=box.min_y_mm,
        max_x_mm=box.max_x_mm, max_y_mm=box.max_y_mm,
    )


def _active_copper_layers(board: BoardIR) -> list[int]:
    copper = [layer.layer_id for layer in board.layers if layer.is_copper and layer.is_active]
    if copper:
        return copper
    if board.copper_layer_count >= 4:
        return [1, 15, 16, 2]
    if board.copper_layer_count == 1:
        return [1]
    return [1, 2]


def board_v1_to_v2(board: BoardIR, placement: PlacementPlan | None = None) -> BoardIRv2:
    """Convert an in-memory v1 BoardIR into an exact-geometry BoardIRv2."""
    active_layers = _active_copper_layers(board)
    pose_by_id = {pose.comp_id: pose for pose in placement.poses} if placement is not None else {}
    regions: list[GeometryRegion] = []
    if board.board_outline_bbox is not None:
        regions.append(GeometryRegion(
            region_id="outline", kind="board_outline", layer_ids=[],
            outer_ring_mm=_rect_poly(board.board_outline_bbox), exact=True,
        ))
    for zone in board.keepouts:
        if zone.bbox is None:
            continue
        prohibit = list(zone.prohibit_types) if zone.prohibit_types else ["COMPONENT", "TRACK", "VIA"]
        regions.append(GeometryRegion(
            region_id=zone.id, kind="keepout",
            layer_ids=[zone.layer_id], prohibit_types=prohibit,
            outer_ring_mm=_rect_poly(zone.bbox), exact=not zone.raw_path,
        ))

    components: list[ComponentV2] = []
    for comp in board.components:
        pose = pose_by_id.get(comp.id)
        x_mm = pose.x_mm if pose is not None else comp.x_mm
        y_mm = pose.y_mm if pose is not None else comp.y_mm
        angle_deg = pose.angle_deg if pose is not None else comp.angle_deg
        layer = pose.layer if pose is not None else comp.layer
        layer_id = 1 if layer == "TOP" else 2
        cbox = component_local_bbox(comp)
        pads: list[PadV2] = []
        for pad in comp.pads:
            is_th = pad.layer_id == 11
            if is_th:
                pad_layers = list(active_layers)
            elif pose is not None and pose.layer != comp.layer and pad.layer_id in (1, 2):
                pad_layers = [3 - pad.layer_id]
            else:
                pad_layers = [pad.layer_id]
            w = pad.width_mm if pad.width_mm > 0 else 0.6
            h = pad.height_mm if pad.height_mm > 0 else 0.6
            pads.append(PadV2(
                pad_number=pad.pad_number, pad_id=pad.pad_id, net=pad.net,
                rel_x_mm=pad.rel_x_mm, rel_y_mm=pad.rel_y_mm,
                width_mm=w, height_mm=h,
                layer_id=pad_layers[0] if not is_th else 11,
                layer_ids=pad_layers, is_through_hole=is_th,
                hole_mm=0.3 if is_th else 0.0, shape=pad.shape,
            ))
        components.append(ComponentV2(
            id=comp.id, designator=comp.designator, package=comp.package, value=comp.value,
            device_title=comp.device_title, layer=layer, layer_id=layer_id,
            x_mm=x_mm, y_mm=y_mm, angle_deg=angle_deg, locked=comp.locked, group_id=comp.group_id,
            sch_sheet=comp.sch_sheet, sch_x=comp.sch_x, sch_y=comp.sch_y,
            courtyard_bbox=_v2_box(cbox), courtyard_polygon_mm=_rect_poly(cbox),
            courtyard_source="footprint" if comp.courtyard_bbox is not None else "pad_envelope",
            pads=pads,
        ))

    layer_types = {layer.layer_id: layer.layer_type for layer in board.layers}
    layers = [
        LayerSpecV2(layer_id=lid, z_index=index, native_layer_type=layer_types.get(lid, "SIGNAL"),
                    side={1: "OUTER_TOP", 2: "OUTER_BOTTOM"}.get(lid, "INNER"))
        for index, lid in enumerate(active_layers)
    ]
    return BoardIRv2(
        project_name=board.project_name, project_path=board.project_path,
        default_track_width_mm=board.default_track_width_mm,
        default_clearance_mm=board.default_clearance_mm,
        board_outline_bbox=_v2_box(board.board_outline_bbox),
        active_copper_layers=active_layers,
        layer_stack=layers, geometry_regions=regions, components=components,
        nets=[NetV2(**n.model_dump()) for n in board.nets],
        diff_pairs=[DiffPairV2(**p.model_dump()) for p in board.diff_pairs],
        tracks=[TrackV2(**t.model_dump()) for t in board.tracks],
        vias=[ViaV2(**v.model_dump()) for v in board.vias],
    )


def contract_v1_to_v2(board_v2: BoardIRv2, contract: ConstraintContract, *, derived=False) -> Contractv2:
    """Convert a v1 ConstraintContract into a resolved Contractv2 with general overhang detection."""
    from coopt_v2.adapters.resolve import resolve_contract_v2

    by_ref = {ref: c for c in board_v2.components for ref in (c.designator, c.id)}
    outline = board_v2.board_outline_bbox

    spatial_locks: list[SpatialLockV2] = []
    for lock in contract.spatial_locks:
        overhang = lock.allow_courtyard_overhang
        # Derived locks already distinguish installed shells from unplaced imports.
        if not derived and lock.lock_type == "board_edge" and outline is not None and lock.comp_ref in by_ref:
            comp = by_ref[lock.comp_ref]
            if comp.courtyard_bbox is not None:
                from coopt_v2._geometry import courtyard_world
                poly = courtyard_world(comp, ComponentPoseV2.from_component(comp))
                minx, miny, maxx, maxy = poly.bounds
                ox0, oy0, ox1, oy1 = outline.bounds
                margin = max(ox0 - minx, oy0 - miny, maxx - ox1, maxy - oy1)
                if 1e-4 < margin <= 3.5:
                    overhang = True
        spatial_locks.append(SpatialLockV2(
            comp_ref=lock.comp_ref, lock_type=lock.lock_type, edge=lock.edge,
            zone_bbox=_v2_box(lock.zone_bbox), allow_courtyard_overhang=overhang,
            facing=lock.facing, mating_clearance_mm=lock.mating_clearance_mm,
        ))

    anchors = [AnchorHintV2(**hint.model_dump()) for hint in contract.anchor_hints]
    keepouts = [ComponentKeepoutV2(**item.model_dump()) for item in contract.component_keepouts]
    if derived:
        # Preserve inferred-rule provenance and let the resolver infer intermediate
        # pair stages only for defaults. Explicit contracts retain their intent.
        resolved, _ = resolve_contract_v2(board_v2)
        from coopt_v2.planner.mating import resolve_edge_locks
        resolved.spatial_locks = resolve_edge_locks(board_v2, spatial_locks)
        resolved.anchor_hints = anchors
        if keepouts:
            resolved.component_keepouts = keepouts
        return resolved

    raw = Contractv2(
        name=contract.name,
        module_groups=[ModuleGroupV2(**g.model_dump()) for g in contract.module_groups],
        diff_pairs=[DiffPairV2Constraint(**p.model_dump()) for p in contract.diff_pairs],
        decoupling=[DecouplingV2Constraint(**d.model_dump()) for d in contract.decoupling],
        layer_policy=LayerPolicyV2(**contract.layer_policy.model_dump()),
        spatial_locks=spatial_locks,
        anchor_hints=anchors,
        component_keepouts=keepouts,
        net_classes=[NetClassV2(**nc.model_dump()) for nc in contract.net_classes],
        notes=list(contract.notes),
    )
    resolved, _ = resolve_contract_v2(board_v2, raw)
    return resolved


def contract_v2_to_v1(contract: Contractv2) -> ConstraintContract:
    """Lossy compatibility view for V1 reports. Never use it to reconstruct V2."""
    shared = set(ConstraintContract.model_fields) - {"schema_version"}
    return ConstraintContract.model_validate(contract.model_dump(include=shared))


def plan_v2_to_v1(plan: PlacementPlanV2, *, engine_name: str | None = None,
                  iteration: int | None = None) -> PlacementPlan:
    return PlacementPlan(
        engine_name=engine_name or plan.engine_name,
        iteration=plan.iteration if iteration is None else iteration,
        poses=[
            ComponentPose(
                comp_id=p.comp_id, designator=p.designator,
                x_mm=p.x_mm, y_mm=p.y_mm, angle_deg=p.angle_deg, layer=p.layer,
            )
            for p in plan.poses
        ],
        score=plan.score,
        score_breakdown=dict(plan.score_breakdown),
        warnings=list(plan.warnings),
    )


def routing_v2_to_v1(result: RoutingResultV2, *, engine_name: str | None = None) -> RoutingResult:
    return RoutingResult(
        engine_name=engine_name or result.engine_name,
        tracks=[
            TrackSegment(
                id=t.id, net=t.net, layer_id=t.layer_id,
                start_x_mm=t.start_x_mm, start_y_mm=t.start_y_mm,
                end_x_mm=t.end_x_mm, end_y_mm=t.end_y_mm,
                width_mm=t.width_mm, locked=t.locked, arc_angle_deg=t.arc_angle_deg,
            )
            for t in result.tracks
        ],
        vias=[
            ViaInstance(
                id=v.id, net=v.net, x_mm=v.x_mm, y_mm=v.y_mm,
                drill_mm=v.drill_mm, diameter_mm=v.diameter_mm,
                via_type=v.via_type, locked=v.locked,
            )
            for v in result.vias
        ],
        metrics=dict(result.metrics),
    )


def build_v1_feedback(
    board: BoardIR,
    placement: PlacementPlan,
    contract: ConstraintContract,
    audit: AuditReportV2,
    routing_out: RoutingOutputV2 | None = None,
    *,
    iteration: int = 0,
) -> RoutingFeedback:
    """Project CoOpt-v2 audit + witnesses into v1 RoutingFeedback with concrete push vectors."""
    poses = {pose.comp_id: pose for pose in placement.poses}
    for comp in board.components:
        poses.setdefault(comp.id, ComponentPose(
            comp_id=comp.id, designator=comp.designator, x_mm=comp.x_mm, y_mm=comp.y_mm,
            angle_deg=comp.angle_deg, layer=comp.layer,
        ))
    by_id = {c.id: c for c in board.components}
    hotspots: list[CongestionHotspot] = []

    # 1. Exact escape push vectors for any component currently inside a forbidden keepout.
    for comp in board.components:
        pose = poses[comp.id]
        box = component_world_bbox(comp, pose)
        for zone in component_forbidden_bboxes(board, contract, comp, pose):
            if bbox_intersects(box, zone):
                vectors = bbox_escape_vectors(box, zone, margin_mm=0.4)
                dx, dy = min(vectors, key=lambda v: hypot(v[0], v[1]))
                hotspots.append(CongestionHotspot(
                    bbox=zone, layer=pose.layer, overflow=1,
                    blocking_components=[comp.designator],
                    push_vectors_mm={comp.designator: (round(dx, 3), round(dy, 3))},
                ))

    # 2. Router conflict witnesses (unconnected, channel overflow, escape blocked).
    if routing_out is not None:
        for w in routing_out.feedback.witnesses:
            if w.kind in {"unconnected_endpoint", "pad_escape_blocked", "channel_overflow", "keepout_clearance"}:
                blockers = [by_id[b].designator if b in by_id else b for b in w.blocking_comp_ids]
                hotspots.append(CongestionHotspot(
                    bbox=_v1_box(w.region_bbox),
                    layer="BOTTOM" if w.layer_ids == [2] else "TOP",
                    overflow=max(1, int(round(w.overflow_mm or 1))),
                    blocking_components=blockers,
                ))

    diff_violations: list[DiffPairViolation] = []
    for item in audit.diff_pair_reports:
        issues = []
        if not item.flow_chain_pass:
            issues.append("flow_chain_order")
        if item.polarity_crossings:
            issues.append("polarity_crossed")
        if not item.via_pass:
            issues.append(f"via_limit({item.via_count}>{item.max_vias})")
        if item.unconnected_endpoints:
            issues.append(f"unconnected({len(item.unconnected_endpoints)})")
        if issues:
            diff_violations.append(DiffPairViolation(
                pair_name=item.pair_name, issue=", ".join(issues),
                components=list(item.unconnected_endpoints[:4]),
            ))

    decoupling_detours: list[DecouplingDetour] = []
    for item in audit.decoupling_reports:
        if not (item.geom_pass and item.routed_pass):
            measured = item.routed_path_len_mm if item.routed_path_len_mm is not None else (
                item.pad_geom_dist_mm if item.pad_geom_dist_mm is not None else item.max_dist_mm + 1.0
            )
            decoupling_detours.append(DecouplingDetour(
                cap_ref=item.cap_ref, target=item.target_ic,
                routed_len_mm=round(measured, 3), limit_mm=item.max_routed_len_mm,
            ))

    routed_ratio = audit.net_routed_ratio if audit.total_endpoints > 0 else 1.0
    converged = (
        audit.lexicographic_key()[:2] == (0, 0)
        and not audit.unrouted_nets and audit.connected_endpoints == audit.total_endpoints
        and not hotspots and not diff_violations and not decoupling_detours
    )
    notes = [
        f"CoOpt-v2 audit: tier0={audit.lexicographic_key()[0]}, "
        f"endpoints={audit.connected_endpoints}/{audit.total_endpoints} "
        f"({audit.endpoint_connectivity_ratio:.1%})"
    ]
    return RoutingFeedback(
        iteration=iteration, converged=converged, routed_ratio=routed_ratio,
        unrouted_nets=list(audit.unrouted_nets), congestion_hotspots=hotspots,
        diff_pair_violations=diff_violations, decoupling_detours=decoupling_detours,
        notes=notes,
    )


def apply_feedback_push_seed(
    board_v2: BoardIRv2,
    contract_v2: Contractv2,
    seed: PlacementPlanV2,
    feedback: RoutingFeedback | None,
) -> PlacementPlanV2:
    """Nudge movable components along verified routing-feedback push vectors before legalization."""
    if feedback is None:
        return seed
    pushes: dict[str, list[tuple[float, float]]] = {}
    for hotspot in feedback.congestion_hotspots:
        for ref, vec in hotspot.push_vectors_mm.items():
            pushes.setdefault(ref, []).append(vec)
    if not pushes:
        return seed
    fixed = {c.id for c in board_v2.components if c.locked}
    by_ref = {ref: c.id for c in board_v2.components for ref in (c.designator, c.id)}
    for lock in contract_v2.spatial_locks:
        if lock.lock_type == "fixed" and lock.comp_ref in by_ref:
            fixed.add(by_ref[lock.comp_ref])
    outline = board_v2.board_outline_bbox
    plan = seed
    for ref, vecs in pushes.items():
        cid = by_ref.get(ref)
        if cid is None or cid in fixed:
            continue
        dx = sum(v[0] for v in vecs) / len(vecs)
        dy = sum(v[1] for v in vecs) / len(vecs)
        mag = hypot(dx, dy)
        if mag < 1e-6:
            continue
        # Step generously along the feedback escape vector so CP-SAT prefers the feedback-steered side.
        scale = min(4.0, max(1.5, mag * 1.4)) / mag
        nx, ny = dx * scale, dy * scale
        pose = next(p for p in plan.poses if p.comp_id == cid)
        if outline is not None:
            tx = min(max(pose.x_mm + nx, outline.min_x_mm + 0.5), outline.max_x_mm - 0.5)
            ty = min(max(pose.y_mm + ny, outline.min_y_mm + 0.5), outline.max_y_mm - 0.5)
            nx, ny = tx - pose.x_mm, ty - pose.y_mm
        plan = translate(plan, {cid}, nx, ny)
    return plan


class CoOptV2PlacementEngine(PlacementEngine):
    """Full-power CoOpt-v2 CP-SAT + TeX-alignment placement engine exposed via trunk SPI."""

    name = "coopt-v2-cpsat"

    def __init__(self, *, time_budget_s: float = 15.0):
        self.time_budget_s = time_budget_s

    def place(self, request: PlacementRequest) -> PlacementPlan:
        if not request.board.components:
            return IdentityPlacementEngine().place(request).model_copy(update={"engine_name": self.name})
        board_v2 = board_v1_to_v2(request.board)
        contract_v2 = contract_v1_to_v2(board_v2, request.contract)
        seed = PlacementPlanV2.from_board(board_v2)
        steered = apply_feedback_push_seed(board_v2, contract_v2, seed, request.feedback)
        req_v2 = PlacementRequestV2(
            board=board_v2, contract=contract_v2, previous_placement=steered,
            iteration=request.iteration, mode="optimize", time_budget_s=self.time_budget_s,
        )
        scorer = PlacementScorer(req_v2)
        try:
            solved = CPSATPlacementEngineV2().place(req_v2)
        except (NoLegalPlacement, ValueError):
            solved = PortChannelPlacerV2().place(req_v2)
        aligned = apply_tex_box_glue_alignment(board_v2, solved, contract_v2, scorer=scorer)
        return plan_v2_to_v1(aligned, engine_name=self.name, iteration=request.iteration)


class CoOptV2RoutingEngine(RoutingEngine):
    """Full-power CoOpt-v2 Rust 45-deg / 6D-DP / M6-escape router exposed via trunk SPI."""

    name = "coopt-v2-rust"

    def __init__(self, *, time_budget_s: float = 20.0):
        self.time_budget_s = time_budget_s

    def route(self, request: RoutingRequest) -> RoutingOutput:
        if not request.board.components:
            return RoutingOutput(
                result=RoutingResult(engine_name=self.name),
                feedback=RoutingFeedback(iteration=request.iteration, converged=True, routed_ratio=1.0),
            )
        board_v2 = board_v1_to_v2(request.board, request.placement)
        contract_v2 = contract_v1_to_v2(board_v2, request.contract)
        plan_v2 = PlacementPlanV2.from_board(board_v2)
        router = resolve_routing_engine("auto")
        req_v2 = RoutingRequestV2(
            board=board_v2, placement=plan_v2, contract=contract_v2,
            iteration=request.iteration, time_budget_s=self.time_budget_s,
        )
        out_v2 = router.route(req_v2)
        audit = audit_board_v2(board_v2, plan_v2, out_v2.result, contract_v2)
        res_v1 = routing_v2_to_v1(out_v2.result, engine_name=self.name)
        fb_v1 = build_v1_feedback(
            request.board, request.placement, request.contract, audit, out_v2,
            iteration=request.iteration,
        )
        return RoutingOutput(result=res_v1, feedback=fb_v1)
