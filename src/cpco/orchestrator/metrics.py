"""Engine-independent scoring of each placement and routing iteration."""

from itertools import combinations, pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from coopt_v2.eval.auditor import AuditReportV2

from pydantic import BaseModel

from cpco.engines.geometry import (
    bbox_contains,
    bbox_intersects,
    component_forbidden_bboxes,
    component_world_bbox,
    decoupling_distance_mm,
    segment_intersects_bbox,
    track_keepouts,
)
from cpco.ir import BoardIR, ConstraintContract
from cpco.spi import ComponentPose, PlacementPlan, RoutingOutput


class IterationMetrics(BaseModel):
    iteration: int
    placement_engine: str
    routing_engine: str
    elapsed_ms: float
    routed_ratio: float
    unrouted_net_count: int
    total_track_length_mm: float
    via_count: int
    overlap_count: int
    keepout_violation_count: int
    out_of_board_count: int
    bottom_component_count: int
    layer_policy_violation_count: int
    decoupling_pass_count: int
    decoupling_total_count: int
    decoupling_pass_ratio: float
    diff_pair_violation_count: int
    congestion_hotspot_count: int
    composite_score: float

    @property
    def hard_violation_count(self) -> int:
        return (self.overlap_count + self.keepout_violation_count + self.out_of_board_count
                + self.layer_policy_violation_count)


def evaluate_iteration(
    board: BoardIR,
    placement: PlacementPlan,
    routing: RoutingOutput,
    contract: ConstraintContract,
    *,
    elapsed_ms: float = 0.0,
    audit: "AuditReportV2 | None" = None,
) -> IterationMetrics:
    """Measure geometry from the result and connectivity status from routing feedback."""
    from coopt_v2.eval.copper import _track_points, track_length_mm

    poses = {pose.comp_id: pose for pose in placement.poses}
    for comp in board.components:
        if comp.id not in poses:
            poses[comp.id] = ComponentPose(
                comp_id=comp.id, designator=comp.designator, x_mm=comp.x_mm, y_mm=comp.y_mm,
                angle_deg=comp.angle_deg, layer=comp.layer,
            )
    geometry = [(comp, poses[comp.id], component_world_bbox(comp, poses[comp.id]))
                for comp in board.components]
    overlaps = sum(
        left.layer == right.layer and bbox_intersects(left_box, right_box)
        for (_, left, left_box), (_, right, right_box) in combinations(geometry, 2)
    )
    keepouts = sum(
        any(bbox_intersects(box, zone) for zone in component_forbidden_bboxes(board, contract, comp, pose))
        for comp, pose, box in geometry
    )
    outline = board.board_outline_bbox
    outside = sum(not bbox_contains(outline, box) for _, _, box in geometry) if outline else 0
    bottom = sum(pose.layer == "BOTTOM" for _, pose, _ in geometry)
    policy = contract.layer_policy
    default_layer = "TOP" if policy.policy == "top_only" else None
    layer_violations = 0
    for comp, pose, _ in geometry:
        required = policy.locked_layers.get(comp.designator, policy.locked_layers.get(comp.id, default_layer))
        layer_violations += required is not None and pose.layer != required

    result, feedback = routing.result, routing.feedback
    track_length = 0.0
    track_zones = {layer: track_keepouts(board.keepouts, layer) for layer in {t.layer_id for t in result.tracks}}
    for track in result.tracks:
        track_length += track_length_mm(track)
        keepouts += any(segment_intersects_bbox(start, end, zone, track.width_mm / 2)
                        for start, end in pairwise(_track_points(track))
                        for zone in track_zones[track.layer_id])

    detours = {(detour.cap_ref, detour.target) for detour in feedback.decoupling_detours
               if detour.routed_len_mm > detour.limit_mm}
    decoupling_passes = 0
    for constraint in contract.decoupling:
        distance = decoupling_distance_mm(constraint, board.components, poses)
        decoupling_passes += (distance is not None and distance <= constraint.max_dist_mm
                              and (constraint.cap_ref, constraint.target_ic) not in detours)
    decoupling_total = len(contract.decoupling)
    decoupling_ratio = decoupling_passes / decoupling_total if decoupling_total else 1.0

    routed_ratio = max(0.0, min(feedback.routed_ratio, 1.0))
    vias = len(result.vias)
    diff_pairs = len(feedback.diff_pair_violations)
    hotspots = len(feedback.congestion_hotspots)
    congestion_penalty = hotspots
    if audit is not None:
        # Exact polygons and permitted overhangs supersede the SPI bounding-box estimates.
        vias = audit.via_count
        overlaps = len(audit.overlap_pairs)
        outside = len(audit.out_of_board_comps)
        keepouts = len(audit.component_keepout_violations) + len(audit.copper_keepout_violations)
        layer_violations = len(audit.layer_policy_violations)
        decoupling_total = len(audit.decoupling_reports)
        decoupling_passes = sum(d.geom_pass and d.routed_pass for d in audit.decoupling_reports)
        decoupling_ratio = decoupling_passes / decoupling_total if decoupling_total else 1.0
        # The search enriches the winner's witness list. Penalize each unresolved
        # net once so identical copper scores equally before and after enrichment.
        congestion_penalty = len(set(audit.unrouted_nets))
    board_span = (outline.max_x_mm - outline.min_x_mm + outline.max_y_mm - outline.min_y_mm
                  if outline else 1.0)
    score = (routed_ratio * 50 + decoupling_ratio * 20 + 30
             - 4 * overlaps - 6 * keepouts - 8 * outside - 5 * layer_violations
             - 4 * diff_pairs - 2 * congestion_penalty
             - min(2.0, vias * 0.02) - min(3.0, track_length / max(1.0, board_span) * 0.1))
    return IterationMetrics(
        iteration=placement.iteration, placement_engine=placement.engine_name, routing_engine=result.engine_name,
        elapsed_ms=elapsed_ms, routed_ratio=routed_ratio, unrouted_net_count=len(set(feedback.unrouted_nets)),
        total_track_length_mm=track_length, via_count=vias, overlap_count=overlaps, keepout_violation_count=keepouts,
        out_of_board_count=outside, bottom_component_count=bottom, layer_policy_violation_count=layer_violations,
        decoupling_pass_count=decoupling_passes, decoupling_total_count=decoupling_total,
        decoupling_pass_ratio=decoupling_ratio, diff_pair_violation_count=diff_pairs, congestion_hotspot_count=hotspots,
        composite_score=round(max(0.0, min(100.0, score)), 2),
    )
