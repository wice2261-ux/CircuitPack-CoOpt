from cpco.ir import (
    BBox2D, BoardIR, ComponentInstance, ConstraintContract, DecouplingConstraint,
    KeepoutZone, LayerPolicyConstraint, PadInstance, SpatialLockConstraint,
    TrackSegment, ViaInstance,
)
from cpco.orchestrator.metrics import evaluate_iteration
from cpco.spi import (
    ComponentPose, CongestionHotspot, DecouplingDetour, DiffPairViolation,
    PlacementPlan, RoutingFeedback, RoutingOutput, RoutingResult,
)


def _box(x1, y1, x2, y2):
    return BBox2D(min_x_mm=x1, min_y_mm=y1, max_x_mm=x2, max_y_mm=y2)


def test_iteration_metrics_measure_placed_geometry_and_reported_routing():
    board = BoardIR(
        project_name="metrics", board_outline_bbox=_box(0, 0, 10, 10),
        components=[
            ComponentInstance(id="u", designator="U1", x_mm=2, y_mm=2),
            ComponentInstance(id="r", designator="R1", x_mm=8, y_mm=8),
            ComponentInstance(id="c", designator="C1", x_mm=0, y_mm=8, layer="BOTTOM"),
        ],
        keepouts=[
            KeepoutZone(id="parts", bbox=_box(1, 1, 3, 3), prohibit_types=["COMPONENT"]),
            KeepoutZone(id="track-top", layer_id=1, bbox=_box(6, 6, 7, 7), prohibit_types=["TRACK"]),
            KeepoutZone(id="track-bottom", layer_id=2, bbox=_box(9, 1, 10, 2), prohibit_types=["TRACK"]),
        ],
    )
    placement = PlacementPlan(engine_name="custom-p", iteration=3, poses=[
        ComponentPose(comp_id="r", x_mm=2, y_mm=3, angle_deg=0),
    ])
    contract = ConstraintContract(
        layer_policy=LayerPolicyConstraint(policy="top_only"),
        spatial_locks=[SpatialLockConstraint(
            comp_ref="C1", lock_type="forbid_zone", zone_bbox=_box(0, 7, 1, 9),
        )],
    )
    routing = RoutingOutput(
        result=RoutingResult(
            engine_name="custom-r", tracks=[
                TrackSegment(id="through-zone", net="P", layer_id=1, start_x_mm=5, start_y_mm=6.5,
                             end_x_mm=8, end_y_mm=6.5, width_mm=0.2),
                TrackSegment(id="other-layer", net="P", layer_id=1, start_x_mm=9, start_y_mm=0,
                             end_x_mm=9, end_y_mm=4, width_mm=0.2),
                TrackSegment(id="diagonal-miss", net="P", layer_id=1, start_x_mm=5, start_y_mm=6.5,
                             end_x_mm=7, end_y_mm=8.5, width_mm=0.2),
            ],
            vias=[ViaInstance(id="a", net="P", x_mm=8, y_mm=6.5, drill_mm=0.3, diameter_mm=0.6)],
        ),
        feedback=RoutingFeedback(
            routed_ratio=0.75, unrouted_nets=["P"],
            congestion_hotspots=[CongestionHotspot(bbox=_box(6, 6, 7, 7))],
            diff_pair_violations=[DiffPairViolation(pair_name="USB", issue="excess_vias")],
        ),
    )

    metrics = evaluate_iteration(board, placement, routing, contract, elapsed_ms=2.5)

    assert (metrics.iteration, metrics.placement_engine, metrics.routing_engine) == (3, "custom-p", "custom-r")
    assert metrics.elapsed_ms == 2.5
    assert (metrics.routed_ratio, metrics.unrouted_net_count) == (0.75, 1)
    assert (metrics.total_track_length_mm, metrics.via_count) == (7 + 8**0.5, 1)
    assert (metrics.overlap_count, metrics.keepout_violation_count, metrics.out_of_board_count) == (1, 4, 1)
    assert (metrics.bottom_component_count, metrics.layer_policy_violation_count) == (1, 1)
    assert metrics.hard_violation_count == 7
    assert (metrics.diff_pair_violation_count, metrics.congestion_hotspot_count) == (1, 1)
    assert 0 < metrics.composite_score < 87.5


def test_decoupling_metrics_use_power_pads_and_reported_detours():
    board = BoardIR(project_name="decoupling", components=[
        ComponentInstance(id="u", designator="U1", x_mm=8, pads=[
            PadInstance(pad_number="1", net="VDD", rel_x_mm=-3),
            PadInstance(pad_number="2", net="VDD", rel_x_mm=3),
        ]),
        ComponentInstance(id="c", designator="C1", x_mm=3, pads=[
            PadInstance(pad_number="1", net="VDD", rel_x_mm=1),
        ]),
    ])
    placement = PlacementPlan(engine_name="identity", poses=[])
    contract = ConstraintContract(decoupling=[
        DecouplingConstraint(cap_ref="C1", target_ic="U1", target_pin="1", power_net="VDD"),
        DecouplingConstraint(cap_ref="C1", target_ic="U1", target_pin="2", power_net="VDD"),
    ])
    routing = RoutingOutput(result=RoutingResult(engine_name="router"), feedback=RoutingFeedback(routed_ratio=1))

    metrics = evaluate_iteration(board, placement, routing, contract)
    assert (metrics.decoupling_pass_count, metrics.decoupling_total_count, metrics.decoupling_pass_ratio) == (1, 2, 0.5)

    contract.decoupling.pop()
    routing.feedback.decoupling_detours.append(DecouplingDetour(
        cap_ref="C1", target="U1", routed_len_mm=4, limit_mm=2.5,
    ))
    detoured = evaluate_iteration(board, placement, routing, contract)
    assert (detoured.decoupling_pass_count, detoured.decoupling_total_count, detoured.decoupling_pass_ratio) == (0, 1, 0)
    assert detoured.composite_score < metrics.composite_score
