from cpco.engines.router import MinimalRoutingEngine
from cpco.ir import (
    BBox2D, BoardIR, ComponentInstance, ConstraintContract, DecouplingConstraint,
    DiffPairConstraint, KeepoutZone, LayerDef, PadInstance,
)
from cpco.spi import IdentityPlacementEngine, PlacementRequest, RoutingRequest


def box(x1, y1, x2, y2):
    return BBox2D(min_x_mm=x1, min_y_mm=y1, max_x_mm=x2, max_y_mm=y2)


def part(ref, x, y, *pads):
    return ComponentInstance(
        id=ref, designator=ref, x_mm=x, y_mm=y,
        pads=[PadInstance(pad_number=str(i), net=net, rel_y_mm=dy)
              for i, (net, dy) in enumerate(pads, 1)],
    )


def route(components, *, keepout=None, contract=None, layers=2):
    layer_ids = {1: [1], 2: [1, 2], 4: [1, 2, 15, 16]}[layers]
    board = BoardIR(
        project_name="router", board_outline_bbox=box(0, 0, 12, 10),
        components=components, copper_layer_count=layers,
        keepouts=[keepout] if keepout else [],
        layers=[LayerDef(layer_id=i, name=str(i)) for i in layer_ids],
    )
    contract = contract or ConstraintContract()
    placement = IdentityPlacementEngine().place(PlacementRequest(board=board, contract=contract))
    return MinimalRoutingEngine().route(
        RoutingRequest(board=board, placement=placement, contract=contract),
    )


def test_top_keepout_routes_on_bottom_with_vias():
    keepout = KeepoutZone(id="wall", layer_id=1, bbox=box(4, 0, 6, 10), prohibit_types=["TRACK"])
    output = route([part("U1", 2, 4, ("SIG", 0)), part("U2", 8, 5, ("SIG", 0))], keepout=keepout)

    assert output.feedback.routed_ratio == 1
    assert {segment.layer_id for segment in output.result.tracks} == {2}
    assert len(output.result.vias) == 2


def test_grid_blockage_reports_hotspot_and_component_push():
    keepout = KeepoutZone(id="wall", bbox=box(4, 0, 6, 10), prohibit_types=["TRACK"])
    output = route([part("U1", 3, 4, ("SIG", 0)), part("U2", 8, 5, ("SIG", 0))], keepout=keepout)

    assert output.feedback.unrouted_nets == ["SIG"]
    assert output.feedback.routed_ratio == 0
    assert not output.result.tracks
    assert any(hotspot.push_vectors_mm["U1"][0] < 0
               for hotspot in output.feedback.congestion_hotspots
               if "U1" in hotspot.push_vectors_mm)


def test_four_layer_power_has_fanout_vias_and_inner_tracks():
    output = route([part("U1", 2, 4, ("GND", 0)), part("U2", 8, 5, ("GND", 0))], layers=4)

    assert output.feedback.routed_ratio == 1
    assert len(output.result.vias) == 2
    assert {segment.layer_id for segment in output.result.tracks} == {1, 15}
    assert all(segment.width_mm == 0.4 for segment in output.result.tracks)


def test_four_layer_decoupling_prefers_direct_power_link():
    output = route(
        [part("C1", 2, 5, ("VCC", 0)), part("U1", 4, 5, ("VCC", 0))],
        layers=4, contract=ConstraintContract(decoupling=[
            DecouplingConstraint(cap_ref="C1", target_ic="U1", power_net="VCC", max_dist_mm=3),
        ]),
    )

    assert output.feedback.routed_ratio == 1
    assert {segment.layer_id for segment in output.result.tracks} == {1}
    assert not output.result.vias


def test_feedback_detects_decoupling_distance_and_reversed_pair():
    contract = ConstraintContract(
        decoupling=[DecouplingConstraint(cap_ref="C1", target_ic="U1", power_net="VCC", max_dist_mm=2)],
        diff_pairs=[DiffPairConstraint(name="USB", positive_net="D+", negative_net="D-", flow_chain=["U1", "U2"])],
    )
    output = route([
        part("C1", 8, 8, ("VCC", 0)), part("U1", 2, 4, ("D+", 1), ("D-", -1), ("VCC", 0)),
        part("U2", 8, 4, ("D+", -1), ("D-", 1)),
    ], contract=contract)

    assert output.feedback.decoupling_detours[0].routed_len_mm == 10
    violation = output.feedback.diff_pair_violations[0]
    assert violation.issue == "polarity_crossed_near_pads"
    assert violation.suggested_action == "rotate_180"
    assert not output.feedback.converged


def test_shared_cells_over_capacity_leave_net_unrouted():
    output = route([
        part("U1", 2, 4, *(("SIGNAL" + str(i), i / 10) for i in range(4))),
        part("U2", 8, 4, *(("SIGNAL" + str(i), i / 10) for i in range(4))),
    ], layers=1)

    assert output.feedback.unrouted_nets == ["SIGNAL3"]
    assert output.feedback.routed_ratio == 0.75
    assert output.feedback.congestion_hotspots
    assert not any(track.net == "SIGNAL3" for track in output.result.tracks)


def test_pair_via_budget_detects_layer_transitions():
    keepout = KeepoutZone(id="wall", layer_id=1, bbox=box(4, 0, 6, 10), prohibit_types=["TRACK"])
    output = route(
        [part("U1", 2, 3, ("D+", 0), ("D-", 3)), part("U2", 8, 3, ("D+", 0), ("D-", 3))],
        keepout=keepout, contract=ConstraintContract(diff_pairs=[
            DiffPairConstraint(name="USB", positive_net="D+", negative_net="D-", max_vias=1),
        ]),
    )

    assert output.feedback.routed_ratio == 1
    assert output.feedback.diff_pair_violations[0].issue == "via_limit_exceeded"
