from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, Contractv2, DiffPairV2Constraint, GeometryRegion,
    PadV2, PlacementPlanV2, RoutingRequestV2, RoutingResultV2, TrackV2,
)
from coopt_v2.router import ReferenceRoutingEngineV2


def _component(ref, x, y, nets, layer=1):
    return ComponentV2(
        id=ref, designator=ref, x_mm=x, y_mm=y, layer_id=layer,
        layer="TOP" if layer == 1 else "BOTTOM",
        pads=[PadV2(pad_number=str(i + 1), pad_id=str(i + 1), net=net, layer_id=layer,
                    rel_y_mm=(i - (len(nets) - 1) / 2) * 0.7, width_mm=0.3, height_mm=0.3)
              for i, net in enumerate(nets)],
    )


def _region(ref, kind, x0, y0, x1, y1, **kwargs):
    return GeometryRegion(region_id=ref, kind=kind,
                          outer_ring_mm=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)], **kwargs)


def test_coupled_pair_routes_around_track_and_via_keepout_without_vias():
    board = BoardIRv2(components=[_component("J", 1, 3, ["P", "N"]), _component("U", 8, 3, ["P", "N"])],
                      geometry_regions=[_region("edge", "board_outline", 0, 0, 9, 7),
                                        _region("block", "keepout", 3.5, 2, 5.5, 4,
                                                prohibit_types=["TRACK", "VIA"])])
    contract = Contractv2(diff_pairs=[DiffPairV2Constraint(name="d", positive_net="P", negative_net="N",
                                                           flow_chain=["J", "U"], max_vias=0)])
    request = RoutingRequestV2(board=board, placement=PlacementPlanV2.from_board(board), contract=contract)
    output = ReferenceRoutingEngineV2().route(request)
    report = audit_board_v2(board, routing=output.result, contract=contract)
    assert report.lexicographic_key()[:2] == (0, 0)
    assert report.diff_pair_reports[0].flow_chain_pass
    assert output.result.vias == []
    assert output.feedback.connected_endpoints == 4


def test_coupled_layer_change_respects_via_budget_and_uses_paired_vias():
    board = BoardIRv2(components=[_component("J", 1, 3, ["P", "N"]), _component("U", 8, 3, ["N", "P"], 2)],
                      geometry_regions=[_region("edge", "board_outline", 0, 0, 9, 7)])
    pair = DiffPairV2Constraint(name="d", positive_net="P", negative_net="N", flow_chain=["J", "U"], max_vias=0)
    request = RoutingRequestV2(board=board, placement=PlacementPlanV2.from_board(board),
                               contract=Contractv2(diff_pairs=[pair]))
    router = ReferenceRoutingEngineV2()
    no_vias = router.route(request)
    assert not no_vias.result.vias
    assert no_vias.feedback.connected_endpoints < 4
    pair.max_vias = 1
    # Bottom placement mirrors x, so keep the same world y polarity at both ends.
    board.components[1].pads[0].rel_y_mm = 0.35
    board.components[1].pads[1].rel_y_mm = -0.35
    with_vias = router.route(request)
    assert {via.net for via in with_vias.result.vias} == {"P", "N"}
    assert len(with_vias.result.vias) == 2
    report = audit_board_v2(board, routing=with_vias.result, contract=request.contract)
    assert report.lexicographic_key()[:2] == (0, 0)


def test_ground_fanout_uses_real_plane_and_preserves_frozen_copper():
    board = BoardIRv2(
        components=[_component("J", 1, 2, ["GND"]), _component("U", 7, 2, ["GND"])],
        active_copper_layers=[1, 15, 16, 2], plane_layer_nets={15: "GND"},
        geometry_regions=[_region("edge", "board_outline", 0, 0, 9, 7),
                          _region("plane", "copper_zone", 0.5, 0.5, 8.5, 6.5, net="GND", layer_ids=[15])],
        tracks=[TrackV2(id="frozen", net="OTHER", layer_id=1, width_mm=0.2,
                        start_x_mm=2, start_y_mm=4, end_x_mm=5, end_y_mm=4)],
    )
    request = RoutingRequestV2(board=board, placement=PlacementPlanV2.from_board(board),
                               contract=Contractv2(), target_nets=["GND"])
    output = ReferenceRoutingEngineV2().route(request)
    assert board.tracks[0] in output.result.tracks
    assert len(output.result.vias) == 2
    assert all(via.net == "GND" for via in output.result.vias)
    assert audit_board_v2(board, routing=output.result).lexicographic_key()[:2] == (0, 0)


def test_local_window_reuses_existing_route_crossing_window_boundary():
    board = BoardIRv2(
        components=[_component("J", 1, 2, ["SIG"]), _component("U", 7, 2, ["SIG"])],
        geometry_regions=[_region("edge", "board_outline", 0, 0, 9, 7)],
    )
    prior = TrackV2(id="prior", net="SIG", layer_id=1, width_mm=0.2,
                    start_x_mm=1, start_y_mm=2, end_x_mm=4, end_y_mm=2)
    frozen = TrackV2(id="other", net="OTHER", layer_id=1, width_mm=0.2,
                     start_x_mm=4, start_y_mm=3, end_x_mm=6, end_y_mm=3)
    window = BBox2D.from_bounds((3, 1, 8, 4))
    request = RoutingRequestV2(
        board=board, placement=PlacementPlanV2.from_board(board), contract=Contractv2(),
        previous_routing=RoutingResultV2(tracks=[prior, frozen]), local_window=window, target_nets=["SIG"],
    )
    output = ReferenceRoutingEngineV2().route(request)
    assert prior in output.result.tracks
    assert frozen in output.result.tracks
    assert all(min(track.start_x_mm, track.end_x_mm) >= 3
               for track in output.result.tracks if track.id not in {"prior", "other"})
    assert audit_board_v2(board, routing=output.result).lexicographic_key()[:2] == (0, 0)


def test_octilinear_tree_takes_multiple_legs_around_a_keepout():
    board = BoardIRv2(
        components=[_component("J", 1, 3, ["SIG"]), _component("U", 8, 3, ["SIG"]),
                    _component("V", 8, 5, ["SIG"])],
        geometry_regions=[_region("edge", "board_outline", 0, 0, 9, 7),
                          _region("block", "keepout", 3.5, 2, 5.5, 4, prohibit_types=["TRACK", "VIA"])],
    )
    request = RoutingRequestV2(board=board, placement=PlacementPlanV2.from_board(board), contract=Contractv2())
    output = ReferenceRoutingEngineV2().route(request)
    assert len(output.result.tracks) >= 4
    assert output.feedback.connected_endpoints == 3
    assert audit_board_v2(board, routing=output.result).lexicographic_key()[:2] == (0, 0)


def test_local_refinement_connects_open_corridor_between_coarse_grid_lines():
    board = BoardIRv2(
        components=[_component("J", 1, 2, ["SIG"]), _component("U", 8, 2, ["SIG"])],
        active_copper_layers=[1], default_track_width_mm=0.15,
        geometry_regions=[_region("edge", "board_outline", 0, 0, 9, 6),
                          _region("lower", "keepout", 3.5, 0, 5.5, 2.96, prohibit_types=["TRACK", "VIA"]),
                          _region("upper", "keepout", 3.5, 3.16, 5.5, 6, prohibit_types=["TRACK", "VIA"])],
    )
    frozen = TrackV2(id="frozen", net="OTHER", layer_id=1, width_mm=0.15,
                     start_x_mm=1, start_y_mm=5, end_x_mm=2, end_y_mm=5)
    request = RoutingRequestV2(
        board=board, placement=PlacementPlanV2.from_board(board), contract=Contractv2(),
        previous_routing=RoutingResultV2(tracks=[frozen]), target_nets=["SIG"],
        local_window=BBox2D.from_bounds((0, 0, 9, 6)),
    )
    coarse = ReferenceRoutingEngineV2(max_passes=1).route(request)
    refined = ReferenceRoutingEngineV2().route(request)
    assert coarse.feedback.connected_endpoints == 0
    assert refined.feedback.connected_endpoints == 2
    assert frozen in refined.result.tracks
    assert audit_board_v2(board, routing=refined.result).lexicographic_key()[:2] == (0, 0)
