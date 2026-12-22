"""P1-A release-router regressions with independent geometry and length checks."""
import pytest

from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, Contractv2, GeometryRegion, PadV2,
    PlacementPlanV2, RoutingRequestV2, RoutingResultV2, TrackV2, TypedEndpointRef,
)
from coopt_v2.router.rust_router import RustRoutingEngineV2, find_rust_router

pytestmark = pytest.mark.skipif(find_rust_router() is None, reason="Rust router not built")
TOP, BOTTOM = BoardIRv2().active_copper_layers


def _land(name, net, x, y):
    return ComponentV2(id=name, designator=name, locked=True, x_mm=x, y_mm=y, pads=[
        PadV2(pad_number=name, pad_id=name, net=net, width_mm=.4, height_mm=.4),
    ])


def _region(key, x, y, u, v, layer=TOP):
    return GeometryRegion(
        region_id=key, kind="board_outline" if layer is None else "keepout",
        layer_ids=[] if layer is None else [layer],
        prohibit_types=[] if layer is None else ["TRACK", "VIA"],
        outer_ring_mm=[(x, y), (u, y), (u, v), (x, v)],
    )


def _route(pads, walls, contract=None, **options):
    board = BoardIRv2(components=pads, geometry_regions=[_region("edge", 0, 0, 8, 7, None), *walls])
    placement = PlacementPlanV2.from_board(board)
    contract = contract or Contractv2()
    request = RoutingRequestV2(board=board, placement=placement, contract=contract, **options)
    output = RustRoutingEngineV2().route(request)
    audit = audit_board_v2(board, placement, output.result, contract)
    assert audit.lexicographic_key()[0] == 0, audit
    assert not audit.drill_clearance_violations and not audit.via_in_pad_violations
    assert not audit.preserved_feature_violations
    assert audit.certain_connected_endpoints == audit.total_endpoints == len(pads)
    assert output.feedback.converged
    metrics = output.feedback.search_metrics
    assert metrics["leaf_ripup_attempts"] == metrics["leaf_ripup_commits"] + metrics["leaf_ripup_rollbacks"]
    return output.result, audit, metrics


def _prior(y):
    return RoutingResultV2(tracks=[TrackV2(
        id="original", net="branch", layer_id=TOP, width_mm=.2,
        start_x_mm=2, end_x_mm=6, start_y_mm=y, end_y_mm=y,
    )])


def test_both_ends_outside_repair_around_new_keepout():
    result, _, stats = _route(
        [_land("left", "branch", 2, 3), _land("right", "branch", 6, 3)],
        [_region("obstacle", 3.7, 2.7, 4.3, 3.3)],
        local_window=BBox2D.from_bounds((3, 1, 5, 6)), target_nets=["branch"],
        previous_routing=_prior(3),
    )
    outside = {(t.start_x_mm, t.start_y_mm, t.end_x_mm, t.end_y_mm, t.width_mm, t.layer_id)
               for t in result.tracks if min(t.start_x_mm, t.end_x_mm) < 3 or max(t.start_x_mm, t.end_x_mm) > 5}
    assert outside == {(2, 3, 3, 3, .2, TOP), (5, 3, 6, 3, .2, TOP)}
    assert stats["leaf_ripup_attempts"] == stats["s2_invocations"] == 0


def test_trapped_pin_and_displaced_leaf_both_reconnect():
    y = 3.55
    result, _, stats = _route(
        [_land("left", "branch", 2, y), _land("right", "branch", 6, y),
         _land("pin", "bus", 4, 3), _land("far", "bus", 4, 5)],
        [_region("west", 3.45, 2.4, 3.6, 3.3), _region("east", 4.4, 2.4, 4.55, 3.3),
         _region("south", 3.6, 2.4, 4.4, 2.55)],
        previous_routing=_prior(y), local_window=BBox2D.from_bounds((1, 1, 7, 6)),
    )
    assert stats["leaf_ripup_commits"] == 1
    assert stats["s2_invocations"] >= 0
    assert {t.net for t in result.tracks} == {"bus", "branch"}


def test_two_via_intermediate_path_meets_measured_length():
    pads = [_land("source", "link", 1, 3), _land("sink", "link", 7, 3)]
    pins = [TypedEndpointRef(comp_id=c.id, designator=c.designator, net="link",
                             pad_id=c.pads[0].pad_id, pad_number=c.pads[0].pad_number) for c in pads]
    contract = Contractv2().with_length_budget(*pins, max_routed_len_mm=6.4, max_dist_mm=10)
    result, audit, stats = _route(
        pads, [_region("west", 2.4, 1.8, 2.8, 4.2), _region("east", 5.2, 1.8, 5.6, 4.2),
               _region("middle", 3.8, 2.8, 4.2, 3.2, BOTTOM)], contract,
    )
    assert stats["s2_invocations"] > 0 and stats["leaf_ripup_attempts"] == 0
    assert len(result.vias) == 2
    item, = audit.decoupling_reports
    assert item.geom_pass and item.routed_pass and item.routed_path_len_mm <= 6.4 + 1e-9
