"""Audit the paired transaction with the independent Python topology graph."""

import pytest

from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, DiffPairStageRef, DiffPairV2Constraint,
    GeometryRegion, NetClassV2, PadV2, PlacementPlanV2, RoutingRequestV2, TypedEndpointRef,
)
from coopt_v2.router.rust_router import RustRoutingEngineV2, find_rust_router


def connector_request(independent=False):
    def component(name, x, pins):
        return ComponentV2(
            id=name, designator=name, x_mm=x, y_mm=4,
            pads=[PadV2(pad_number=pin, pad_id=pin, net=pin[0], rel_x_mm=dx, rel_y_mm=dy,
                        width_mm=0.35, height_mm=0.35) for pin, dx, dy in pins],
        )

    connector = component("J1", 2, [("P1", 0, -1.2), ("N1", 0, -0.4),
                                    ("P2", 0, 0.4), ("N2", 0, 1.2)])
    bridge = component("ESD1", 7, [("Pi", -0.6, -0.4), ("Ni", -0.6, 0.4),
                                   ("Po", 0.6, -0.4), ("No", 0.6, 0.4)])
    sink = component("IC1", 12, [("P", 0, -0.4), ("N", 0, 0.4)])
    board = BoardIRv2(
        components=[connector, bridge, sink],
        geometry_regions=[GeometryRegion(region_id="outline", kind="board_outline",
                                         outer_ring_mm=[(0, 0), (14, 0), (14, 8), (0, 8)])],
    )

    def endpoint(device, pin, role="generic"):
        return TypedEndpointRef(comp_id=device.id, designator=device.designator,
                                pad_id=pin, pad_number=pin, net=pin[0], role=role)

    def stage(device, *ports):
        return DiffPairStageRef(comp_id=device.id, designator=device.designator, endpoint_refs=[
            endpoint(device, polarity + suffix, f"diff_{label}_{direction}")
            for direction, suffix in ports for polarity, label in [("P", "pos"), ("N", "neg")]
        ])

    pair = DiffPairV2Constraint(
        name="link", positive_net="P", negative_net="N", max_vias=2,
        stages=[stage(connector, ("out", "1")), stage(bridge, ("in", "i"), ("out", "o")),
                stage(sink, ("in", ""))],
        endpoint_refs=[endpoint(connector, "P2"), endpoint(connector, "N2")],
    )
    rules = NetClassV2(name="paired", nets=["P", "N"], width_mm=pair.width_mm,
                       clearance_mm=0.15, independent_branches=independent)
    return RoutingRequestV2(board=board, placement=PlacementPlanV2.from_board(board),
                            contract=Contractv2(diff_pairs=[pair], net_classes=[rules]))


@pytest.mark.skipif(find_rust_router() is None, reason="Rust router not built")
@pytest.mark.parametrize("independent", [False, True])
def test_interleaved_stage_transaction(independent):
    request = connector_request(independent)
    result = RustRoutingEngineV2().route(request).result
    if independent:
        assert not result.tracks and not result.vias
        return
    audit = audit_board_v2(request.board, request.placement, result, request.contract)
    assert audit.certain_connected_endpoints == audit.total_endpoints == 10
    assert audit.lexicographic_key()[:2] == (0, 0)
    pair, = audit.diff_pair_reports
    assert pair.flow_chain_pass and not pair.polarity_crossings and not pair.bypass_violations
    assert pair.via_pass and max(pair.vias_per_net.values()) <= pair.max_vias
