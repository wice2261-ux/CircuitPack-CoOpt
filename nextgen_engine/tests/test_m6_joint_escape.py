"""M6.2 exit gates checked against the independent copper graph and DRC."""

from collections import Counter

import pytest
from shapely.geometry import box

from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, GeometryRegion, NetClassV2, PadV2,
    PlacementPlanV2, RoutingRequestV2,
)
from coopt_v2.router import RustRoutingEngineV2, rust_router


def dense_row(transform="", *, mixed=False, sealed=False):
    def xy(x, y):
        if transform == "rotate90":
            return 10 - y, x
        if transform == "rotate180":
            return 10 - x, 10 - y
        if transform == "mirror":
            return 10 - x, y
        return x, y

    prefix = "changed" if transform == "designators" else "part"
    nets = [f"renamed{9 - i}" if transform == "nets" else f"n{i}" for i in range(5)]
    regions = [GeometryRegion(region_id="outline", kind="board_outline",
                              outer_ring_mm=list(box(0, 0, 10, 10).exterior.coords))]
    classes = []
    if mixed:
        nets[1] = nets[0]
        # Prevent a direct planar shortcut between the shareable pins.
        regions.append(GeometryRegion(
            region_id="divider", kind="keepout", layer_ids=[1], prohibit_types=["TRACK"],
            outer_ring_mm=list(box(4.24, 3.85, 4.26, 4.15).exterior.coords),
        ))
        classes.append(NetClassV2(name="private", nets=[nets[4]], width_mm=0.08,
                                  clearance_mm=0.15, independent_branches=True))

    pins, peers = [], []

    def pin(name, net, x, y, width=0.2, height=0.2):
        x, y = xy(x, y)
        if transform == "rotate90":
            width, height = height, width
        pins.append(PadV2(pad_number=name, pad_id=name, net=net, layer_id=1,
                          rel_x_mm=x - 5, rel_y_mm=y - 5, width_mm=width, height_mm=height))

    for i, net in enumerate(nets):
        x = 4 + 0.5 * i
        pin(str(i), net, x, 4)
        if mixed and i == 1:
            continue
        px, py = xy(x, 7)
        name = f"{prefix}{i}"
        peers.append(ComponentV2(
            id=name, designator=name, x_mm=px, y_mm=py, layer="BOTTOM", layer_id=2,
            courtyard_polygon_mm=list(box(-0.18, -0.18, 0.18, 0.18).exterior.coords),
            courtyard_source="footprint",
            pads=[PadV2(pad_number="p", pad_id=name, net=net, layer_id=2,
                        width_mm=0.2, height_mm=0.2)],
        ))
    pin("left", "guardL", 3.4, 5.2, height=2.6)
    pin("right", "guardR", 6.6, 5.2, height=2.6)
    pin("back", "guardB", 5, 3.5, width=3.2)
    if sealed:
        pin("seal", "guardC", 5, 4.4)
    row = ComponentV2(id=prefix, designator=prefix, x_mm=5, y_mm=5, pads=pins)
    board = BoardIRv2(
        components=[row, *peers], geometry_regions=regions, active_copper_layers=[1, 2],
        default_track_width_mm=0.08, default_clearance_mm=0.15, default_via_diameter_mm=0.6,
    )
    return RoutingRequestV2(
        board=board, placement=PlacementPlanV2.from_board(board),
        contract=Contractv2(net_classes=classes), target_nets=sorted(set(nets)),
    )


def audited(request, expected_pins, unresolved=()):
    if not rust_router.find_rust_router():
        pytest.skip("Build Rust router first")
    output = RustRoutingEngineV2().route(request)
    metrics = output.feedback.search_metrics
    assert metrics["joint_escape_clusters"] > 0
    assert metrics["joint_escape_commits"] > 0
    assert metrics["joint_escape_pins_escaped"] >= expected_pins
    audit = audit_board_v2(request.board, request.placement, output.result, request.contract,
                           target_nets=request.target_nets)
    assert audit.lexicographic_key()[0] == 0, audit
    assert set(audit.unrouted_nets) == set(unresolved), audit
    if not unresolved:
        assert output.feedback.converged
        assert audit.connected_endpoints == audit.total_endpoints == 5 + len(request.target_nets)
    return output.result.vias


@pytest.mark.parametrize("transform", ["", "rotate90", "rotate180", "mirror", "nets", "designators"])
def test_staggered_dense_escape(transform):
    request = dense_row(transform)
    vias = audited(request, 5)
    assert {v.net for v in vias} == set(request.target_nets)
    depths = [v.x_mm if transform == "rotate90" else v.y_mm for v in vias]
    assert max(depths) - min(depths) >= 0.5


def test_shared_pair_and_private_branch():
    request = dense_row(mixed=True)
    vias = audited(request, 5)
    # Both shared pins reach their opposite-side peer through one physical via.
    assert Counter(v.net for v in vias) == Counter(request.target_nets)


def test_impossible_pin_does_not_block_neighbors():
    vias = audited(dense_row(sealed=True), 4, unresolved=["n2"])
    assert {v.net for v in vias} == {"n0", "n1", "n3", "n4"}
    assert max(v.y_mm for v in vias) - min(v.y_mm for v in vias) >= 0.5
