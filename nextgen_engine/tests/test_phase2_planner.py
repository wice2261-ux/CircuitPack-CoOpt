from math import dist

import pytest

from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, DiffPairStageRef, DiffPairV2Constraint, GeometryRegion,
    ModuleGroupV2, PadV2, PlacementPlanV2, TypedEndpointRef,
)


def region(ref, kind, x0, y0, x1, y1, **kwargs):
    return GeometryRegion(region_id=ref, kind=kind,
                          outer_ring_mm=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)], **kwargs)


def component(ref, x, y, nets, *, fixed=False):
    return ComponentV2(id=ref, designator=ref, x_mm=x, y_mm=y, locked=fixed, pads=[
        PadV2(pad_number=str(i), pad_id=f"p{i}", net=net, rel_y_mm=offset, width_mm=.20, height_mm=.20)
        for i, (net, offset) in enumerate(nets, 1)
    ])


def pair(a, b):
    stages = [DiffPairStageRef(comp_id=c.id, designator=c.designator, endpoint_refs=[
        TypedEndpointRef(comp_id=c.id, designator=c.designator, pad_id=p.pad_id, pad_number=p.pad_number,
                         net=p.net, role=f"diff_{'pos' if p.net == 'P' else 'neg'}_{direction}")
        for p in c.pads if p.net in {"P", "N"}
    ]) for c, direction in ((a, "out"), (b, "in"))]
    return DiffPairV2Constraint(name="DP1", positive_net="P", negative_net="N", stages=stages,
                                width_mm=.2, gap_mm=.15, max_vias=0)


def test_projection_counts_crossings_and_ignores_ties():
    from coopt_v2.planner.topology import count_inversions, evaluate_port_inversions

    assert count_inversions([(0, 3), (0, 2), (1, 1), (2, 0), (2, 2)]) == 6
    left = component("left", 2, 3, [("P", -.35), ("N", .35), ("SPI", 1)])
    right = component("right", 8, 3, [("P", .35), ("N", -.35), ("SPI", -1)])
    board = BoardIRv2(components=[left, right])
    result = evaluate_port_inversions(board, PlacementPlanV2.from_board(board), Contractv2(diff_pairs=[pair(left, right)]))
    assert (result.inversions, result.polarity_crossings) == (3, 1)


@pytest.mark.parametrize("angle,expected", [(90, (-2, 1)), (180, (-1, -2)), (270, (2, -1))])
def test_rotation_preserves_rigid_pose_and_relative_angle(angle, expected):
    from coopt_v2.planner.topology import rotate_rigid_group

    anchor = component("U1", 5, 5, [])
    passive = component("C1", 6, 7, []).model_copy(update={"angle_deg": 30})
    board = BoardIRv2(components=[anchor, passive])
    group = ModuleGroupV2(pack_id="imu", anchor_ref="U1", members=["U1", "C1"],
                          template_offsets_mm={"U1": (0, 0, 0), "C1": (1, 2, 30)})
    placement = PlacementPlanV2.from_board(board)
    result = rotate_rigid_group(board, placement, group, angle)
    a, c = result.poses
    assert (c.x_mm - a.x_mm, c.y_mm - a.y_mm) == pytest.approx(expected)
    assert dist((a.x_mm, a.y_mm), (c.x_mm, c.y_mm)) == pytest.approx(5 ** .5)
    assert (c.angle_deg - a.angle_deg) % 360 == 30
    assert placement.poses[1].x_mm == 6


def test_crossing_layer_hints_keep_diff_pair_together_and_reserve_planes():
    from coopt_v2.planner.topology import assign_layer_hints

    left = component("left", 2, 3, [("P", -.35), ("N", .35), ("SPI", 1)])
    right = component("right", 8, 3, [("P", -.35), ("N", .35), ("SPI", -1)])
    board = BoardIRv2(active_copper_layers=[1, 15, 16, 2], plane_layer_nets={15: "GND", 16: "3V3"},
                      components=[left, right])
    hints = assign_layer_hints(board, PlacementPlanV2.from_board(board), Contractv2(diff_pairs=[pair(left, right)]))
    assert hints["P"] == hints["N"]
    assert {hints["P"], hints["SPI"]} == {1, 2}


def test_pair_width_and_bus_trunk_accounting():
    from coopt_v2.planner.channel_graph import build_channel_graph, price_channel_congestion

    left = component("left", 1, 4, [("P", -.35), ("N", .35), ("SPI", 1.4)])
    right = component("right", 11, 4, [("P", -.35), ("N", .35), ("SPI", .9)])
    branch = component("branch", 11, 7, [("SPI", 0)])
    board = BoardIRv2(active_copper_layers=[1], components=[left, right, branch],
                      geometry_regions=[region("board", "board_outline", 0, 0, 12, 8)])
    graph = build_channel_graph(board, PlacementPlanV2.from_board(board), Contractv2(diff_pairs=[pair(left, right)]))
    result = price_channel_congestion(graph)
    assert any(load.net_refs == ["N", "P"] and load.demand_mm == pytest.approx(.85) for load in result.loads)
    assert any(load.net_refs == ["SPI"] and load.demand_mm == pytest.approx(.35) for load in result.loads)
    for load in result.loads:
        if "SPI" in load.net_refs and {"P", "N"}.intersection(load.net_refs):
            assert load.demand_mm <= 1.20 + 1e-9
        elif load.net_refs == ["SPI"]:
            assert load.demand_mm <= .35 + 1e-9


@pytest.mark.parametrize("fixed,expected", [(False, "HEURISTIC_CONGESTION"), (True, "CAPACITY_CUT_PROOF")])
def test_only_fixed_endpoints_can_prove_a_physical_separator(fixed, expected):
    from coopt_v2.planner.channel_graph import build_channel_graph, price_channel_congestion

    board = BoardIRv2(active_copper_layers=[1, 2],
                      components=[component("left", 2, 3, [("SPI", 0)], fixed=fixed),
                                  component("right", 8, 3, [("SPI", 0)], fixed=fixed)],
                      geometry_regions=[region("board", "board_outline", 0, 0, 10, 6),
                                        region("blocked", "keepout", 4, -1, 6, 7,
                                               prohibit_types=["TRACK", "VIA"])])
    report = price_channel_congestion(build_channel_graph(board, PlacementPlanV2.from_board(board), Contractv2()))
    assert expected in {w.evidence_level for w in report.witnesses}
    if not fixed:
        assert all(w.evidence_level != "CAPACITY_CUT_PROOF" for w in report.witnesses)
    else:
        proof = next(w for w in report.witnesses if w.evidence_level == expected)
        assert proof.capacity_mm == 0 and proof.demand_mm > 0 and proof.assumptions


def test_dual_price_reroutes_to_available_corridor():
    from coopt_v2.planner.channel_graph import ChannelDemand, ChannelEdge, ChannelGraph, price_channel_congestion

    a, b = (0., 1., 1), (3., 1., 1)
    short, detour = (1.5, 1., 1), (1.5, 2., 1)
    edges = {name: ChannelEdge(name, x, y, cap) for name, x, y, cap in (
        ("short-a", a, short, .15), ("short-b", short, b, .15),
        ("long-a", a, detour, .4), ("long-b", detour, b, .4),
    )}
    demand = ChannelDemand(nets=("SPI",), width_mm=.2, clearance_mm=.15, demand_mm=.35,
                           terminals=(a, b), allowed_layers=(1,))
    result = price_channel_congestion(ChannelGraph(edges=edges, demands=[demand]), eta=3, iterations=12)
    assert result.prices["short-a"] > 0
    assert {load.edge_id for load in result.loads if load.demand_mm} == {"long-a", "long-b"}
    assert not any(load.overflow_mm for load in result.loads)


def test_narrow_cut_sums_width_from_each_layer_and_checks_via_exits():
    from coopt_v2.planner.channel_graph import build_channel_graph, price_channel_congestion

    outline = region("board", "board_outline", 0, 0, 10, 6)
    throat = [region("below", "keepout", 4, -1, 6, 2.96, prohibit_types=["TRACK"]),
              region("above", "keepout", 4, 3.04, 6, 7, prohibit_types=["TRACK"])]
    board = BoardIRv2(active_copper_layers=[1, 2],
                      components=[component("left", 2, 3, [("SPI", 0)], fixed=True),
                                  component("right", 8, 3, [("SPI", 0)], fixed=True)],
                      geometry_regions=[outline, *throat])
    placement = PlacementPlanV2.from_board(board)
    first = price_channel_congestion(build_channel_graph(board, placement, Contractv2()))
    assert not any(w.evidence_level == "CAPACITY_CUT_PROOF" for w in first.witnesses)

    via_block = region("via-exit", "keepout", 4, -1, 6, 7, prohibit_types=["VIA"])
    board = board.model_copy(update={"geometry_regions": [outline, *throat, via_block]})
    second = price_channel_congestion(build_channel_graph(board, placement, Contractv2()))
    proof = next(w for w in second.witnesses if w.evidence_level == "CAPACITY_CUT_PROOF")
    assert proof.capacity_mm == pytest.approx(.16)
    assert (proof.demand_mm, proof.overflow_mm) == pytest.approx((.2, .04))


def test_channel_diagnostics_separate_rotation_from_translation():
    from coopt_v2.planner.channel_graph import ChannelEdge, ChannelDemand, ChannelGraph, price_channel_congestion

    a, b = (0., 1., 1), (3., 1., 1)
    demand = ChannelDemand(nets=("SPI",), width_mm=.2, clearance_mm=.15, demand_mm=.35,
                           terminals=(a, b), allowed_layers=(1,))
    free = price_channel_congestion(ChannelGraph(edges={"edge": ChannelEdge("edge", a, b, .5)},
                                                  demands=[demand], inversions=2))
    narrow = price_channel_congestion(ChannelGraph(edges={"edge": ChannelEdge("edge", a, b, .1)},
                                                    demands=[demand]))
    assert free.diagnostic == "channel_ok_high_inversions"
    assert free.recommended_actions == ("rotate_rigid_group",)
    assert narrow.diagnostic == "channel_overflow"
    assert "translate_rigid_group" in narrow.recommended_actions
