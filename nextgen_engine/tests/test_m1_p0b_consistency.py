"""P0-B regression fixtures. Rust inspection never routes or repairs the specimen."""

import json
from pathlib import Path
import subprocess

import pytest
from shapely.geometry import box

from coopt_v2.adapters import load_board_v2, writeback_v2
from coopt_v2.eval import AuditReportV2, audit_board_v2
from coopt_v2.eval.copper import Copper, contact_evidence, copper_primitives, sagitta_mm
from coopt_v2.eval.views import ElectricalConnectivityView, ResourceDependencyView, RoutedLengthView
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, DiffPairStageRef, DiffPairV2Constraint, EngineCapabilities,
    GeometryRegion, PadV2, PlacementPlanV2, RoutingRequestV2, RoutingResultV2, TrackV2,
    TypedEndpointRef, ViaV2, assert_capabilities_compatible,
)
from coopt_v2.router.rust_router import find_rust_router

BOARDS = sorted((Path(__file__).resolve().parents[2] / "benchmarks/boards").glob("*/pcb/*.epcb2"))


def pad(name, x, y, layer=1, **kwargs):
    return ComponentV2(id=name, designator=name, x_mm=x, y_mm=y, pads=[
        PadV2(pad_number="1", net="S", width_mm=.4, height_mm=.4, layer_id=layer, **kwargs)
    ])


def endpoint(name):
    return TypedEndpointRef(comp_id=name, designator=name, pad_number="1", net="S")


def trace(name, a, b, layer=1, net="S", **kwargs):
    return TrackV2(id=name, net=net, layer_id=layer, start_x_mm=a[0], start_y_mm=a[1],
                   end_x_mm=b[0], end_y_mm=b[1], width_mm=.2, **kwargs)


def via(x, y, **kwargs):
    return ViaV2(id="hole", net="S", x_mm=x, y_mm=y, drill_mm=.3, diameter_mm=.6, **kwargs)


def electrical(board):
    poses = {p.comp_id: p for p in PlacementPlanV2.from_board(board).poses}
    items = list(copper_primitives(board, poses, RoutingResultV2.from_board(board)))
    return ElectricalConnectivityView(items, baseline_copper=items)


def inspect(board, routing=None, contract=None):
    binary = find_rust_router()
    if not binary:
        pytest.skip("Build coopt-router-rs with cargo build --release --offline")
    request = RoutingRequestV2(board=board, placement=PlacementPlanV2.from_board(board),
                               previous_routing=routing, contract=contract or Contractv2())
    return json.loads(subprocess.check_output([binary, "--inspect"], input=request.model_dump_json().encode(),
                                               timeout=30))


def test_semantic_negotiation_does_not_require_optimizations():
    engine = EngineCapabilities(engine_name="minimal", engine_version="1", role="routing",
                                semantic_capabilities=["certain_connectivity.v1", "length_metric.trace_2d.v1"])
    assert_capabilities_compatible(engine, BoardIRv2(), Contractv2())
    with pytest.raises(ValueError, match="length_metric.delay_weighted"):
        assert_capabilities_compatible(engine, BoardIRv2(), Contractv2(length_metric="delay_weighted"))
    engine.semantic_capabilities.clear()
    engine.optimization_capabilities.append("delta_transactions.v1")
    with pytest.raises(ValueError, match="certain_connectivity"):
        assert_capabilities_compatible(engine, BoardIRv2(), Contractv2())


def test_f07_spokes_arc_rounded_pad_and_multiple_midspan_zones():
    def zone(name, x):
        return GeometryRegion(region_id=name, net="S", kind="copper_zone", layer_ids=[1],
                              outer_ring_mm=[(x, -.4), (x + .5, -.4), (x + .5, .4), (x, .4)])

    board = BoardIRv2(components=[pad("A", 0, 0, corner_radius_mm=.12), pad("B", 5, 0)],
                      tracks=[trace("spoke", (0, 0), (3, 0)), trace("arc", (3, 0), (5, 0), arc_angle_deg=90)],
                      geometry_regions=[zone("left", .5), zone("right", 1.8), zone("isolated", 7)])
    graph = electrical(board)
    expected = [["A:1:", "B:1:", "arc", "left", "right", "spoke"], ["isolated"]]
    assert graph.islands["S"] == expected
    rust = inspect(board)
    assert rust["islands"]["S"] == expected
    assert rust["partition"]["S"] == [["A:1:", "B:1:"]]
    distance = RoutedLengthView(graph).measure(endpoint("A"), endpoint("B"))
    assert rust["distances"]["A:1:"]["B:1:"] == pytest.approx(distance.length_mm, abs=1e-7)


@pytest.mark.parametrize("gap,segments,state", [
    (-.002, 32, "certain_contact"), (-.002, 8, "numerically_ambiguous"),
    (-.0001, 32, "numerically_ambiguous"), (0, 32, "numerically_ambiguous"),
    (.0015, 32, "numerically_ambiguous"), (.0021, 32, "certain_separation"),
])
def test_f08_error_budget(gap, segments, state):
    error = .0005 + sagitta_mm(.305, segments)
    a = Copper("a", "PAD", "S", (1,), box(-1, 0, 0, 1), uncertainty_mm=error)
    b = Copper("b", "PAD", "S", (1,), box(gap, 0, 1, 1), uncertainty_mm=error)
    evidence = contact_evidence(a, b, 1)
    assert evidence.physical_state == state
    assert evidence.uncertainty_bound_mm == pytest.approx(2 * error)


def test_pour_gap_includes_void_boundaries_and_rejects_bbox_false_positives():
    zone = box(0, 0, 10, 10).difference(box(2, 2, 8, 8)).union(box(12, 0, 13, 1))
    pour = Copper("plane", "COPPER", "S", (1,), zone)
    for x in [1, 2.001, 4, 10.1, 11.8]:
        pad_shape = box(x, 3, x + .1, 4)
        land = Copper("land", "PAD", "S", (1,), pad_shape)
        expected = zone.distance(pad_shape)
        assert contact_evidence(land, pour, 1).distance_mm == pytest.approx(expected)
        assert bool(ElectricalConnectivityView([pour, land]).evidence) == (expected <= .002)


def test_rigid_pad_overlap_excludes_only_shared_writeback():
    for comp, gap, radius, certain in [
        ("U", -.00005, 0, True), ("U", 0, 0, False), ("U", .00005, 0, False),
        ("U", -.00005, .1, False), ("U", -.0002, .1, True), ("V", -.00005, 0, False),
    ]:
        error = .0005 + sagitta_mm(radius)
        first = Copper("U.1", "PAD", "S", (1,), box(-1, 0, 0, 1),
                       endpoint=("U", "1", "", "S"), uncertainty_mm=error)
        second = Copper(f"{comp}.2", "PAD", "S", (1,), box(gap, 0, 1, 1),
                        endpoint=(comp, "2", "", "S"), uncertainty_mm=error)
        evidence = contact_evidence(first, second, 1)
        assert evidence.physical_state == ("certain_contact" if certain else "numerically_ambiguous")
        assert evidence.uncertainty_bound_mm == pytest.approx(2 * (sagitta_mm(radius) if comp == "U" else error))
        assert evidence.overlap_width_mm == pytest.approx(max(0, -gap))
        assert contact_evidence(first, second, 1, measure_width=False).physical_state == evidence.physical_state


def test_f19_edge_provenance_and_uncertain_length():
    board = BoardIRv2(components=[pad("A", 0, 0), pad("B", 4, 0)],
                      tracks=[trace("a", (0, 0), (1, 0)), trace("b", (1.2015, 0), (3, 0))])
    routing = RoutingResultV2.from_board(board)
    routing.tracks.append(trace("ai", (3, 0), (4, 0), ownership="router_generated"))
    report = audit_board_v2(board, routing=routing)
    assert report.certain_connected_endpoints == report.connected_endpoints == 0
    assert report.compat_connected_endpoints == 2 and report.ambiguous_contact_count == 1
    assert report.endpoints_dependent_on_ambiguous_contacts == ["A.1", "B.1"]
    current = board.model_copy(update={"tracks": routing.tracks})
    result = RoutedLengthView(electrical(current)).measure(endpoint("A"), endpoint("B"))
    assert result.uncertain and result.length_mm is None
    rust = inspect(board, routing)
    assert rust["uncertain_lengths"]["A:1:"]["B:1:"]
    assert len(rust["partition"]["S"]) == 2 and len(rust["compat_partition"]["S"]) == 1
    routing.tracks[1].end_x_mm = 3.01
    assert audit_board_v2(board, routing=routing).compat_connected_endpoints == 0
    routing.tracks[1] = trace("replacement", (1.2015, 0), (3, 0), ownership="router_generated")
    assert audit_board_v2(board, routing=routing).compat_connected_endpoints == 0
    assert len(inspect(board, routing)["compat_partition"]["S"]) == 2


def test_f19_rotation_invalidates_even_a_symmetric_historical_land():
    board = BoardIRv2(components=[pad("A", 0, 0), pad("B", 2, 0)],
                      tracks=[trace("t", (.3015, 0), (2, 0))])
    assert audit_board_v2(board).compat_connected_endpoints == 2
    plan = PlacementPlanV2.from_board(board)
    plan.poses[0].angle_deg = 90
    assert audit_board_v2(board, placement=plan).compat_connected_endpoints == 0


def test_i7_overlap_t_via_and_dependency():
    board = BoardIRv2(components=[pad("A", 5, -3), pad("B", 9, 2.15, 2)], vias=[via(9, .15)],
                      tracks=[trace("a", (0, 0), (10, 0)), trace("b", (12, .15), (2, .15)),
                              trace("t", (5, 0), (5, -3)), trace("back", (9, .15), (9, 2.15), 2)])
    graph = electrical(board)
    measured = RoutedLengthView(graph).measure(endpoint("A"), endpoint("B"))
    assert not measured.uncertain and measured.length_mm == pytest.approx(9)
    impact = ResourceDependencyView(graph, explicit_users={"hole": ["escape"]}).removal_impact("hole")
    assert impact.explicit_users == {"escape"} and impact.physical_dependents == {"a", "b", "back"}
    assert inspect(board)["distances"]["A:1:"]["B:1:"] == pytest.approx(9)


def test_cavity_and_unused_inner_land_are_not_conductors():
    board = BoardIRv2(active_copper_layers=[1, 6, 2], vias=[via(0, 0, unused_inner_layers=[6])],
                      tracks=[trace("inside", (0, 0), (.01, 0)), trace("inner", (-1, 0), (1, 0), 6)])
    assert len(electrical(board).physical_islands["S"]) == 3
    assert len(inspect(board)["islands"]["S"]) == 3


def pair_board(stations):
    components, stages = [], []
    for name, x, yp, yn in stations:
        pins, refs = [], []
        for net, y, pol in (("P", yp, "pos"), ("N", yn, "neg")):
            pins.append(PadV2(pad_number=net, net=net, rel_y_mm=y, width_mm=.4, height_mm=.4))
            refs.extend(TypedEndpointRef(comp_id=name, designator=name, pad_number=net, net=net,
                                         role=f"diff_{pol}_{direction}") for direction in ("in", "out"))
        components.append(ComponentV2(id=name, designator=name, x_mm=x, pads=pins))
        stages.append(DiffPairStageRef(comp_id=name, designator=name, endpoint_refs=refs))
    pair = DiffPairV2Constraint(name="lane", positive_net="P", negative_net="N", stages=stages,
                                flow_chain=[s.designator for s in stages])
    return BoardIRv2(components=components), Contractv2(diff_pairs=[pair])


def test_f23_detour_projection_and_short():
    board, contract = pair_board([("A", 0, 0, 2), ("B", 4, 2, 0)])
    board.tracks = [trace("p", (0, 0), (4, 2), net="P")]
    points = [(0, 2), (0, 4), (6, 4), (6, 0), (4, 0)]
    board.tracks.extend(trace(str(i), a, b, net="N") for i, (a, b) in enumerate(zip(points, points[1:])))
    item = audit_board_v2(board, contract=contract).diff_pair_reports[0]
    assert item.flow_chain_pass and not item.polarity_crossings and not item.same_layer_copper_conflicts
    board.tracks[1:] = [trace("n", (0, 2), (4, 0), layer=2, net="N")]
    for c in board.components:
        c.pads[1].layer_id = 2
    item = audit_board_v2(board, contract=contract).diff_pair_reports[0]
    assert item.flow_chain_pass and len(item.projection_crossings) == 1
    assert not item.polarity_crossings and not item.same_layer_copper_conflicts
    board.tracks[1].layer_id = 1
    item = audit_board_v2(board, contract=contract).diff_pair_reports[0]
    assert not item.projection_crossings and item.same_layer_copper_conflicts[0]["short"]


def test_f23_actual_swapped_roles_fail_without_projected_crossing():
    board, contract = pair_board([("A", 0, 0, 2), ("B", 4, 0, 2)])
    board.tracks = [trace("p", (0, 0), (4, 0), net="P"), trace("n", (0, 2), (4, 2), net="N")]
    for ref in contract.diff_pairs[0].stages[1].endpoint_refs:
        if ref.role.endswith("_in"):
            ref.role = "diff_neg_in" if ref.net == "P" else "diff_pos_in"
    item = audit_board_v2(board, contract=contract).diff_pair_reports[0]
    assert item.polarity_crossings == [("A", "B")] and not item.flow_chain_pass
    assert not item.projection_crossings and not item.same_layer_copper_conflicts


def test_f23_stage_removal_detects_loop():
    board, contract = pair_board([("A", 0, 0, 2), ("B", 2, 0, 2), ("C", 4, 0, 2)])
    board.tracks = [trace("p", (0, 0), (4, 0), net="P"), trace("n", (0, 2), (4, 2), net="N")]
    assert audit_board_v2(board, contract=contract).diff_pair_reports[0].flow_chain_pass
    points = [(0, 0), (0, -2), (4, -2), (4, 0)]
    board.tracks.extend(trace(str(i), a, b, net="P") for i, (a, b) in enumerate(zip(points, points[1:])))
    item = audit_board_v2(board, contract=contract).diff_pair_reports[0]
    assert not item.flow_chain_pass and [v["stage"] for v in item.bypass_violations] == ["B"]
    assert inspect(board, contract=contract)["constraints"]["diff_pair:lane"] == "failed"


def test_f24_identity_replacement_and_worsening():
    def report(objects, gap=.1):
        return AuditReportV2(copper_clearance_violations=[
            dict(objects=objects, layer_id=1, clearance_mm=gap, required_clearance_mm=.2)
        ])

    old, latest = report(["a", "b"]), report(["a", "c"])
    changes = latest.compare_defects(old)
    assert changes.new == latest.defect_identities() and changes.resolved == old.defect_identities()
    assert latest.semantic_digest() != old.semantic_digest()
    assert report(["b", "a"]).semantic_digest() == old.semantic_digest()
    assert report(["b", "a"], .01).compare_defects(old).worsened == old.defect_identities()
    assert old.compare_defects(old).inherited == old.defect_identities()


@pytest.mark.parametrize("source", BOARDS, ids=lambda path: path.parents[1].name)
def test_i9_original_copper_round_trip(source, tmp_path):
    assert len(BOARDS) == 3
    board = load_board_v2(source)
    before = audit_board_v2(board)
    assert before.total_endpoints > 0
    if board.tracks:
        assert before.certain_connected_endpoints == before.compat_connected_endpoints == before.total_endpoints == 244, (
            before.unconnected_endpoints
        )
    output = tmp_path / "original.epcb2"
    writeback_v2(source, PlacementPlanV2.from_board(board), RoutingResultV2.from_board(board), output)
    after = audit_board_v2(load_board_v2(output), baseline_board=board)
    assert after.semantic_digest() == before.semantic_digest()
    assert after.certain_connected_endpoints == before.certain_connected_endpoints


@pytest.mark.parametrize("source", BOARDS, ids=lambda path: path.parents[1].name)
def test_f07_original_endpoint_partition_matches_rust(source):
    board = load_board_v2(source)
    expected = {}
    for island in electrical(board).electrical_partition():
        expected.setdefault(island[0][-1], []).append(sorted(":".join(key[:3]) for key in island))
    assert inspect(board)["partition"] == {net: sorted(groups) for net, groups in expected.items()}
