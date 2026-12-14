"""JLCEDA Pro REGION prohibitions are independent per primitive."""

from pathlib import Path

import pytest
from shapely.geometry import box

from coopt_v2.adapters import load_board_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.full_benchmark import _placement_region
from coopt_v2.placer.micro_perturb import diagnose_bottleneck
from coopt_v2.planner.channel_graph import build_channel_graph
from coopt_v2.planner.placement import PlacementScorer
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, ConflictWitness, Contractv2, GeometryRegion, PadV2,
    PlacementPlanV2, PlacementRequestV2, RoutingRequestV2, TrackV2, ViaV2,
)
from coopt_v2.router import ReferenceRoutingEngineV2, RustRoutingEngineV2


def _keepout(flags):
    return GeometryRegion(region_id="restriction", kind="keepout", prohibit_types=flags,
                          outer_ring_mm=list(box(0, 0, 10, 8).exterior.coords))


def _probe_board(region):
    point = region.polygon.representative_point()
    x, y = point.x, point.y
    layer = 1 if region.applies_to([1]) else 2
    zones = [
        GeometryRegion(region_id=key, kind="copper_zone", layer_ids=[layer], net="probe",
                       outer_ring_mm=list(box(x - .1, y - .1, x + .1, y + .1).exterior.coords), **attrs)
        for key, attrs in [
            ("drop", dict(feature_role="derived_teardrop")),
            ("pour", dict(feature_role="derived_fill", fill_validity="valid")),
            ("solid", dict(feature_role="fixed_copper")),
            ("default", {}),
            ("outline", dict(is_filled=False)),
        ]
    ]
    return BoardIRv2(
        board_outline_bbox=BBox2D.from_bounds((x - 5, y - 4, x + 5, y + 4)),
        geometry_regions=[region, *zones],
        components=[ComponentV2(id="part", designator="part", x_mm=x, y_mm=y,
                                layer_id=layer, layer="TOP" if layer == 1 else "BOTTOM")],
        tracks=[TrackV2(id="trace", net="probe", layer_id=layer, start_x_mm=x - 1, start_y_mm=y,
                        end_x_mm=x + 1, end_y_mm=y, width_mm=.2)],
        vias=[ViaV2(id="via", net="probe", x_mm=x + .2, y_mm=y, drill_mm=.3, diameter_mm=.6)],
    )


ALL_COPPER = {"trace", "via", "drop", "pour", "solid", "default"}


@pytest.mark.parametrize("flags, expected, component", [
    (["COPPER"], {"pour", "solid", "default"}, False),
    (["FILL"], {"solid"}, False),
    (["TRACK"], {"trace", "drop"}, False),
    (["VIA"], {"via"}, False),
    (["COMPONENT"], set(), True),
    (["track", "ViA"], {"trace", "drop", "via"}, False),
    (["COPPER", "COMPONENT", "TRACK", "VIA"], ALL_COPPER, True),
    ([], ALL_COPPER, True),
])
def test_primitive_restrictions(flags, expected, component):
    board = _probe_board(_keepout(flags))
    audit = audit_board_v2(board)
    assert {v["object_ref"] for v in audit.copper_keepout_violations} == expected
    assert bool(audit.component_keepout_violations) == component
    plan = PlacementPlanV2.from_board(board)
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=Contractv2()))
    assert scorer.legal(plan) == (not component)


def test_placement_proposal_only_extends_track_exclusions():
    for flags in ([], ["COPPER"], ["VIA"], ["tRack", "component"]):
        region = _keepout(flags)
        assert _placement_region(region) is region
    region = _keepout(["track", "COPPER"])
    assert _placement_region(region).prohibit_types == ["track", "COPPER", "COMPONENT"]
    assert region.prohibit_types == ["track", "COPPER"]


def _routing_board():
    return BoardIRv2(
        geometry_regions=[
            GeometryRegion(region_id="edge", kind="board_outline", outer_ring_mm=list(box(0, 0, 10, 8).exterior.coords)),
            _keepout(["COPPER"]),
            GeometryRegion(region_id="drop", kind="copper_zone", feature_role="derived_teardrop",
                           layer_ids=[1], net="link", outer_ring_mm=list(box(2, 3.9, 2.3, 4.1).exterior.coords)),
        ],
        components=[
            ComponentV2(id=side, designator=side, layer=side, layer_id=layer, x_mm=x, y_mm=4,
                        pads=[PadV2(pad_number="1", pad_id="1", net="link", layer_id=layer,
                                    width_mm=.4, height_mm=.4)])
            for x, side, layer in [(2, "TOP", 1), (8, "BOTTOM", 2)]
        ],
    )


@pytest.mark.parametrize("engine", [ReferenceRoutingEngineV2, RustRoutingEngineV2])
def test_pour_keepout_allows_layer_change(engine):
    board = _routing_board()
    request = RoutingRequestV2(board=board, placement=PlacementPlanV2.from_board(board), contract=Contractv2())
    result = engine().route(request).result
    assert result.tracks and result.vias
    audit = audit_board_v2(board, routing=result)
    assert audit.certain_connected_endpoints == 2
    assert not audit.component_keepout_violations
    assert not audit.copper_keepout_violations


def test_pour_keepout_preserves_channels_and_placement():
    board = _routing_board()
    plan, contract = PlacementPlanV2.from_board(board), Contractv2()
    graph = build_channel_graph(board, plan, contract)
    assert any(edge.layer_id is None for edge in graph.edges.values())
    assert any(edge.layer_id is not None for edge in graph.edges.values())
    assert graph.portals and not graph.proofs
    audit = audit_board_v2(board)
    assert not audit.copper_keepout_violations
    witness = ConflictWitness(witness_id="escape", kind="channel_overflow", blocking_comp_ids=["TOP"],
                              evidence_level="HEURISTIC_CONGESTION", region_bbox=BBox2D.from_bounds((1, 4, 3, 4)))
    diagnosis = diagnose_bottleneck(board, contract, plan, witness, audit)
    assert not diagnosis.keepout_intrusions


def _real_board(name):
    source = Path(__file__).resolve().parents[2] / "benchmarks/boards" / name / "pcb/PCB1.epcb2"
    board = load_board_v2(source)
    region = next(r for r in board.geometry_regions if r.kind == "keepout" and r.region_id == "9198fa1a8efd5f82")
    return board, region


def test_real_board_c_pour_only():
    board, region = _real_board("BoardC_IMU_4L")
    assert region.prohibit_types == ["COPPER"]
    report = audit_board_v2(board)
    for violations in (report.copper_keepout_violations, report.component_keepout_violations):
        assert not [v for v in violations if v["region_id"] == region.region_id]


def test_real_board_a_full_keepout():
    _, region = _real_board("BoardA_USB_Power")
    assert set(region.prohibit_types) == {"COPPER", "COMPONENT", "TRACK", "VIA"}
    report = audit_board_v2(_probe_board(region))
    assert {v["object_ref"] for v in report.copper_keepout_violations} == ALL_COPPER
    assert report.component_keepout_violations == [{"comp_id": "part", "region_id": region.region_id}]
