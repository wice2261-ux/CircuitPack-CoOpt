"""Land geometry and rail/clock placement independently of the router."""

from coopt_v2._geometry import footprint_to_world
from coopt_v2.placer import CPSATPlacementEngineV2
from coopt_v2.placer.objective import _functional_links
from coopt_v2.planner.placement import PlacementScorer, pose_map
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, Contractv2, NativeRuleInventory, PadV2,
    PlacementPlanV2, PlacementRequestV2,
)


def _part(name, x, y, *nets, **options):
    return ComponentV2(
        id=name, designator=name, x_mm=x, y_mm=y,
        courtyard_polygon_mm=[(-.1, -.1), (.1, -.1), (.1, .1), (-.1, .1)],
        pads=[PadV2(pad_number=str(i), width_mm=.4, height_mm=.4, rel_x_mm=i, net=n)
              for i, n in enumerate(nets)], **options,
    )


def _request(*parts):
    board = BoardIRv2(
        components=list(parts), board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)),
        native_rules=NativeRuleInventory(native_edge_mm=.42, native_contact_mm=.30),
    )
    return PlacementRequestV2(board=board, contract=Contractv2())


def test_rotated_bottom_copper_setback():
    part = _part("part", 4, 1.5, "signal", layer="BOTTOM", angle_deg=90)
    part.pads[0].copper_offset_x_mm = 1
    part.pads[0].layer_id = 2
    req = _request(part)
    scorer = PlacementScorer(req)
    assert not scorer.legal(PlacementPlanV2.from_board(req.board))
    plan = CPSATPlacementEngineV2().place(req)
    assert scorer.legal(plan)
    copper = footprint_to_world(part.pads[0].local_copper(), plan.poses[0])
    assert scorer.outline.covers(copper) and scorer.outline.boundary.distance(copper) >= .42


def test_foreign_land_spacing_against_fixed_part():
    fixed = _part("fixed", 5, 4, "a", locked=True)
    movable = _part("movable", 5.47, 4, "b")
    req = _request(fixed, movable)
    scorer = PlacementScorer(req)
    assert not scorer.legal(PlacementPlanV2.from_board(req.board))
    plan = CPSATPlacementEngineV2().place(req)
    poses = pose_map(req.board, plan)
    a, b = [footprint_to_world(p.pads[0].local_copper(), poses[p.id]) for p in (fixed, movable)]
    assert a.distance(b) >= .30 and poses[fixed.id].x_mm == 5


def test_private_clock_signal_and_bypass_share_ic_not_connector():
    ic = _part("IC55", 5, 6, "PWR", "VSS", "$private", "data")
    bypass = _part("C98", 1, 1, "VSS", "PWR")
    clock = _part("X44", 2, 1, "PWR", "VSS", "PWR", "$private")
    header = _part("J45", 1, 2, "PWR", "VSS", "data")
    req = _request(ic, bypass, clock, header)
    links = {(src[0], src[1], dst[0], dst[1], timing)
             for src, dst, timing in _functional_links(req.board, req.contract)}
    assert links == {(bypass.id, "1", ic.id, "0", False), (clock.id, "3", ic.id, "2", True)}
