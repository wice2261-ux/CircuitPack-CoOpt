"""Independent pad-entry checks and end-to-end serialized copper."""

import json

import pytest

from coopt_v2.adapters import load_board_v2, writeback_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, NeckDownPolicyV2, NetClassV2, PadV2,
    PlacementPlanV2, RoutingRequestV2, RoutingResultV2, TrackV2, ViaV2, WidthProfileV2,
)
from coopt_v2.router.rust_router import RustRoutingEngineV2


def _contract(authorized=True, gap=None):
    neck = NeckDownPolicyV2(min_width_mm=.2, max_length_mm=1., min_clearance_mm=gap,
                            provenance="explicit_contract")
    profile = WidthProfileV2(nominal_width_mm=.4, neck_down=neck) if authorized else None
    return Contractv2(net_classes=[NetClassV2(name="wide", nets=["n"], width_mm=.4,
                                             clearance_mm=.2, width_profile=profile)])


def _track(name, start, end, width=.2, y=0., net="n"):
    return TrackV2(id=name, net=net, layer_id=1, start_x_mm=start, start_y_mm=y,
                   end_x_mm=end, end_y_mm=y, width_mm=width)


def _board():
    pad = PadV2(pad_id="p", pad_number="1", net="n", width_mm=.2, height_mm=.2)
    return BoardIRv2(components=[ComponentV2(id="c", designator="land", x_mm=0., y_mm=0., pads=[pad])])


@pytest.mark.parametrize("auth,tracks,reason", [
    (False, [_track("a", 0, .5)], "unauthorized_neck_down"),
    (True, [_track("a", 0, .5, .15)], "below_min_neck_width"),
    (True, [_track("a", 0, .6, .4), _track("b", .6, 1)], "unanchored_neck_down"),
    (True, [_track("a", 0, .6), _track("b", .6, 1.05)], "neck_length_exceeded"),
])
def test_width_violations_are_hard(auth, tracks, reason):
    audit = audit_board_v2(_board(), routing=RoutingResultV2(tracks=tracks), contract=_contract(auth))
    assert audit.lexicographic_key()[0] == 1
    assert audit.track_width_violations[0]["reason"] == reason
    assert any(k.rule_id == "track_width_violations" for k in audit.defect_identities())


def test_only_unchanged_derived_source_geometry_is_exempt():
    board = _board()
    track = _track("a", 0., .5)
    board.tracks = [track]
    contract = _contract(False)
    assert audit_board_v2(board, contract=contract).track_width_violations
    contract.net_classes[0].provenance = "legacy_derived_contract"
    assert not audit_board_v2(board, contract=contract).track_width_violations
    changed = track.model_copy(update={"end_x_mm": .6})
    assert audit_board_v2(board, routing=RoutingResultV2(tracks=[changed]),
                          contract=contract).track_width_violations


def test_advisory_width_profile_skips_width_defect_without_weakening_clearance():
    neck = NeckDownPolicyV2(min_width_mm=.2, max_length_mm=1., min_clearance_mm=.1)
    advisory = Contractv2(net_classes=[NetClassV2(
        name="wide", nets=["n"], width_mm=.4, clearance_mm=.2,
        width_profile=WidthProfileV2(nominal_width_mm=.4, neck_down=neck, enforcement="advisory"),
    )])
    tracks = [_track("a", .4, .9, .2), _track("b", .6, .9, y=.37, net="other")]
    audit = audit_board_v2(_board(), routing=RoutingResultV2(tracks=tracks), contract=advisory)
    assert not audit.track_width_violations
    assert [v["required_clearance_mm"] for v in audit.copper_clearance_violations] == [.2]


@pytest.mark.parametrize("start,width,y,expected", [
    (0., .2, .37, None), (0., .2, .34, .15), (.4, .2, .37, .2),
    (0., .4, .47, .2), (0., .15, .35, .2),
])
def test_only_valid_necks_can_reduce_own_clearance(start, width, y, expected):
    tracks = [_track("a", start, .9, width), _track("b", .6, .9, y=y, net="other")]
    audit = audit_board_v2(_board(), routing=RoutingResultV2(tracks=tracks), contract=_contract(gap=.1))
    assert [v["required_clearance_mm"] for v in audit.copper_clearance_violations] == (
        [] if expected is None else [expected])
    assert bool(audit.lexicographic_key()[0]) == (expected is not None)


def _fixture(path):
    records = []

    def add(kind, ref, **data):
        header = dict(type=kind, ticket=len(records) + 1, id=ref)
        records.append(f"{json.dumps(header)}||{json.dumps(data)}|")

    pins = [("a", 0, 0, 8, "n"), ("b", 160, 0, 8, "n"),
            ("u", 0, 17, 32, "guard"), ("v", 0, -17, 32, "guard")]
    add("DOCHEAD", "", docType="FOOTPRINT", uuid="lands")
    for pin, x, y, width, _ in pins:
        add("PAD", pin, layerId=1, num=pin, centerX=x, centerY=y,
            defaultPad=dict(padType="RECT", width=width, height=8))
    add("DOCHEAD", "", docType="PCB", uuid="pcb")
    add("COMPONENT", "c", layerId=1, x=100, y=100, angle=0, footprintId="lands",
        attrs={"Designator": "test"})
    for pin, _, _, _, net in pins:
        add("PAD_NET", json.dumps(["PAD_NET", "c", pin, pin]), padNet=net)
    path.write_text("\n".join(records) + "\n", encoding="utf-8")
    return load_board_v2(path)


def test_authorized_branch_and_writeback(tmp_path):
    source, output = tmp_path / "source.epcb2", tmp_path / "routed.epcb2"
    board = _fixture(source)
    assert [p.net for p in board.components[0].pads].count("n") == 2
    plan = PlacementPlanV2.from_board(board)
    for authorized in [False, True]:
        contract = _contract(authorized)
        request = RoutingRequestV2(board=board, placement=plan, contract=contract, target_nets=["n"])
        routed = RustRoutingEngineV2().route(request)
        if not authorized:
            assert not routed.result.tracks
            assert any(f["code"] == "NoLegalContact" and f["min_margin_mm"] < 0
                       for f in routed.feedback.route_failures)
            continue
        assert {t.width_mm for t in routed.result.tracks} == {.2, .4}
        audit = audit_board_v2(board, plan, routed.result, contract)
        assert audit.lexicographic_key()[0] == 0, audit
        assert "n" not in audit.unrouted_nets
        writeback_v2(source, plan, routed.result, output)
        check = audit_board_v2(load_board_v2(output), contract=contract, baseline_board=board)
        assert check.semantic_digest() == audit.semantic_digest()


def test_reroute_generated_ids_can_swap_track_and_via(tmp_path):
    source, first, second = (tmp_path / f"{name}.epcb2" for name in ("source", "first", "second"))
    board = _fixture(source)
    plan = PlacementPlanV2.from_board(board)
    track = _track("a1", 1., 2., .4, y=1.).model_copy(update={"ownership": "router_generated"})
    via = ViaV2(id="a2", net="n", x_mm=4., y_mm=1., drill_mm=.3, diameter_mm=.6,
                physical_drill_span=[1, 2], conductive_span=[1, 2], ownership="router_generated")
    writeback_v2(source, plan, RoutingResultV2(tracks=[track], vias=[via]), first)
    swapped = RoutingResultV2(tracks=[track.model_copy(update={"id": via.id})],
                              vias=[via.model_copy(update={"id": track.id})])
    with pytest.raises(ValueError, match="collides"):
        writeback_v2(first, plan, swapped, second, replace_unlocked=False)
    writeback_v2(first, plan, swapped, second)
    reloaded = load_board_v2(second)
    assert [t.id for t in reloaded.tracks] == [via.id]
    assert [v.id for v in reloaded.vias] == [track.id]
    assert reloaded.pin_net_identity() == board.pin_net_identity()
