"""Stage 1 net-class authority and independently audited fine-pitch escapes."""

import json

import pytest
from shapely.geometry import LineString, box

from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, NativeRuleInventory, NetClassV2, PadV2,
    PlacementPlanV2, RoutingRequestV2, RoutingResultV2, TrackV2,
)
from coopt_v2.router.rust_router import RustRoutingEngineV2
from cpco.llm.agent_loop import (
    _UPSTREAM_SYSTEM, apply_upstream_semantic_patch, build_upstream_digest,
)


def _board():
    return BoardIRv2(active_copper_layers=[1], components=[
        ComponentV2(id=ref, designator=ref, x_mm=x, y_mm=2, pads=[
            PadV2(pad_id="p", pad_number="1", net="rail", width_mm=size, height_mm=size),
            PadV2(pad_id="s", pad_number="2", net="sense", rel_y_mm=.5, width_mm=.25, height_mm=.25),
        ])
        for ref, x, size in [("load", 2, .25), ("source", 7, .4)]
    ])


def _power(*nets):
    return Contractv2(net_classes=[NetClassV2(name="power", nets=list(nets), width_mm=.4, clearance_mm=.15)])


def _straight(net, y, width):
    return TrackV2(id=net, net=net, layer_id=1, start_x_mm=2, start_y_mm=y,
                   end_x_mm=7, end_y_mm=y, width_mm=width)


def test_split_exclusive_and_audited():
    board = _board()
    board.components[1].pads[0].height_mm = .25
    identity = board.pin_net_identity()
    base = _power("rail", "sense")
    patch = {"net_classes": [{
        "name": "logic_power", "nets": ["rail", "missing", "rail"], "width_mm": .25,
        "clearance_mm": .15, "neck_down": {"min_width_mm": .18, "max_length_mm": 1.25},
    }]}
    contract, changes, warnings = apply_upstream_semantic_patch(board, base, patch, provenance="unit")
    assert any("missing" in warning for warning in warnings)
    assert any("net_class:logic_power" in change for change in changes)
    assert board.pin_net_identity() == identity
    assert base.net_classes[0].nets == ["rail", "sense"]
    classes = {nc.name: nc for nc in contract.net_classes}
    assert {name: nc.nets for name, nc in classes.items()} == {"power": ["sense"], "logic_power": ["rail"]}
    logic = classes["logic_power"]
    profile = logic.width_profile
    assert logic.width_mm == profile.nominal_width_mm == .25
    assert profile.enforcement == "strict"
    neck = profile.neck_down
    assert (neck.min_width_mm, neck.max_length_mm, neck.min_clearance_mm) == (.18, 1.25, .15)
    assert neck.scope == "pad_entry" and neck.provenance == profile.provenance == "unit"
    routing = RoutingResultV2(tracks=[_straight("rail", 2, .25), _straight("sense", 2.5, .4)])
    assert audit_board_v2(board, routing=routing, contract=base).track_width_violations
    audit = audit_board_v2(board, routing=routing, contract=contract)
    assert not audit.track_width_violations and audit.lexicographic_key()[0] == 0, audit

    update = {"net_classes": [{"name": "logic_power", "nets": ["sense"], "width_mm": .22, "neck_down": None}]}
    merged, _, warnings = apply_upstream_semantic_patch(board, contract, update)
    assert not warnings
    only, = merged.net_classes
    assert only.name == "logic_power" and sorted(only.nets) == ["rail", "sense"]
    assert only.width_mm == .22 and only.clearance_mm == board.default_clearance_mm
    assert only.width_profile is None or only.width_profile.neck_down is None


@pytest.mark.parametrize("invalid", [
    {"width_mm": .126}, {"width_mm": 2.51}, {"width_mm": True}, {"width_mm": float("nan")},
    {"clearance_mm": .142}, {"clearance_mm": float("inf")}, {"clearance_mm": 1.01},
    {"neck_down": {"min_width_mm": .126, "max_length_mm": 1}},
    {"neck_down": {"min_width_mm": .25, "max_length_mm": 1}},
    {"neck_down": {"min_width_mm": .18, "max_length_mm": 1.51}},
    {"neck_down": {"min_width_mm": .18, "max_length_mm": .19}},
    {"neck_down": {"min_width_mm": .18}}, {"nets": ["unknown"]},
])
def test_invalid_split_preserves_membership(invalid):
    base = _power("rail")
    item = {"name": "logic_power", "nets": ["rail"], "width_mm": .25} | invalid
    contract, changes, warnings = apply_upstream_semantic_patch(_board(), base, {"net_classes": [item]})
    assert warnings and not changes and contract.net_classes == base.net_classes


def test_native_width_and_clearance_floors():
    board = _board()
    board.native_rules = NativeRuleInventory(native_track_mm=.18, native_contact_mm=.17)
    base = _power("rail")
    item = {"name": "logic_power", "nets": ["rail"], "width_mm": .25, "clearance_mm": .18}
    for invalid in ({"width_mm": .126}, {"clearance_mm": .17},
                    {"neck_down": {"min_width_mm": .126, "max_length_mm": 1}}):
        contract, changes, warnings = apply_upstream_semantic_patch(board, base, {"net_classes": [item | invalid]})
        assert warnings and not changes and contract.net_classes == base.net_classes
    item["width_mm"] = .17
    item["neck_down"] = {"min_width_mm": .15, "max_length_mm": 1}
    contract, _, warnings = apply_upstream_semantic_patch(board, base, {"net_classes": [item]})
    assert not warnings and contract.net_classes[0].width_mm == .17
    assert contract.net_classes[0].width_profile.neck_down.min_width_mm == .15


def test_prompt_and_digest_expose_power_sizing_and_sensor_placement():
    schema, _ = json.JSONDecoder().raw_decode(_UPSTREAM_SYSTEM[_UPSTREAM_SYSTEM.index("{"):])
    assert {"name", "nets", "width_mm", "clearance_mm", "neck_down"} <= schema["net_classes"][0].keys()
    prompt = _UPSTREAM_SYSTEM.lower()
    assert all(term in prompt for term in ("high-current", "low-current", "fine-pitch", "symmetr", "sensor",
                                           "centroid", "thermal"))
    board = _board()
    nets = [f"aux{i}" for i in range(15)] + ["rail"]
    board.components[0].pads.extend(
        PadV2(pad_id=n, pad_number=n, net=n, width_mm=.3, height_mm=.3, rel_x_mm=i)
        for i, n in enumerate(nets[:-1], 1)
    )
    row, = build_upstream_digest(board, _power(*nets))["net_classes"]
    assert row["nets"] == nets
    assert row["min_pad_pitch_mm"] == .5 and row["min_pad_width_mm"] == .25


def test_rust_proactive_entry_and_adjacent_signal_escape():
    board = _board()
    patch = {"net_classes": [{
        "name": "power", "nets": ["rail"], "width_mm": .4,
        "neck_down": {"min_width_mm": .2, "max_length_mm": 1.25},
    }]}
    contract, _, warnings = apply_upstream_semantic_patch(board, _power("rail"), patch)
    assert not warnings
    # A nominal exit would clear the neighbouring pad, so recovery after failure cannot suffice.
    full = RoutingResultV2(tracks=[_straight("rail", 2, .4)])
    assert not audit_board_v2(board, routing=full, contract=contract).copper_clearance_violations
    plan = PlacementPlanV2.from_board(board)
    result = RustRoutingEngineV2().route(RoutingRequestV2(
        board=board, placement=plan, contract=contract, target_nets=["rail", "sense"],
    )).result
    assert any(t.net == "sense" for t in result.tracks)
    power = [t for t in result.tracks if t.net == "rail"]
    assert any(t.width_mm == .4 for t in power)
    land = box(2 - .125, 2 - .125, 2 + .125, 2 + .125)
    entries = [t for t in power if LineString([(t.start_x_mm, t.start_y_mm), (t.end_x_mm, t.end_y_mm)])
               .distance(land) < t.width_mm / 2]
    assert entries and all(.2 <= t.width_mm <= .25 for t in entries), power
    audit = audit_board_v2(board, plan, result, contract)
    assert not audit.track_width_violations and not audit.copper_clearance_violations
    assert audit.lexicographic_key()[0] == 0, audit
    assert audit.endpoint_connectivity_ratio == audit.net_routed_ratio == 1
    assert not audit.unrouted_nets
