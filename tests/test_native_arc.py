"""Signed endpoint sweeps across the v2 audit, native PCB stream and report bridge."""

from math import pi, sqrt

import pytest

from coopt_v2.adapters import load_board_v2, writeback_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import PlacementPlanV2, RoutingResultV2, TrackV2
from cpco.engines.coopt_v2_bridge import routing_v2_to_v1
from cpco.eprj3.reader import load_board
from cpco.eprj3.stream import RecordStream


@pytest.mark.parametrize("sign", [-1, 1])
def test_native_signed_quarter_roundtrip(tmp_path, sign):
    source = tmp_path / "empty.epcb2"
    source.write_text(
        '{"type":"DOCHEAD"}||{"docType":"PCB","uuid":"pcb"}|\n'
        '{"type":"POLY","id":"edge","ticket":1}||{"layerId":11,"path":["R",0,1000,1000,1000]}|\n',
        encoding="utf-8",
    )
    arc = TrackV2(id="curve", net="n", layer_id=1, width_mm=0.2, ownership="router_generated",
                  start_x_mm=5, start_y_mm=10, end_x_mm=11, end_y_mm=10, arc_angle_deg=sign * 90)
    routing = RoutingResultV2(tracks=[arc])
    written = writeback_v2(source, PlacementPlanV2(), routing, tmp_path / "arc.epcb2")
    record, = [r for r in RecordStream.load(written).records if r.id == arc.id]
    assert record.kind == "ARC"
    assert record.payload["arcType"] == "DOT"
    assert record.payload["angle"] == sign * 90
    loaded = load_board_v2(written)
    saved, = loaded.tracks
    assert saved.arc_angle_deg == arc.arc_angle_deg
    assert load_board(written).tracks[0].arc_angle_deg == arc.arc_angle_deg
    assert routing_v2_to_v1(routing).tracks[0].arc_angle_deg == arc.arc_angle_deg
    audit = audit_board_v2(loaded)
    assert audit.lexicographic_key()[0] == 0
    assert audit.total_track_length_mm == pytest.approx(3 * sqrt(2) * pi / 2)

    # Only the correct signed sweep collides. The chord and mirror are clear.
    sag = 3 * (sqrt(2) - 1)
    for y, hit in [(10 - sign * sag, True), (10, False), (10 + sign * sag, False)]:
        probe = TrackV2(id="probe", net="other", layer_id=1, width_mm=0.2,
                        start_x_mm=7.8, start_y_mm=y, end_x_mm=8.2, end_y_mm=y)
        checked = audit_board_v2(loaded, routing=RoutingResultV2(tracks=[saved, probe]))
        assert bool(checked.copper_clearance_violations) == hit

    straight = arc.model_copy(update={"arc_angle_deg": None})
    replaced = writeback_v2(written, PlacementPlanV2(), RoutingResultV2(tracks=[straight]),
                            tmp_path / "line.epcb2")
    line, = load_board_v2(replaced).tracks
    assert line.arc_angle_deg is None


@pytest.mark.parametrize("blocked", [False, True])
def test_cleanup_writes_arc_only_for_blocked_chamfers(tmp_path, blocked):
    from coopt_v2.protocol import BoardIRv2, Contractv2, RoutingRequestV2
    from coopt_v2.router import RustRoutingEngineV2

    board = BoardIRv2(default_clearance_mm=.05)
    tracks = [
        TrackV2(id=name, net="n", layer_id=1, width_mm=.2, ownership="router_generated",
                start_x_mm=5, start_y_mm=5, end_x_mm=x, end_y_mm=y)
        for name, x, y in [("h", 4, 5), ("v", 5, 6)]
    ]
    if blocked:
        # Both legs clear the obstacle. Even a 0.12 mm chamfer would violate spacing.
        tracks.append(TrackV2(id="stop", net="obstacle", layer_id=1, width_mm=.05,
                              start_x_mm=4.821, start_y_mm=5.179, end_x_mm=4.4, end_y_mm=5.6,
                              ownership="router_generated"))
    plan = PlacementPlanV2.from_board(board)
    result = RustRoutingEngineV2().route(RoutingRequestV2(
        board=board, contract=Contractv2(), placement=plan, target_nets=["n"],
        previous_routing=RoutingResultV2(tracks=tracks), cleanup_only=True, time_budget_s=2,
    )).result
    bends = [t for t in result.tracks if t.net == "n" and
             abs(t.start_x_mm - t.end_x_mm) > 1e-6 and abs(t.start_y_mm - t.end_y_mm) > 1e-6]
    bend, = bends
    assert abs(bend.start_x_mm - bend.end_x_mm) == pytest.approx(abs(bend.start_y_mm - bend.end_y_mm))
    assert abs(bend.arc_angle_deg or 0) == (90 if blocked else 0)

    source = tmp_path / "empty.epcb2"
    source.write_text('{"type":"DOCHEAD"}||{"docType":"PCB","uuid":"pcb"}|\n', encoding="utf-8")
    written = writeback_v2(source, plan, result, tmp_path / "corner.epcb2")
    assert sum(r.kind == "ARC" for r in RecordStream.load(written).records) == int(blocked)
