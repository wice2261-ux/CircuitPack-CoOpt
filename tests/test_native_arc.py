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
