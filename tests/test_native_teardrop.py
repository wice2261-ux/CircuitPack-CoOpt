"""Native teardrops are derived copper with explicit owners."""
import pytest

from coopt_v2.adapters import load_board_v2, writeback_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import PlacementPlanV2, RoutingResultV2, TrackV2, ViaV2
from cpco.cli import _parser
from cpco.eprj3.stream import RecordStream
from cpco.orchestrator import CoOptConfig


def test_teardrop_cli():
    for flags, expected in [([], True), (["--teardrops"], True), (["--no-teardrops"], False)]:
        assert _parser().parse_args(["coopt", "board", *flags]).teardrops is expected
    assert CoOptConfig().enable_teardrops


@pytest.mark.parametrize("blocked", [False, True])
def test_teardrop_clearance_and_replacement(tmp_path, blocked):
    pcb = tmp_path / "probe.epcb2"
    pcb.write_text(
        '{"type":"DOCHEAD"}||{"docType":"PCB","uuid":"pcb"}|\n'
        '{"type":"POLY","id":"edge","ticket":1}||{"layerId":11,"path":["R",0,1000,1000,1000]}|\n'
        '{"type":"TEARDROP","id":"original","ticket":2}||{"layerId":1,"netName":"n",'
        '"path":[60,60,"L",80,60,70,70,60,60],"refs":[],"locked":false,"groupId":0}|\n',
        encoding="utf-8",
    )
    line = TrackV2(id="exit", net="n", layer_id=1, width_mm=.2, ownership="router_generated",
                   start_x_mm=5, start_y_mm=5, end_x_mm=10, end_y_mm=5)
    via = ViaV2(id="land", net="n", diameter_mm=.7, drill_mm=.3, x_mm=5, y_mm=5,
                ownership="router_generated")
    routing = RoutingResultV2(tracks=[line], vias=[via])
    if blocked:
        routing.tracks.append(line.model_copy(update=dict(id="other", net="other", start_x_mm=5.4,
                                                          start_y_mm=5.3, end_y_mm=5.3)))
    for enabled in [True, True, False]:
        writeback_v2(pcb, PlacementPlanV2(), routing, pcb, clear_unlocked_fills=True, enable_teardrops=enabled)
        drops = {r.id: r.payload for r in RecordStream.load(pcb).records if r.kind == "TEARDROP"}
        assert drops.pop("original")["refs"] == []
        assert len(drops) == int(enabled and not blocked)
        if drops:
            drop, = drops.values()
            assert drop["refs"] == ["exit", "land"]
            assert drop["path"][2] == "L" and drop["path"][:2] == drop["path"][-2:]
            assert audit_board_v2(load_board_v2(pcb)).lexicographic_key()[0] == 0
