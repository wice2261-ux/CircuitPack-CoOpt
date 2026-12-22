"""Wave 1 fixtures shared with the Rust router, independently audited in Python."""
import json
from pathlib import Path

import pytest

from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import PlacementPlanV2, RoutingRequestV2
from coopt_v2.router.rust_router import RustRoutingEngineV2, find_rust_router

pytestmark = pytest.mark.skipif(find_rust_router() is None, reason="Rust router not built")
CASES = json.loads(Path(__file__).with_name("m5_repairs.json").read_text(encoding="utf-8"))


def _repair(case):
    req = RoutingRequestV2.model_validate(CASES[case])
    req.placement = PlacementPlanV2.from_board(req.board)
    prior = req.previous_routing
    before = audit_board_v2(req.board, req.placement, prior, req.contract)
    assert before.lexicographic_key()[0] == 0, before
    assert before.certain_connected_endpoints == before.total_endpoints - 2
    out = RustRoutingEngineV2().route(req)
    after = audit_board_v2(req.board, req.placement, out.result, req.contract)
    assert after.lexicographic_key()[0] == 0, after
    stats = out.feedback.search_metrics
    if case in {"rollback", "impossible"}:
        assert not out.feedback.converged
        assert out.result.tracks == prior.tracks and out.result.vias == prior.vias
        assert after.certain_connected_endpoints == before.certain_connected_endpoints
    else:
        assert out.feedback.converged, stats
        assert after.lexicographic_key()[:2] == (0, 0)
        assert after.certain_connected_endpoints == after.total_endpoints == len(req.board.components)
    assert stats["trunk_repair_attempts"] == stats["trunk_repair_commits"] + stats["trunk_repair_rollbacks"]
    return out.result, stats


def test_three_way_trunk():
    # A has a vertical tap on its horizontal trunk, leaving three islands.
    _, stats = _repair("trunk")
    assert stats["leaf_ripup_commits"] == 0
    assert stats["trunk_repair_commits"] == 1


def test_two_net_corridor_exchange():
    result, stats = _repair("exchange")
    assert stats["leaf_ripup_commits"] + stats["trunk_repair_commits"] == 1
    # At the divider the original route occupied the lower slot. Both
    # slots are single-file, and the victim can only use the lower one.
    for net, low, high in (("A", 2.04, 2.5), ("V", 3.37, 3.83)):
        crossings = []
        for track in result.tracks:
            a, b = track.start_x_mm, track.end_x_mm
            if track.net == net and min(a, b) <= 4 < max(a, b):
                crossings.append(track.start_y_mm + (4 - a) / (b - a)
                                 * (track.end_y_mm - track.start_y_mm))
        assert crossings and all(low < y < high for y in crossings)


def test_three_net_cyclic_obstruction():
    # Three parallel bars span the entire accessible strip. Any remaining
    # bar blocks the vertical route, so all three must move together.
    result, stats = _repair("cycle")
    assert stats["multinet_repair_commits"] == stats["trunk_repair_commits"] == 1
    assert stats["leaf_ripup_commits"] == 0
    assert {t.net for t in result.tracks} == {"V", "A", "B", "C"}


def test_shared_via_trunk():
    result, stats = _repair("shared")
    assert stats["trunk_repair_commits"] == 1
    assert result.vias and all(v.id != "shared" for v in result.vias)


def test_shared_via_rollback():
    _, stats = _repair("rollback")
    assert stats["trunk_repair_rollbacks"] > 0
    assert stats["trunk_repair_commits"] == 0


def test_impossible_channel():
    _, stats = _repair("impossible")
    assert stats["leaf_ripup_commits"] == stats["trunk_repair_commits"] == 0


def test_historical_congestion_trap():
    # Each net must use a different one of the two central slots. Taking
    # both strands the other net, even when failure priority reverses.
    raw = Path(__file__).with_name("m5_history.json").read_text(encoding="utf-8")
    req = RoutingRequestV2.model_validate_json(raw)
    req.placement = PlacementPlanV2.from_board(req.board)
    assert req.negotiation_mode == "full"
    router = RustRoutingEngineV2()
    outputs = {}
    for mode in ("present_only", "off", "full"):
        req.negotiation_mode = mode
        out = router.route(req)
        audit = audit_board_v2(req.board, req.placement, out.result, req.contract)
        assert audit.lexicographic_key()[0] == 0, audit
        stats = out.feedback.search_metrics
        assert (stats["congestion_history_updates"] > 0) == (mode == "full"), stats
        assert (stats["congestion_overused_cells_peak"] > 0) == (mode != "off")
        outputs[mode] = audit.certain_connected_endpoints
        if mode == "full":
            assert out.feedback.converged, out.result
            assert audit.lexicographic_key()[:2] == (0, 0)
    assert max(outputs["off"], outputs["present_only"]) < outputs["full"] == 4
