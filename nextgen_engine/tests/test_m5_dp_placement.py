"""Replay the same typed, single-layer chains as the native router tests."""
import json
from pathlib import Path

import pytest

from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import PlacementPlanV2, RoutingRequestV2, RoutingResultV2
from coopt_v2.router.rust_router import RustRoutingEngineV2, find_rust_router
from _joint_pose import test_joint_pose, test_port_face  # noqa: F401

pytestmark = pytest.mark.skipif(find_rust_router() is None, reason="Rust router not built")


def _chain(case, endpoints):
    data = json.loads(Path(__file__).with_name("m5_chains.json").read_text(encoding="utf8"))
    request = RoutingRequestV2.model_validate(data[case])
    request.placement = PlacementPlanV2.from_board(request.board)

    def audit(result):
        return audit_board_v2(request.board, request.placement, result, request.contract)

    assert audit(RoutingResultV2()).lexicographic_key()[0] == 0
    output = RustRoutingEngineV2().route(request)
    report = audit(output.result)
    assert report.lexicographic_key()[:2] == (0, 0), report
    assert report.certain_connected_endpoints == report.total_endpoints == endpoints
    pair, = report.diff_pair_reports
    # The auditor folds typed stage ordering into flow_chain_pass.
    assert pair.flow_chain_pass
    assert pair.bypass_violations == pair.polarity_crossings == []
    return output.feedback


def test_folded_chain_backtracks():
    metrics = _chain("fold", 8).search_metrics
    assert metrics["dp_backtrack_attempts"] >= metrics["dp_backtrack_commits"] >= 1


def test_interleaved_redundant_lands():
    _chain("lands", 10)
