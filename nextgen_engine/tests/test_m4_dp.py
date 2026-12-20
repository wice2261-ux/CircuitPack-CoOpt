"""Replay differential link exits through the actual Rust protocol driver."""

import pytest

from coopt_v2.adapters import resolve_contract_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.protocol import GeometryRegion, TrackV2
from coopt_v2.router.rust_router import RustRoutingEngineV2, find_rust_router
from test_m2_p0d_diff import connector_request

pytestmark = pytest.mark.skipif(find_rust_router() is None, reason="Rust router not built")


def _request():
    request = connector_request()
    pair = request.contract.diff_pairs[0]
    pair.max_vias = 0
    # Remove redundant boundary lands to isolate each typed link.
    pair.endpoint_refs.clear()
    request.board.components[0].pads = request.board.components[0].pads[:2]
    request.time_budget_s = 4
    return request


def _failure(request, reason, kind, index):
    feedback = RustRoutingEngineV2().route(request).feedback
    rows = [r for r in feedback.diff_pair_diagnostics if r["failure_reason"] == reason]
    assert rows, feedback.diff_pair_diagnostics
    row = rows[0]
    assert row["pair_id"] == "link" and row["nets"] == ["P", "N"]
    assert (row["link_kind"], row["link_index"]) == (kind, index)
    assert row["outcome"] in {"failed", "skipped"}
    assert row["elapsed_ms"] >= 0 and row["deadline_remaining_ms"] >= 0
    assert isinstance(row["rejected_transition_counts"], dict)
    assert isinstance(row["top_blockers"], list)
    assert {"template_id", "launch_pad_ids", "expanded_nodes", "via_budget_before",
            "via_budget_after", "topology_rejection_reason"} <= row.keys()
    failures = [f for f in feedback.route_failures if f.get("failure_reason") == reason]
    assert {f["net"] for f in failures} == {"P", "N"}
    expected = {
        "node_limit": "budget_exhausted",
        "deadline": "budget_exhausted",
        "ambiguous_intent": "unverified",
    }.get(reason, "candidate_truncated")
    assert all(f["solve_status"] == expected
               and f.get("evidence_level") != "CAPACITY_CUT_PROOF" for f in failures)
    return row


def test_isolated_budget_and_atomic_commit():
    output = RustRoutingEngineV2().route(_request())
    assert 3000 < output.result.metrics["dp_budget_ms"] <= 4000
    assert 0 < output.result.metrics["dp_elapsed_ms"] <= 4000
    assert any(r["link_kind"] == "transaction_commit" and r["outcome"] == "committed"
               for r in output.feedback.diff_pair_diagnostics)


def test_no_launch():
    request = _request()
    request.board.geometry_regions.append(GeometryRegion(
        region_id="blocked", kind="keepout", prohibit_types=["TRACK", "VIA"],
        outer_ring_mm=[(1, 2), (3, 2), (3, 4), (1, 4)]))
    row = _failure(request, "no_legal_launch", "paired", 0)
    assert row["expanded_nodes"] == 0 and row["rejected_transition_counts"]["launch"] > 0


@pytest.mark.parametrize("stage,reason,kind", [
    (1, "intermediate_bridge_failure", "middle_bridge"),
    (2, "via_budget_exhausted", "paired"),
])
def test_disjoint_link_layers(stage, reason, kind):
    request = _request()
    for pad in request.board.components[stage].pads[-2:]:
        pad.layer_id = 2
    row = _failure(request, reason, kind, stage)
    assert row["via_budget_before"] == row["via_budget_after"] == [0, 0]
    assert row["rejected_transition_counts"]["via_budget"]


def test_deadline():
    request = _request()
    request.time_budget_s = 1e-9
    assert _failure(request, "deadline", "intent_resolve", 0)["deadline_remaining_ms"] == 0


def test_node_limit():
    request = _request()
    request.contract.diff_pairs[0].max_vias = 4
    request.board.geometry_regions.append(GeometryRegion(
        region_id="wall", kind="keepout", prohibit_types=["TRACK", "VIA"],
        outer_ring_mm=[(8, 0), (9, 0), (9, 8), (8, 8)]))
    row = _failure(request, "node_limit", "paired", 2)
    # Single-lane fallback searches contribute to total work after the pair cap.
    assert row["paired_expanded_nodes"] == 20000
    assert row["expanded_nodes"] >= row["paired_expanded_nodes"]


def test_topology_bypass():
    request = _request()
    request.board.tracks.append(TrackV2(id="fixed", net="P", layer_id=1, locked=True,
                                        start_x_mm=2, start_y_mm=2.8, end_x_mm=12,
                                        end_y_mm=3.6, width_mm=0.15))
    row = _failure(request, "topology_bypass_rejected", "topology_audit", 0)
    assert row["topology_rejection_reason"] == row["failure_reason"]


def test_ambiguous_interior_permits_connectivity_without_topology_credit():
    request = connector_request()
    pair = request.contract.diff_pairs[0]
    pair.flow_chain = [c.designator for c in request.board.components]
    pair.stages.clear()
    pair.endpoint_refs.clear()
    request.contract, warnings = resolve_contract_v2(request.board, request.contract)
    pair = request.contract.diff_pairs[0]
    assert pair.intent_status == "ambiguous" and warnings
    assert {e.pad_number for e in pair.endpoint_refs if e.role == "generic"} == {"P1", "N2"}
    _failure(request, "ambiguous_intent", "intent_resolve", 0)
    output = RustRoutingEngineV2().route(request)
    audit = audit_board_v2(request.board, request.placement, output.result, request.contract)
    assert audit.certain_connected_endpoints > 0
    assert not audit.diff_pair_reports[0].flow_chain_pass
