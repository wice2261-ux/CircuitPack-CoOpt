"""P0-C protocol and physical checks. Rust unit tests also inspect private label and transaction state."""

import hashlib
import os
from pathlib import Path

import pytest

from coopt_v2.adapters import load_board_v2, writeback_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.place_benchmark import build_placement_request
from coopt_v2.placer.alignment import apply_tex_box_glue_alignment
from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2
from coopt_v2.planner.placement import PlacementScorer
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, Feedbackv2, GeometryRegion, NetClassV2, PadV2, PlacementPlanV2,
    RoutingRequestV2, TrackV2, ViaV2,
)
from coopt_v2.router import RustRoutingEngineV2, rust_router

BOARDS = ("BoardA_USB_Power", "BoardB_MCU_Base", "BoardC_IMU_4L")
COUNTERS = {"expanded_nodes", "peak_labels", "anchor_count", "escape_commits", "escape_rollbacks"}


@pytest.fixture(scope="module")
def router():
    if not rust_router.find_rust_router():
        pytest.skip("Build the Rust router with cargo build --release --offline")
    return RustRoutingEngineV2()


def _component(key, x, y, **kwargs):
    pad = PadV2(pad_number="p", pad_id=key, net="link", **kwargs)
    return ComponentV2(id=key, designator=key, x_mm=x, y_mm=y, pads=[pad])


def _rectangle(key, x0, y0, x1, y1, kind="keepout", **kwargs):
    return GeometryRegion(region_id=key, kind=kind, outer_ring_mm=[
        (x0, y0), (x1, y0), (x1, y1), (x0, y1),
    ], **kwargs)


def _request(*components, regions=(), tracks=(), vias=(), **kwargs):
    board = BoardIRv2(components=list(components), tracks=list(tracks), vias=list(vias), geometry_regions=[
        _rectangle("outline", 0, 0, 12, 8, "board_outline"), *regions,
    ])
    return RoutingRequestV2(board=board, placement=PlacementPlanV2.from_board(board),
                            contract=Contractv2(), **kwargs)


def _audit(request, result):
    audit = audit_board_v2(request.board, request.placement, result, request.contract)
    assert audit.lexicographic_key()[0] == 0, audit
    assert not audit.drill_clearance_violations and not audit.via_in_pad_violations
    assert not audit.preserved_feature_violations
    return audit


def test_legacy_and_extended_feedback_roundtrip():
    old = Feedbackv2.model_validate({"iteration": 3})
    assert old.route_failures == [] and old.search_metrics == {}
    assert old.failure_counts_by_code == {} and old.budget_escalations == 0
    failure = dict(code="NoGridSeed", net="link", solve_status="search_exhausted", min_margin_mm=-0.02,
                   top_blockers=[dict(object_id="wall", net="foreign", gap_mm=0.02, layer_id=1)])
    current = Feedbackv2(route_failures=[failure], search_metrics=dict.fromkeys(COUNTERS, 0))
    assert Feedbackv2.model_validate_json(current.model_dump_json()) == current
    assert current.route_failures == [failure] and not current.witnesses


@pytest.mark.parametrize("code", [
    "NodeLimit", "LabelTruncated", "AnchorLimit", "ReservationConflict", "Deadline", "UnknownRule",
])
def test_i8_search_evidence_is_never_a_proof(code):
    for forged in (dict(solve_status="infeasible_proven"),
                   dict(solve_status="search_exhausted", evidence_level="CAPACITY_CUT_PROOF")):
        with pytest.raises(ValueError, match="failed search"):
            Feedbackv2(route_failures=[dict(code=code, **forged)])


def test_i8_deadline_on_open_board(router):
    request = _request(_component("a", 1, 2, width_mm=0.4, height_mm=0.4),
                       _component("b", 11, 6, width_mm=0.4, height_mm=0.4), time_budget_s=1e-9)
    feedback = router.route(request).feedback
    assert feedback.solve_status == "budget_exhausted"
    assert feedback.failure_counts_by_code["Deadline"] == sum(
        f["code"] == "Deadline" for f in feedback.route_failures
    )
    assert feedback.budget_escalations == 0
    assert any(f["code"] == "Deadline" and f["solve_status"] == "budget_exhausted"
               for f in feedback.route_failures)
    assert all(w.evidence_level != "CAPACITY_CUT_PROOF" for w in feedback.witnesses)
    assert COUNTERS <= feedback.search_metrics.keys()


@pytest.mark.parametrize("shape", ["RECT", "ROUNDRECT", "OVAL", "CIRCLE", "POLY"])
def test_contact_away_from_excluded_centre(router, shape):
    outline = [(-1, -0.4), (1, -0.4), (0.9, 0.4), (-1, 0.4)] if shape == "POLY" else []
    request = _request(
        _component("land", 2, 4, shape=shape, width_mm=2, height_mm=2 if shape == "CIRCLE" else 0.8,
                   custom_outline_mm=outline, corner_radius_mm=0.2 if shape == "ROUNDRECT" else 0),
        _component("far", 10, 4, width_mm=0.4, height_mm=0.4),
        regions=[_rectangle("cap", 1.8, 3.8, 2.2, 4.2, prohibit_types=["TRACK", "VIA"])],
    )
    result = router.route(request).result
    assert _audit(request, result).certain_connected_endpoints == 2
    assert result.tracks
    for track in result.tracks:
        for field in ("start_x_mm", "start_y_mm", "end_x_mm", "end_y_mm"):
            setattr(track, field, round(getattr(track, field), 3))
    assert _audit(request, result).certain_connected_endpoints == 2


@pytest.mark.parametrize("independent", [False, True])
def test_f09_two_plane_escapes_share_one_new_drill(router, independent):
    request = _request(
        _component("a", 3, 4, width_mm=0.4, height_mm=0.4),
        _component("b", 4, 4, width_mm=0.4, height_mm=0.4),
    )
    request.board.active_copper_layers = [1, 7, 8, 2]
    request.board.plane_layer_nets = {7: "link"}
    request.contract.net_classes = [
        NetClassV2(name="fanout", nets=["link"], width_mm=0.2, clearance_mm=0.15,
                   independent_branches=independent)
    ]
    output = router.route(request)
    assert output.feedback.search_metrics["escape_commits"] >= 2
    assert len(output.result.vias) == (2 if independent else 1)
    assert _audit(request, output.result).certain_connected_endpoints == 2


def test_f22_existing_through_via_and_trunk_are_reused(router):
    via = ViaV2(id="junction", net="link", x_mm=3, y_mm=4, diameter_mm=0.6, drill_mm=0.3, locked=True)
    trunk = TrackV2(id="trunk", net="link", layer_id=2, width_mm=0.2, start_x_mm=3, start_y_mm=4,
                    end_x_mm=10, end_y_mm=4, locked=True)
    request = _request(
        _component("near-a", 3, 3, width_mm=0.4, height_mm=0.4),
        _component("near-b", 3, 5, width_mm=0.4, height_mm=0.4),
        _component("far", 10, 4, width_mm=0.4, height_mm=0.4, layer_id=2),
        tracks=[trunk], vias=[via],
    )
    request.board.plane_layer_nets = {trunk.layer_id: trunk.net}
    output = router.route(request)
    assert output.feedback.search_metrics["escape_commits"] >= 2
    result = output.result
    assert result.vias == [via] and trunk in result.tracks
    assert _audit(request, result).certain_connected_endpoints == 3


@pytest.mark.parametrize("extra", [0.006, -0.006])
def test_f21_off_grid_channel_and_clearance_control(router, extra):
    # Two 0.2 mm traces, a 0.2 mm route, and 0.15 mm clearance on each side.
    # Only the gap between the traces fits a legal track in the keep-in.
    y = 4.037
    walls = [
        TrackV2(id=f"wall{i}", layer_id=1, net=f"guard{i}", width_mm=0.2, locked=True,
                start_x_mm=5.3, end_x_mm=6.7, start_y_mm=h, end_y_mm=h)
        for i, h in enumerate((y - (0.7 + extra) / 2, y + (0.7 + extra) / 2))
    ]
    request = _request(
        _component("left", 4.3, 3.87, width_mm=0.25, height_mm=0.25),
        _component("right", 7.7, 4.21, width_mm=0.25, height_mm=0.25),
        regions=[_rectangle("window", 4, y - 0.5, 8, y + 0.5, "route_keepin"),
                 _rectangle("back", 0, 0, 12, 8, layer_ids=[2], prohibit_types=["TRACK", "VIA"])],
        tracks=walls, target_nets=["link"],
    )
    output = router.route(request)
    audit = _audit(request, output.result)
    feedback = output.feedback
    if extra < 0:
        assert audit.certain_connected_endpoints == 0
        assert feedback.route_failures
        assert all(w.evidence_level != "CAPACITY_CUT_PROOF" for w in feedback.witnesses)
        assert any(f["min_margin_mm"] < 0 and b["object_id"] in {"wall0", "wall1"}
                   and b["net"] in {"guard0", "guard1"} and b["gap_mm"] > 0
                   for f in feedback.route_failures for b in f["top_blockers"])
        return
    assert feedback.search_metrics["anchor_count"] > 0
    assert audit.certain_connected_endpoints == 2
    assert not output.result.vias
    for t in output.result.tracks:
        if t.net == "link":
            dx, dy = abs(t.end_x_mm - t.start_x_mm), abs(t.end_y_mm - t.start_y_mm)
            assert min(dx, dy, abs(dx - dy)) < 1e-7
            t.start_x_mm, t.start_y_mm = round(t.start_x_mm, 3), round(t.start_y_mm, 3)
            t.end_x_mm, t.end_y_mm = round(t.end_x_mm, 3), round(t.end_y_mm, 3)
    assert _audit(request, output.result).certain_connected_endpoints == 2


@pytest.mark.parametrize("name", BOARDS)
def test_real_board_single_pass_comparison(router, name, tmp_path, record_property):
    """Use one placement for both runs. Set COOPT_P0B_ROUTER to compare a saved P0-B binary."""
    source, = (Path(__file__).resolve().parents[2] / "benchmarks/boards" / name / "pcb").glob("*.epcb2")
    placement = build_placement_request(source, mode="optimize")
    board, contract = placement.board, placement.contract
    solved = CPSATPlacementEngineV2().place(placement)
    plan = apply_tex_box_glue_alignment(board, solved, contract, scorer=PlacementScorer(placement))
    request = RoutingRequestV2(board=board, placement=plan, contract=contract, time_budget_s=9)
    previous = os.environ.get("COOPT_P0B_ROUTER")
    # Reuse the pre-build executable only in the workspace where it was
    # captured. Never run an arbitrary binary dropped into work_temp.
    saved = Path(__file__).resolve().parents[1] / "work_temp/p0c-comparison/p0b.exe"
    if not previous and saved.is_file() and hashlib.sha256(saved.read_bytes()).hexdigest() == (
        "d23d58ee4690e02a265457ac2b629c755a838a758a7c1458869ec03d85a84451"
    ):
        previous = saved
    if previous:
        baseline = RustRoutingEngineV2(previous).route(request).result
        before = _audit(request, baseline)
        record_property("p0b_elapsed_ms", baseline.metrics["elapsed_ms"])
    else:
        before = _audit(request, None)
    output = router.route(request)
    after = _audit(request, output.result)
    assert after.total_endpoints == before.total_endpoints > 0
    assert after.certain_connected_endpoints > 0
    assert COUNTERS <= output.feedback.search_metrics.keys()
    assert all(value >= 0 for value in output.feedback.search_metrics.values())
    assert 0 < output.result.metrics["elapsed_ms"] < 1000 * (request.time_budget_s + 1)
    record_property("baseline", "p0b" if previous else "retained_features")
    record_property("before_ratio", before.endpoint_connectivity_ratio)
    record_property("p0c_ratio", after.endpoint_connectivity_ratio)
    record_property("delta_ratio", after.endpoint_connectivity_ratio - before.endpoint_connectivity_ratio)
    record_property("p0c_elapsed_ms", output.result.metrics["elapsed_ms"])
    if previous:
        record_property("delta_ms", output.result.metrics["elapsed_ms"] - baseline.metrics["elapsed_ms"])
    serialized = tmp_path / "routed.epcb2"
    writeback_v2(source, plan, output.result, serialized, clear_unlocked_fills=True)
    reloaded = audit_board_v2(load_board_v2(serialized), contract=contract, baseline_board=board)
    assert reloaded.lexicographic_key()[0] == 0
    assert reloaded.semantic_digest() == after.semantic_digest()
