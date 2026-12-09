"""Exercise the example engines through their public SPI entry points."""

import json
import math
import sys
from pathlib import Path

import pytest

from cpco.cli import main
from cpco.engines.geometry import bbox_intersects, component_world_bbox, segment_intersects_bbox
from cpco.ir import (
    BBox2D, BoardIR, ComponentInstance, ConstraintContract, DecouplingConstraint,
    KeepoutZone, LayerPolicyConstraint, ModuleGroupConstraint, PadInstance, SpatialLockConstraint, TrackSegment,
)
from cpco.spi import (
    CongestionHotspot, DiffPairViolation, IdentityPlacementEngine, PlacementRequest, RoutingFeedback,
    RoutingRequest, load_placement_engine, load_routing_engine,
)


PLACER = "plugins_examples.python_spread_placer:SpreadPlacementEngine"
ROUTER = Path(__file__).resolve().parents[1] / "plugins_examples" / "cli_json_router.py"


def _box(x0, y0, x1, y1):
    return BBox2D(min_x_mm=x0, min_y_mm=y0, max_x_mm=x1, max_y_mm=y1)


def _part(ref, x, y, *, pads=None, **kwargs):
    return ComponentInstance(id=ref.lower(), designator=ref, x_mm=x, y_mm=y, pads=pads or [], **kwargs)


def test_spread_placer_uses_stronger_feedback_and_preserves_fixed_poses():
    board = BoardIR(project_name="test", board_outline_bbox=_box(0, 0, 40, 30), components=[
        _part("U1", 5, 5, locked=True, layer="BOTTOM", layer_id=2, angle_deg=90),
        _part("U2", 5, 12, layer="BOTTOM", layer_id=2, angle_deg=90),
        _part("U3", 10, 10),
        _part("C1", 15, 10),
        _part("J1", 20, 10, layer="BOTTOM", layer_id=2),
        _part("R1", 30, 15),
    ])
    contract = ConstraintContract(
        layer_policy=LayerPolicyConstraint(policy="top_only", locked_layers={"R1": "BOTTOM"}),
        spatial_locks=[
            SpatialLockConstraint(comp_ref="U2", lock_type="fixed"),
            SpatialLockConstraint(comp_ref="J1", lock_type="board_edge", edge="BOTTOM"),
        ],
        module_groups=[ModuleGroupConstraint(
            pack_id="rigid", members=["U3", "C1"], allow_edge_fallback_elastic=False,
        )],
    )
    hotspot = CongestionHotspot(
        bbox=_box(9, 8, 16, 11), blocking_components=["U1", "U2", "U3", "C1"],
        push_vectors_mm={"U1": (1, 0), "U2": (1, 0), "U3": (2, 0), "C1": (2, 0)},
    )
    feedback = RoutingFeedback(
        congestion_hotspots=[hotspot],
        diff_pair_violations=[DiffPairViolation(
            pair_name="USB", issue="polarity_crossed_near_pads", components=["C1"], suggested_action="rotate_180",
        )],
    )
    plan = load_placement_engine(PLACER).place(PlacementRequest(
        board=board, contract=contract, feedback=feedback, iteration=1,
    ))
    assert plan.engine_name == "example-spread-placer"
    poses = {pose.designator: pose for pose in plan.poses}
    assert (poses["U1"].x_mm, poses["U1"].layer, poses["U1"].angle_deg) == (5, "BOTTOM", 90)
    assert (poses["U2"].x_mm, poses["U2"].layer, poses["U2"].angle_deg) == (5, "BOTTOM", 90)
    assert poses["U3"].x_mm == pytest.approx(12.5)
    assert poses["C1"].x_mm == pytest.approx(17.5)
    assert poses["C1"].angle_deg == poses["U3"].angle_deg == 0
    assert poses["J1"].layer == "TOP"
    assert component_world_bbox(board.components[4], poses["J1"]).min_y_mm == pytest.approx(0.5)
    assert poses["R1"].layer == "BOTTOM"
    assert plan.score_breakdown["overlaps"] == 0


def test_spread_placer_legalizes_keepout_and_leaves_wider_courtyard_clearance():
    board = BoardIR(project_name="test", board_outline_bbox=_box(0, 0, 35, 30), components=[
        _part("U1", 10, 10, locked=True),
        _part("U2", 10, 10),
        _part("U3", 20, 12),
        _part("U4", 25, 19),
    ], keepouts=[KeepoutZone(id="component-keepout", bbox=_box(19, 11, 21, 13))])
    forbid = _box(24, 18, 26, 20)
    plan = load_placement_engine(PLACER).place(PlacementRequest(
        board=board,
        contract=ConstraintContract(spatial_locks=[
            SpatialLockConstraint(comp_ref="U4", lock_type="forbid_zone", zone_bbox=forbid),
        ]),
    ))
    boxes = {part.designator: component_world_bbox(part, pose) for part, pose in zip(board.components, plan.poses)}
    assert not bbox_intersects(boxes["U1"], boxes["U2"], 0.54)
    assert not bbox_intersects(boxes["U3"], board.keepouts[0].bbox)
    assert not bbox_intersects(boxes["U4"], forbid)
    assert plan.score == 100


def test_spread_placer_pulls_toward_actual_target_pad():
    net = "PWR"
    board = BoardIR(project_name="test", components=[
        _part("U1", 8, 5, locked=True, pads=[PadInstance(pad_number="2", net=net, rel_x_mm=2)]),
        _part("C1", 5, 15, pads=[PadInstance(pad_number="1", net=net, rel_y_mm=-2)]),
    ])
    plan = load_placement_engine(PLACER).place(PlacementRequest(
        board=board, contract=ConstraintContract(decoupling=[
            DecouplingConstraint(cap_ref="C1", target_ic="U1", target_pin="2", power_net=net, max_dist_mm=4),
        ]),
    ))
    cap = next(pose for pose in plan.poses if pose.designator == "C1")
    # Matching pads start at (5, 13) and (10, 5). A 70% step is (3.5, -5.6).
    assert (cap.x_mm, cap.y_mm) == pytest.approx((8.5, 9.4))


def _route_request(*, copper_layers=2, keepouts=(), target=(14, 12)):
    board = BoardIR(
        project_name="HV", board_outline_bbox=_box(0, 0, 25, 25), copper_layer_count=copper_layers,
        keepouts=list(keepouts), components=[
            _part("C1", 3, 4, pads=[PadInstance(pad_number="1", net="PWR")]),
            _part("U1", *target, pads=[PadInstance(pad_number="2", net="PWR")]),
        ],
    )
    contract = ConstraintContract(decoupling=[
        DecouplingConstraint(cap_ref="c1", target_ic="U1", target_pin="2", power_net="PWR", max_dist_mm=16),
    ])
    plan = IdentityPlacementEngine().place(PlacementRequest(board=board, contract=contract))
    return RoutingRequest(board=board, contract=contract, placement=plan, iteration=2)


def _route(request, *, file_io=False):
    command = f'cmd:"{Path(sys.executable).as_posix()}" -S "{ROUTER.as_posix()}"'
    if file_io:
        command += " --input {input} --output {output}"
    return load_routing_engine(command).route(request)


@pytest.mark.parametrize("file_io", [False, True])
def test_cli_router_joins_orthogonal_layers_and_surface_pads(file_io):
    output = _route(_route_request(), file_io=file_io)
    tracks, vias = output.result.tracks, output.result.vias
    assert output.result.engine_name == "example-hv-cli-router"
    assert output.feedback.iteration == 2
    assert output.feedback.routed_ratio == 1
    assert not output.feedback.unrouted_nets
    assert len(tracks) == len(vias) == 2
    assert {track.layer_id for track in tracks} == {1, 2}
    horizontal, vertical = sorted(tracks, key=lambda track: track.layer_id)
    assert horizontal.start_y_mm == horizontal.end_y_mm
    assert vertical.start_x_mm == vertical.end_x_mm
    h_points = {(horizontal.start_x_mm, horizontal.start_y_mm), (horizontal.end_x_mm, horizontal.end_y_mm)}
    v_points = {(vertical.start_x_mm, vertical.start_y_mm), (vertical.end_x_mm, vertical.end_y_mm)}
    via_points = {(via.x_mm, via.y_mm) for via in vias}
    assert h_points | v_points == via_points | {(3, 4), (14, 12)}
    assert h_points & v_points <= via_points
    assert v_points & {(3, 4), (14, 12)} <= via_points
    assert output.result.metrics["total_track_length_mm"] == pytest.approx(19)
    detour, = output.feedback.decoupling_detours
    assert (detour.cap_ref, detour.target, detour.routed_len_mm, detour.limit_mm) == ("c1", "U1", 19, 16)
    assert not output.feedback.converged


def test_cli_router_reports_real_keepout_detour_and_blocked_net():
    keepout = KeepoutZone(id="middle", bbox=_box(7, 1, 10, 8), prohibit_types=["TRACK", "VIA"])
    request = _route_request(copper_layers=1, keepouts=[keepout], target=(14, 4))
    output = _route(request)
    assert output.feedback.routed_ratio == 1
    tracks = output.result.tracks
    assert tracks and not output.result.vias
    for track in tracks:
        assert track.layer_id == 1
        assert not segment_intersects_bbox(
            (track.start_x_mm, track.start_y_mm), (track.end_x_mm, track.end_y_mm),
            keepout.bbox, track.width_mm / 2,
        )
    actual = sum(math.hypot(t.end_x_mm - t.start_x_mm, t.end_y_mm - t.start_y_mm) for t in tracks)
    # The shorter path skirts y=1, so before any copper clearance it is 11 + 2*3 mm.
    assert actual > 17
    assert output.feedback.decoupling_detours[0].routed_len_mm == pytest.approx(actual)

    barrier = keepout.model_copy(update={"bbox": _box(7, 0, 10, 25)})
    blocked = _route(_route_request(copper_layers=1, keepouts=[barrier]))
    assert blocked.feedback.unrouted_nets == ["PWR"]
    assert blocked.feedback.routed_ratio == 0
    assert blocked.feedback.congestion_hotspots
    assert not blocked.result.tracks
    assert not blocked.feedback.converged


def test_cli_router_honors_placement_layer_reversal():
    request = _route_request(target=(14, 4))
    request.placement.poses[0].layer = "BOTTOM"
    output = _route(request)
    track, = output.result.tracks
    via, = output.result.vias
    assert track.layer_id == 1
    assert (via.x_mm, via.y_mm) == (3, 4)
    assert output.feedback.routed_ratio == 1


def test_cli_router_counts_locked_copper_and_measures_actual_path():
    request = _route_request(copper_layers=1, target=(14, 4))
    points = [(3, 4), (3, 8), (14, 8), (14, 4)]
    request.board.tracks = [TrackSegment(
        id=f"locked{i}", net="PWR", layer_id=1, width_mm=0.2, locked=True,
        start_x_mm=a[0], start_y_mm=a[1], end_x_mm=b[0], end_y_mm=b[1],
    ) for i, (a, b) in enumerate(zip(points, points[1:]))]
    output = _route(request)
    assert output.result.tracks == request.board.tracks
    assert output.feedback.routed_ratio == 1
    assert output.feedback.decoupling_detours[0].routed_len_mm == 19


@pytest.fixture
def project(tmp_path):
    project = tmp_path / "Demo.eprj3"
    project.write_text('{"name":"Demo","format":"folder"}', encoding="utf-8")
    pcb = tmp_path / "pcb" / "Test.epcb2"
    pcb.parent.mkdir()
    pcb.write_text('{"type":"DOCHEAD","ticket":1}||{"docType":"PCB"}|', encoding="utf-8")
    return project


def test_benchmark_runs_real_engines_and_writes_comparison_and_run_artifacts(project, tmp_path):
    from cpco.benchmark import run_benchmark

    output = tmp_path / "benchmark"
    report = run_benchmark(project, out_dir=output, max_iterations=1)
    assert {entry.label for entry in report.entries} == {"identity-baseline", "builtin-mvp"}
    winner = max(report.entries, key=lambda entry: (
        entry.best_score, -entry.hard_violation_count, entry.routed_ratio, -entry.total_elapsed_ms,
    ))
    assert report.winner_label == winner.label
    for entry in report.entries:
        assert Path(entry.writeback_pcb_path).is_file()
        assert Path(entry.report_html_path).is_file()
        assert Path(entry.history_json_path).is_file()
        assert entry.score_delta == pytest.approx(entry.best_score - entry.baseline_score)
    assert json.loads((output / "benchmark_results.json").read_text(encoding="utf-8")) == report.model_dump()
    markdown = (output / "BENCHMARK_SUMMARY.md").read_text(encoding="utf-8")
    assert "布通率" in markdown and winner.label in markdown
    assert (output / "benchmark.html").is_file()


@pytest.mark.parametrize("labels", [("",), ("repeat", "repeat")])
def test_benchmark_rejects_empty_or_duplicate_labels(project, labels):
    from cpco.benchmark import EngineCandidate, run_benchmark

    candidates = [EngineCandidate(label=label, placement_engine="identity", routing_engine="builtin")
                  for label in labels]
    with pytest.raises(ValueError):
        run_benchmark(project, candidates)


def test_benchmark_cli_applies_custom_candidate_and_no_html(project, tmp_path, capsys):
    output = tmp_path / "benchmark"
    assert main([
        "benchmark", str(project), "--candidate", f"spread|{PLACER}|builtin",
        "--iterations", "1", "--out-dir", str(output), "--no-html", "--json",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["winner_label"] == "spread"
    assert result["entries"][0]["placement_engine_name"] == "example-spread-placer"
    assert result["benchmark_html_path"] is None
    assert not (output / "benchmark.html").exists()
