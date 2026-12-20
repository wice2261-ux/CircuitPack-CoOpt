"""Exercise the compiled router over Protocol v2, including independent writeback audits."""

import json
from pathlib import Path

import pytest

from cpco.eprj3.cli_bridge import LcedaCli
from coopt_v2.adapters import load_board_v2
from coopt_v2.cli import main
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.place_benchmark import build_placement_request
from coopt_v2.eval.slice_benchmark import build_boardc_vertical_slice
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, Contractv2, DiffPairV2Constraint, GeometryRegion, PadV2,
    PlacementPlanV2, RoutingRequestV2, RoutingResultV2, SubprocessEngineV2, TrackV2, ViaV2,
    assert_capabilities_compatible,
)
from coopt_v2.router import ReferenceRoutingEngineV2, RustRoutingEngineV2, resolve_routing_engine
from coopt_v2.router import rust_router

BOARDS = ("BoardA_USB_Power", "BoardB_MCU_Base", "BoardC_IMU_4L")
ROOT = Path(__file__).resolve().parents[2] / "benchmarks/boards"


@pytest.fixture(scope="module")
def router():
    if rust_router.find_rust_router() is None:
        pytest.skip("Build coopt-router-rs with cargo build --release --offline to run integration tests")
    return RustRoutingEngineV2()


def _comp(name, x, y, *nets):
    return ComponentV2(
        id=name, designator=name, x_mm=x, y_mm=y,
        pads=[PadV2(pad_id=str(i), pad_number=str(i), net=net, width_mm=0.4, height_mm=0.4,
                    rel_y_mm=(i - (len(nets) + 1) / 2) * 0.8) for i, net in enumerate(nets, 1)],
    )


def _region(kind, bounds, **kwargs):
    x, y, X, Y = bounds
    return GeometryRegion(region_id=kind, kind=kind, outer_ring_mm=[(x, y), (X, y), (X, Y), (x, Y)], **kwargs)


def _board(*components, regions=(), **kwargs):
    return BoardIRv2(components=list(components), geometry_regions=[
        _region("board_outline", (0, 0, 12, 8)), *regions,
    ], **kwargs)


def test_rust_timeout_is_per_request(monkeypatch):
    engine = RustRoutingEngineV2(__file__)
    board = _board()
    monkeypatch.setattr(engine.transport, "_check_request", lambda *args: None)
    monkeypatch.setattr(engine.transport, "_exchange", lambda *args, timeout: timeout)
    for budget, expected in [(120, 150), (None, 60)]:
        request = RoutingRequestV2(board=board, contract=Contractv2(), time_budget_s=budget,
                                   placement=PlacementPlanV2.from_board(board))
        assert engine.route(request) == expected


def _route(router, board, contract=None, **kwargs):
    request = RoutingRequestV2(board=board, contract=contract or Contractv2(),
                               placement=PlacementPlanV2.from_board(board), **kwargs)
    result = router.route(request).result
    assert result.engine_name == "coopt-router-rs"
    assert {"elapsed_ms", "ripup_passes", "grid_pitch_mm", "routed_nets"} <= result.metrics.keys()
    audit = audit_board_v2(board, request.placement, result, request.contract)
    assert audit.lexicographic_key()[:2] == (0, 0), audit
    assert audit.connected_endpoints == audit.total_endpoints > 0
    return result, audit


def test_resolution_without_binary(monkeypatch, tmp_path):
    monkeypatch.setattr(rust_router, "_TARGET", tmp_path)
    assert isinstance(resolve_routing_engine(), ReferenceRoutingEngineV2)
    with pytest.raises(FileNotFoundError, match="cargo build --release --offline"):
        resolve_routing_engine("rust")
    with pytest.raises(ValueError):
        resolve_routing_engine("typo")


def test_sealed_pad_evidence_and_canonical_signatures(router):
    board = _board(_comp("J", 2, 2, "信号"), _comp("U", 10, 6, "信号"),
                   regions=[_region("keepout", (0.5, 0.5, 4, 4), prohibit_types=["TRACK", "VIA"])])
    request = RoutingRequestV2(board=board, placement=PlacementPlanV2.from_board(board), contract=Contractv2())
    feedback = router.route(request).feedback
    assert feedback.connected_endpoints == 0 and feedback.total_endpoints == 2
    assert set(feedback.unconnected_endpoints) == {"J.1", "U.1"}
    assert any(w.evidence_level == "CAPACITY_CUT_PROOF" and w.assumptions for w in feedback.witnesses)
    for witness in feedback.witnesses:
        canonical = type(witness).model_validate(witness.model_dump(exclude={"signature"}))
        assert witness.signature == canonical.signature


def test_describe_and_resolve(router):
    caps = SubprocessEngineV2([router.binary]).describe()
    assert caps == router.describe()
    assert (caps.engine_name, caps.engine_version, caps.role) == ("coopt-router-rs", "0.2.0", "routing")
    assert caps.supports_local_window and caps.supports_typed_endpoints
    assert set(caps.supports_witness_levels) == {
        "HEURISTIC_CONGESTION", "OBSERVED_GEOM_VIOLATION", "CAPACITY_CUT_PROOF",
    }
    scenario = build_boardc_vertical_slice(ROOT / BOARDS[-1] / f"{BOARDS[-1]}.eprj3")
    assert_capabilities_compatible(caps, scenario.board, scenario.contract)
    assert isinstance(resolve_routing_engine(), RustRoutingEngineV2)
    assert isinstance(resolve_routing_engine("reference"), ReferenceRoutingEngineV2)


def test_keepout_and_foreign_pad(router):
    board = _board(_comp("J", 1, 4, "信号"), _comp("U", 11, 4, "信号"), _comp("X", 3, 4, "OTHER"),
                   regions=[_region("keepout", (5, 3, 7, 5), layer_ids=[12], prohibit_types=["TRACK", "VIA"])])
    result, audit = _route(router, board)
    assert audit.total_track_length_mm > 10
    assert all(t.net == "信号" for t in result.tracks)


def test_coupled_keepout_detour(router):
    board = _board(_comp("J", 1, 4, "P", "N"), _comp("U", 11, 4, "P", "N"),
                   regions=[_region("keepout", (5, 3, 7, 5), prohibit_types=["TRACK", "VIA"])])
    pair = DiffPairV2Constraint(name="D", positive_net="P", negative_net="N", flow_chain=["J", "U"], max_vias=0)
    result, audit = _route(router, board, Contractv2(diff_pairs=[pair]))
    assert not result.vias and audit.diff_pair_reports[0].flow_chain_pass
    assert {track.net for track in result.tracks} == {"P", "N"}


def test_steiner_taps_existing_bus_trunk(router):
    trunk = TrackV2(id="trunk", net="BUS", layer_id=1, start_x_mm=1, start_y_mm=4,
                    end_x_mm=11, end_y_mm=4, width_mm=0.2, locked=True)
    board = _board(_comp("J", 1, 4, "BUS"), _comp("U", 11, 4, "BUS"),
                   _comp("A", 5, 2, "BUS"), _comp("B", 7, 6, "BUS"), tracks=[trunk])
    result, audit = _route(router, board)
    assert trunk in result.tracks
    assert audit.connected_endpoints == 4
    assert audit.total_track_length_mm < 15


@pytest.mark.parametrize("filled", [True, False])
def test_four_layer_plane_fanout(router, filled):
    board = _board(_comp("A", 1, 2, "GND"), _comp("B", 10, 5, "GND"),
                   active_copper_layers=[1, 15, 16, 2], plane_layer_nets={15: "GND"},
                   regions=[_region("copper_zone", (0.5, 0.5, 11.5, 7.5), net="GND", layer_ids=[15],
                                    is_filled=filled)])
    result, _ = _route(router, board)
    assert len(result.vias) == 2 and all(via.net == "GND" for via in result.vias)
    if not filled:
        assert any(t.layer_id == 15 for t in result.tracks)


def test_local_window_preserves_frozen_copper(router):
    prior = TrackV2(id="crossing", net="SIG", layer_id=1, start_x_mm=1, start_y_mm=2,
                    end_x_mm=5, end_y_mm=2, width_mm=0.2)
    via = ViaV2(id="outside", net="SIG", x_mm=1, y_mm=2, diameter_mm=0.6, drill_mm=0.3)
    frozen = prior.model_copy(update=dict(net="OTHER", id="other", start_y_mm=3, end_y_mm=3))
    board = _board(_comp("A", 1, 2, "SIG"), _comp("B", 9, 2, "SIG"))
    # The frozen via is intentionally centred on the SMD land.
    board.components[0].pads[0].allow_via_in_pad = True
    result, _ = _route(router, board, target_nets=["SIG"], local_window=BBox2D.from_bounds((3, 1, 10, 4)),
                       previous_routing=RoutingResultV2(tracks=[prior, frozen], vias=[via]))
    assert prior in result.tracks and frozen in result.tracks and via in result.vias
    assert all(min(t.start_x_mm, t.end_x_mm) >= 3 for t in result.tracks if t not in (frozen, prior))


@pytest.mark.parametrize("name,command", [(name, "run") for name in BOARDS] + [(BOARDS[-1], "slice-benchmark")])
def test_cli_board_round_trip(router, name, command, capsys, tmp_path):
    if not LcedaCli().executable:
        pytest.skip("lceda-pro required for format validation")
    project = ROOT / name / f"{name}.eprj3"
    args = [command, str(project), "--placer", "cpsat", "--router", "rust", "--out-dir", str(tmp_path),
            "--validate", "--json"]
    if command == "slice-benchmark":
        args.append("--perturbed")
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["validation"]["error"] == 0
    assert report["router"] == "coopt-router-rs"
    output = load_board_v2(report["written_pcb"])
    if command == "run":
        assert json.loads((tmp_path / "coopt_v2_report.json").read_text(encoding="utf-8")) == report
        request = build_placement_request(project)
        audit = audit_board_v2(output, contract=request.contract, baseline_board=request.board,
                               rigid_edge_unlocks=report["rigid_edge_unlocks"])
        assert audit.model_dump(mode="json") == report["audit"]
        row = report
    else:
        scenario = build_boardc_vertical_slice(project, perturbed=True)
        audit = audit_board_v2(output, baseline_board=scenario.board, contract=scenario.contract,
                               target_nets=scenario.target_nets, target_endpoints=scenario.target_endpoints)
        row = report["arms"][report["winner"]]
        assert row["total_endpoints"] == 42
    assert audit.pin_net_invariant and audit.lexicographic_key()[0] == row["tier0"] == 0
    assert 0 < audit.connected_endpoints == row["connected_endpoints"]
    assert audit.total_endpoints == row["total_endpoints"]
    assert all(pair.via_pass for pair in audit.diff_pair_reports)

