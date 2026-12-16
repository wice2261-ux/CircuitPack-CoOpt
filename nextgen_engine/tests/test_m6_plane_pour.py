"""M6.1 synthetic island, router integration, and native save gate checks."""

from pathlib import Path

import pytest
from shapely.geometry import box

from coopt_v2.adapters.repour import can_native_repour, rebuild_pours_headless
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.pour import eligible_plane_pours, realize_pours_conservative
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, GeometryRegion, LayerOperationPolicyV2, LayerSpecV2,
    PadV2, PlacementPlanV2, RoutingRequestV2, ViaV2,
)
from coopt_v2.router import RustRoutingEngineV2, rust_router

PREVIEW = "conservative_preview"


def region(name, kind, bounds, **kwargs):
    return GeometryRegion(region_id=name, kind=kind, outer_ring_mm=list(box(*bounds).exterior.coords), **kwargs)


def plane(net="reference", layer=31, *, split=False, through=False):
    layers = [1, layer, layer + 1, 2]
    regions = [
        region("outline", "board_outline", (0, 0, 16, 8)),
        region("zone", "copper_zone", (0.5, 0.5, 15.5, 7.5), net=net, layer_ids=[layer],
               feature_role="pour_intent", is_filled=False),
    ]
    if split:
        regions.append(region("wall", "keepout", (7.9, 0, 8.1, 8), layer_ids=[layer], prohibit_types=["COPPER"]))
    return BoardIRv2(
        active_copper_layers=layers, geometry_regions=regions,
        layer_stack=[LayerSpecV2(layer_id=k, z_index=i, native_layer_type="SIGNAL", side=side)
                     for i, (k, side) in enumerate(zip(layers, ["OUTER_TOP", "INNER", "INNER", "OUTER_BOTTOM"]))],
        layer_operation_policies=[LayerOperationPolicyV2(layer_id=layer, route_track="forbid")],
        components=[ComponentV2(id=name, designator=name, x_mm=x, y_mm=4, pads=[
            PadV2(pad_number="p", pad_id=name, net=net, width_mm=0.7, height_mm=0.7,
                  is_through_hole=through, hole_mm=0.25 if through else 0),
        ]) for name, x in (("a", 2), ("b", 14))],
    )


def route(board):
    if not rust_router.find_rust_router():
        pytest.skip("Build Rust router first")
    output = RustRoutingEngineV2().route(RoutingRequestV2(
        board=board, placement=PlacementPlanV2.from_board(board), contract=Contractv2(),
        pour_realization_mode=PREVIEW,
    ))
    metrics = output.feedback.search_metrics
    assert metrics["plane_fanout_vias"] > 0
    audit = audit_board_v2(board, routing=output.result, pour_realization_mode=PREVIEW)
    assert audit.lexicographic_key()[0] == 0, audit
    assert audit.certain_connected_endpoints == audit.total_endpoints == 2
    return output.result, metrics


def test_plane_fanout_metamorphic():
    a, _ = route(plane())
    b, _ = route(plane("renamed", 71))
    assert [(v.x_mm, v.y_mm) for v in a.vias] == [(v.x_mm, v.y_mm) for v in b.vias]
    assert [(t.start_x_mm, t.start_y_mm, t.end_x_mm, t.end_y_mm) for t in a.tracks] == [
        (t.start_x_mm, t.start_y_mm, t.end_x_mm, t.end_y_mm) for t in b.tracks
    ]


def test_split_requires_explicit_bridge():
    board = plane(split=True)
    result, metrics = route(board)
    assert metrics["plane_splits_detected"] > 0
    local = [t for t in result.tracks if (t.start_x_mm - 8) * (t.end_x_mm - 8) > 0]
    assert len(local) < len(result.tracks)
    broken = result.model_copy(update={"tracks": local})
    assert audit_board_v2(board, routing=broken, pour_realization_mode=PREVIEW).unrouted_nets


def test_out_of_pour_land():
    board = plane(through=True)
    board.geometry_regions[1] = region("short", "copper_zone", (0.5, 0.5, 13.9, 7.5),
                                       layer_ids=[31], net="reference", feature_role="pour_intent")
    assert audit_board_v2(board, pour_realization_mode=PREVIEW).unrouted_nets


def test_antipad_wall():
    board = plane(through=True)
    assert audit_board_v2(board, pour_realization_mode=PREVIEW).connected_endpoints == 2
    board.vias = [ViaV2(id=str(i), net="foreign", x_mm=8, y_mm=0.8 * i, diameter_mm=0.6, drill_mm=0.3)
                  for i in range(1, 10)]
    islands = realize_pours_conservative(board, None, None, Contractv2())
    assert len(islands) == 2
    assert all(r.fill_validity == "rebuilt" and r.ownership == PREVIEW for r in islands)
    assert audit_board_v2(board, pour_realization_mode=PREVIEW).unrouted_nets


def test_stale_and_edited_fill():
    board = plane(through=True, split=True)
    fill = region("obsolete", "copper_zone", (0.5, 0.5, 15.5, 7.5), net="reference", layer_ids=[31],
                  feature_role="derived_fill", fill_validity="stale")
    board.geometry_regions.append(fill)
    for mode in ("disabled", PREVIEW, "native_verified"):
        assert audit_board_v2(board, pour_realization_mode=mode).unrouted_nets
    fill.fill_validity = "valid"
    assert audit_board_v2(board, pour_realization_mode="native_verified").connected_endpoints == 2
    moved = PlacementPlanV2.from_board(board)
    moved.poses[0].x_mm += 0.1
    assert audit_board_v2(board, placement=moved).unrouted_nets
    assert audit_board_v2(board, placement=moved, pour_realization_mode=PREVIEW).unrouted_nets


def test_single_net_prefer_avoid():
    board = plane()
    policy = board.layer_operation_policies[0]
    policy.route_track = "prefer_avoid"
    assert len(eligible_plane_pours(board)) == 1
    policy.drill_through = "forbid"
    assert not eligible_plane_pours(board)
    policy.drill_through = "allow"
    board.geometry_regions.append(board.geometry_regions[-1].model_copy(update={"net": "second"}))
    assert not eligible_plane_pours(board)


@pytest.mark.parametrize("fault", [None, "unchanged", "invalid", "invoke"])
def test_native_gate(tmp_path, fault):
    project = tmp_path / "project.eprj3"
    source = tmp_path / "source.epcb2"
    candidate = tmp_path / "candidate.epcb2"
    output = tmp_path / "output.epcb2"
    project.write_bytes(b"{}")
    source.write_bytes(b"original")
    candidate.write_bytes(b'"POUR"')

    class Cli:
        closed = False

        def detect(self):
            return {"available": True}

        def _value(self, *args, **kwargs):
            if args[0] == "open":
                assert args[-2:] == ("--headless", "true")
                self.pcb = Path(args[args.index("--path") + 1]).with_name(source.name)
                assert self.pcb.read_bytes() == candidate.read_bytes()
                return {"sessionId": "fake"}
            if args[0] == "session":
                assert args == ("session", "close", "--session", "fake", "--destroy")
                self.closed = True
                return True
            script = Path(args[args.index("--code-file") + 1]).read_text(encoding="utf-8")
            assert "rebuildAllCopperRegions" in script and "pcb_Document.save()" in script
            if fault == "invoke":
                raise RuntimeError("mock invocation failed")
            if fault != "unchanged":
                self.pcb.write_bytes(b'"POURED"')
            return True

        def validate_file(self, path, *, lenient):
            assert self.closed and lenient and path.read_bytes() == b'"POURED"'
            return {"summary": {"error": int(fault == "invalid")}}

    cli = Cli()
    assert can_native_repour(project, cli=cli)
    assert not can_native_repour(source, cli=cli)
    if fault:
        with pytest.raises(RuntimeError):
            rebuild_pours_headless(project, candidate, output, cli=cli)
        assert not output.exists()
    else:
        report = rebuild_pours_headless(project, candidate, output, cli=cli)
        assert report["ok"] and report["poured_count"] == 1
        assert output.read_bytes() == b'"POURED"'
    assert cli.closed and source.read_bytes() == b"original"
