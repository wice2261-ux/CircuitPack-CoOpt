"""Schematic-only import, physical projection and placement regressions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely import affinity
from shapely.geometry import Polygon, box

from coopt_v2.adapters import load_board_v2, writeback_v2
from coopt_v2.adapters.eprj3_v2 import infer_layer_operation_policies
from coopt_v2.eval import audit_board_v2
from coopt_v2.orchestrator.coopt_v2 import _spread_trials
from coopt_v2.placer import CPSATPlacementEngineV2
from coopt_v2.placer.cpsat_placer import _Block, _rotated_bounds
from coopt_v2.placer.halo import compute_routing_halos_mm
from coopt_v2.placer.hierarchical import hierarchical_seed
from coopt_v2.placer.packing import obstacles
from coopt_v2.planner.placement import PlacementScorer, pose_map
from coopt_v2.protocol import (
    AnchorHintV2, BBox2D, BoardIRv2, ComponentKeepoutV2, ComponentV2, Contractv2,
    PadV2, PlacementPlanV2, PlacementRequestV2, RoutingRequestV2, RoutingResultV2, ViaV2,
)
from cpco.cli import _parser
from cpco.engines.coopt_v2_bridge import contract_v1_to_v2, contract_v2_to_v1
from cpco.eprj3 import RecordStream
from cpco.eprj3.reader import load_board
from cpco.eprj3.sch_to_pcb import auto_board_size_mm, sanitize_schematic_project
from cpco.llm.agent_loop import apply_upstream_patch, build_upstream_digest
from cpco.llm.constraints_compiler import apply_constraint_patch
from cpco.orchestrator.coopt import derive_default_contract


ROOT = Path(__file__).resolve().parents[1]


def _pcb(path, *rows, version="4.1.126"):
    records = [("DOCHEAD", "root", dict(docType="PCB", uuid="pcb", editVersion=version)),
               ("POLY", "edge", dict(layerId=11, path=["R", 0, 1000, 1000, 1000])), *rows]
    path.write_text("".join(
        json.dumps(dict(type=kind, id=key, ticket=i)) + "||" + json.dumps(data) + "|\n"
        for i, (kind, key, data) in enumerate(records)), encoding="utf-8")
    return path


@pytest.mark.parametrize("version", ["3.2.149", "4.1.126"])
@pytest.mark.parametrize("scale", [1, 10])
def test_packed_cache_units(tmp_path, version, scale):
    rect = [50, 950, 900, 900]
    path = _pcb(tmp_path / "cache.epcb2",
                ("POUR", "plane", dict(layerId=1, netName="ref", path=["R", *rect])),
                ("POURED", "cache", dict(targetId="plane", pourFill=[
                    dict(fill=True, path=["R", *(v / scale for v in rect)])])), version=version)
    regions = {r.feature_role: r for r in load_board_v2(path).geometry_regions}
    assert regions["derived_fill"].polygon.bounds == pytest.approx(regions["pour_intent"].polygon.bounds)


def test_native_41_rules(tmp_path):
    cells = [[6] * n for n in (*range(1, 12), 11, 12)]
    cells[11] = [12] * 11
    rules = {
        "SAFE": dict(isForAll="ALL", safeSpacing=[dict(isOpen=True, content=cells)]),
        "RADIUS": dict(viaSize=dict(defRadius=12, defInner=6)),
        "OTHER": dict(otherClearance=dict(holeClearance=8)),
    }
    rows = [("RULE", json.dumps(["RULE", k, "default"]), dict(ruleContext=v)) for k, v in rules.items()]
    native = load_board_v2(_pcb(tmp_path / "native.epcb2", *rows, version="4.1.126")).native_rules
    assert native.native_contact_mm == pytest.approx(.1524)
    assert native.native_track_mm == pytest.approx(.1524)
    assert native.native_edge_mm == pytest.approx(.3048)
    assert native.via_def_diameter_mm.value == pytest.approx(.6096)
    assert native.via_def_drill_mm.value == pytest.approx(.3048)
    assert native.hole_to_hole_plated.value == pytest.approx(.2032)
    unknown = load_board_v2(_pcb(tmp_path / "future.epcb2", *rows, version="5.0")).native_rules
    assert unknown.native_edge_mm == 0 and unknown.via_def_drill_mm.value is None


def test_off_board_import_relaxes_groups():
    from cpco.pack.clustering import _Connectivity, _placement_is_unplaced

    board = load_board(ROOT / "benchmarks/boards/BoardA_USB_Power/pcb/PCB1.epcb2")
    board.tracks.clear()
    for i, part in enumerate(board.components):
        part.x_mm, part.y_mm = i * 30, -30
    links = _Connectivity(board)
    # A single group rules out the existing multiple-sparse-groups heuristic.
    assert _placement_is_unplaced(links, [set(links.parts)])
    groups = [g for g in derive_default_contract(board).module_groups if len(g.members) > 1]
    assert groups and all(g.mode == "elastic" for g in groups)


def test_real_native_connectivity():
    path = ROOT / "outputs/pure-gemini-sch2pcb/BoardA_USB_Power/pcb/PCB1.epcb2"
    if not path.exists():
        pytest.skip("Optional native 4.x output unavailable")
    report = audit_board_v2(load_board_v2(path))
    assert report.connected_endpoints == report.total_endpoints == 51
    assert not report.unconnected_endpoints


def test_sanitize_and_cli(tmp_path):
    source = ROOT / "benchmarks/boards/BoardA_USB_Power"
    dest = tmp_path / "fresh"
    index = sanitize_schematic_project(source, dest)
    data = json.loads(index.read_text(encoding="utf-8"))
    assert {p.name for p in dest.iterdir()} == {"sch", index.name}
    assert list(dest.rglob("*.esch2")) and not list(dest.rglob("*.epcb2"))
    assert data["pcb_count"] == 0
    assert all(data["profile"][key] == {} for key in ("pcbs", "boards", "panels"))
    assert all(sch["board"] == "" for sch in data["profile"]["schematics"].values())
    with pytest.raises(ValueError):
        sanitize_schematic_project(source, dest)
    args = _parser().parse_args(["sch-to-pcb", str(source), "--out-dir", str(dest),
                                 "--layers", "4", "--board-size", "24,18"])
    assert args.layers == 4 and tuple(args.board_size) == (24, 18)


def test_auto_size():
    parts = [ComponentV2(id=str(i), designator=str(i), courtyard_polygon_mm=list(
        box(0, 0, 8, 4).exterior.coords)) for i in range(20)]
    w, h = auto_board_size_mm(BoardIRv2(components=parts))
    assert isinstance(w, int) and isinstance(h, int)
    assert w * h >= 3.2 * 20 * 32 and w / h == pytest.approx(4/3, abs=.05)
    w, h = auto_board_size_mm(BoardIRv2(components=parts[:2]))
    assert w >= 16 and h >= 12
    w, h = auto_board_size_mm(BoardIRv2(components=parts[:1]))
    assert w >= 12 and h >= 8


PART = ("COMPONENT", "chip", dict(designator="X9", x=200, y=200, layerId=1))


@pytest.mark.parametrize("shape", [
    ["R", 180, 215, 40, 30, 0, 0],
    ["R", 185, 180, 40, 30, 0, 90],
    [180, 185, "L", 220, 185, 215, 215, 180, 215, 180, 185],
])
def test_bound_keepout_projection_and_preservation(tmp_path, shape):
    data = dict(layerId=12, regionType="PROHIBIT", prohibitType=["COPPER"], path=[shape])
    pcb = _pcb(tmp_path / "source.epcb2", PART, ("REGION", "follow", data),
               ("REGION", "fixed", dict(data, locked=True)),
               ("REGION", "static", dict(data, path=[["R", 50, 50, 40, 30]])))
    source = load_board_v2(pcb)
    protected = source.source_snapshot.preserved_feature_ids
    assert "follow" not in protected and {"fixed", "static"} <= set(protected)
    plan = PlacementPlanV2.from_board(source)
    part, = plan.poses
    origin = part.x_mm, part.y_mm
    part.x_mm += 8
    part.angle_deg = 90
    old = next(r.polygon for r in source.geometry_regions if r.region_id == "follow")
    if shape[-1] == 90:
        assert old.bounds == pytest.approx(tuple(.0254 * v for v in (185, 180, 215, 220)))
    expected = affinity.translate(affinity.rotate(old, 90, origin=origin), 8)
    contract = Contractv2(component_keepouts=[ComponentKeepoutV2(comp_ref="X9")])
    preview = RoutingRequestV2(board=source, placement=plan, contract=contract).board
    saved = load_board_v2(writeback_v2(pcb, plan, RoutingResultV2(), tmp_path / "moved.epcb2", contract=contract))
    for board in (preview, saved):
        bound = [r for r in board.geometry_regions if r.bound_comp_id]
        assert sorted(r.region_id for r in bound) == ["cpco_ko_chip", "follow"]
        region = next(r for r in bound if r.region_id == "follow")
        expanded = next(r for r in bound if r.region_id == "cpco_ko_chip")
        assert expanded.bbox.bounds == pytest.approx((part.x_mm-.75, part.y_mm-.75,
                                                       part.x_mm+.75, part.y_mm+.75))
        assert region.polygon.disjoint(old)
        assert region.polygon.symmetric_difference(expected).area < 1e-8
    assert not audit_board_v2(saved, baseline_board=source).preserved_feature_violations


@pytest.mark.parametrize("layers", [[12], [1, 2]])
def test_generate_update_and_remove(tmp_path, layers):
    path = _pcb(tmp_path / "generated.epcb2", PART)
    board = load_board_v2(path)
    contract = Contractv2(component_keepouts=[ComponentKeepoutV2(comp_ref="chip", layer_ids=layers)])
    plan = PlacementPlanV2.from_board(board)
    plan.poses[0].x_mm = 12
    for _ in range(2):
        preview = RoutingRequestV2(board=board, placement=plan, contract=contract).board
        writeback_v2(path, plan, RoutingResultV2(), path, contract=contract)
        rows = [r for r in RecordStream.load(path).records if r.kind == "REGION"]
        assert rows[0].id == "cpco_ko_chip"
        assert [r.payload["layerId"] for r in rows] == layers
        assert all(r.payload["path"][0][0] == "R" for r in rows)
        board = load_board_v2(path)
        for b in (preview, board):
            regions = [r for r in b.geometry_regions if r.kind == "keepout"]
            assert len(regions) == len(layers)
            assert all(r.bbox.bounds == pytest.approx((11.25, 4.33, 12.75, 5.83)) for r in regions)
    writeback_v2(path, plan, RoutingResultV2(), path, contract=Contractv2())
    assert not any(r.kind == "REGION" for r in RecordStream.load(path).records)


def test_real_clock_contract_and_patches():
    path = ROOT / "benchmarks/boards/BoardC_IMU_4L/pcb/PCB1.epcb2"
    legacy, board = load_board(path), load_board_v2(path)
    source = derive_default_contract(legacy)
    spec, = source.component_keepouts
    assert spec.reason == "crystal_copper_keepout"
    owner = next(c for c in board.components if c.designator == spec.comp_ref)
    assert any(r.bound_comp_id == owner.id for r in board.geometry_regions)
    patch = {"component_keepouts": [dict(comp_ref=owner.id, margin_mm=.75)]}
    patched, _ = apply_constraint_patch(legacy, patch)
    assert patched.component_keepouts[0].margin_mm == .75
    resolved = contract_v1_to_v2(board, source)
    assert contract_v2_to_v1(resolved).component_keepouts == source.component_keepouts
    updated, changes, warnings = apply_upstream_patch(board, resolved, patch)
    assert changes and not warnings and len(updated.component_keepouts) == 1
    assert updated.component_keepouts[0].margin_mm == .75


def _via(net=""):
    return ViaV2(id="hole", net=net, mutation_policy="preserve", x_mm=5, y_mm=5,
                 diameter_mm=3, drill_mm=2)


@pytest.mark.parametrize("side,net", [("TOP", ""), ("BOTTOM", "retained")])
def test_avoid_holes(side, net):
    comp = ComponentV2(id="a", designator="A", layer=side, x_mm=5, y_mm=5)
    board = BoardIRv2(board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)), components=[comp], vias=[_via(net)])
    contract = Contractv2(anchor_hints=[AnchorHintV2(comp_ref="a", x_mm=5, y_mm=5)])
    (rect, layer, _, _), = obstacles(board, contract, box(0, 0, 10, 10), Polygon(), {})
    assert layer is None and rect == pytest.approx((3.35, 3.35, 6.65, 6.65))
    req = PlacementRequestV2(board=board, contract=contract, mode="fresh")
    plan = CPSATPlacementEngineV2().place(req)
    assert PlacementScorer(req).legal(plan)
    pose, = plan.poses
    assert max(abs(pose.x_mm-5), abs(pose.y_mm-5)) >= 1.9


def test_digest_pin_frames():
    signals = [("tx", 1, 0), ("rx", -1, 0), ("bus", 0, 1), ("sync", 0, -1),
               ("GND", 1, 1), ("VCC", -1, -1)]
    part = ComponentV2(id="a", designator="A", angle_deg=90, pads=[
        PadV2(pad_number=str(i), net=n, rel_x_mm=x, rel_y_mm=y) for i, (n, x, y) in enumerate(signals)])
    contract = Contractv2(component_keepouts=[ComponentKeepoutV2(comp_ref="a")])
    hole = _via().model_copy(update={"feature_role": "mounting_hole"})
    digest = build_upstream_digest(BoardIRv2(components=[part], vias=[hole]), contract)
    assert digest["mounting_holes"] == [dict(x_mm=5, y_mm=5, drill_mm=2, dia_mm=3)]
    assert digest["component_keepouts"][0]["comp_ref"] == "a"
    assert digest["components"][0]["pin_sides"] == dict(E=["tx"], W=["rx"], N=["bus"], S=["sync"])


def test_fanout_room():
    core = ComponentV2(id="a", designator="A", pads=[
        PadV2(pad_number=str(i), net=f"data{i}", rel_x_mm=i*.5) for i in range(12)])
    board = BoardIRv2(components=[core], board_outline_bbox=BBox2D.from_bounds((0, 0, 24, 18)))
    assert 1.5 <= compute_routing_halos_mm(board, Contractv2())["a"] <= 2


@pytest.mark.parametrize("second_net", ["ref", "rail"])
def test_blank_reference_and_source_track_evidence(second_net):
    from coopt_v2.protocol.rules import LayerSpecV2, SourceSnapshotV2

    layers = [(1, "OUTER_TOP"), (15, "INNER"), (16, "INNER"), (2, "OUTER_BOTTOM")]
    stack = [LayerSpecV2(layer_id=i, z_index=z, side=side, native_layer_type="SIGNAL",
                         pour_nets=[second_net if i == 16 else "ref"]) for z, (i, side) in enumerate(layers)]
    snapshot = SourceSnapshotV2(source_layer_track_counts={i: 0 for i, _ in layers})
    policies = infer_layer_operation_policies(stack, snapshot)
    assert [(p.layer_id, p.route_track, p.overflow_cost_multiplier, p.provenance) for p in policies[1:-1]] == [
        (15, "prefer_avoid", 3.0, "inferred_reference_preferred"),
        (16, "allow", 1.0, "native_layer_type"),
    ]
    snapshot.source_layer_track_counts[15] = 1
    snapshot.source_layer_non_pour_nets[15] = ["bus"]
    inner = infer_layer_operation_policies(stack, snapshot)[1:-1]
    assert [p.route_track for p in inner] == ["allow", "forbid"]
    assert all(p.provenance == "source_pcb_evidence" for p in inner)
    assert inner[0].preferred_nets == ["bus"]


@pytest.mark.parametrize("locked", [False, True])
def test_late_peer_rotation_and_feedback(locked):
    core = ComponentV2(id="a", designator="A", x_mm=5, y_mm=5, pads=[
        PadV2(pad_number=str(i), net=f"data{i}", rel_x_mm=-1, rel_y_mm=i*.2) for i in range(4)])
    peer = ComponentV2(id="b", designator="B", x_mm=12, y_mm=5, pads=[
        PadV2(pad_number=str(i), net=f"data{i}", rel_y_mm=-i*.2) for i in range(4)])
    parts = {c.id: c for c in (core, peer)}
    board = BoardIRv2(components=list(parts.values()), board_outline_bbox=BBox2D.from_bounds((0, 0, 18, 10)))
    hints = {c.id: AnchorHintV2(comp_ref=c.id, x_mm=c.x_mm, y_mm=5, radius_mm=0,
                                priority="core" if c is core else "peripheral",
                                lock_rotation=locked, angle_deg=0 if locked else None) for c in parts.values()}
    req = PlacementRequestV2(board=board, contract=Contractv2(anchor_hints=list(hints.values())))
    blocks = [_Block(i, {i: (0, 0)}, False, i == "a") for i in parts]
    seed, turns = hierarchical_seed(
        PlacementScorer(req), blocks, parts, pose_map(board, None), dict.fromkeys(parts, "TOP"),
        box(0, 0, 18, 10), [], {i: _rotated_bounds(c.courtyard_bbox.bounds) for i, c in parts.items()},
        {}, {}, hints)
    assert seed["a"] == (5, 5) and turns["a"] == (0 if locked else 2)
    best = SimpleNamespace(placement=PlacementPlanV2.from_board(board), rigid_edge_unlocks=frozenset(),
                           audit=SimpleNamespace(unconnected_endpoints=["A.0"]))
    trial = next(_spread_trials(best, req, float("inf")))
    assert trial.nets == {"data0"} and pose_map(board, trial.placement)["b"].x_mm > peer.x_mm
