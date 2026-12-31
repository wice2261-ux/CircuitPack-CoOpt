"""Wave 7 placement, sensor and ground shielding regressions."""

import json
from itertools import combinations, pairwise

import pytest
from shapely.geometry import box

from coopt_v2._geometry import courtyard_world, silkscreen_overlaps, silkscreen_world
from coopt_v2.adapters import load_board_v2, writeback_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.copper import copper_primitives
from coopt_v2.placer import CPSATPlacementEngineV2
from coopt_v2.placer.halo import compute_routing_halos_mm
from coopt_v2.orchestrator.coopt_v2 import CoOptResult, CounterfactualOrchestratorV2, Trial
from coopt_v2.placer.alignment import apply_tex_box_glue_alignment
from coopt_v2.planner.placement import PlacementScorer, pose_map
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, GeometryRegion, PadV2, PlacementRequestV2,
    ComponentKeepoutV2, Contractv2, PlacementPlanV2, RoutingResultV2, TrackV2, ViaV2,
)
from cpco.cli import _parser
from cpco.eprj3.stream import RecordStream
from cpco.orchestrator import CoOptConfig


def test_copper_guard_halos_only_for_keepout_owners_on_roomy_board():
    ring = list(box(-1, -1, 1, 1).exterior.coords)
    parts = [
        ComponentV2(id=str(i), designator=f"part{i}", courtyard_polygon_mm=ring,
                    pads=[PadV2(pad_number=str(j), net=f"n{i}_{j}") for j in range(count)])
        for i, count in enumerate((2, 4, 2, 4))
    ]
    board = BoardIRv2(
        components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, 20, 20)),
        default_via_diameter_mm=.6, default_clearance_mm=.2,
        geometry_regions=[GeometryRegion(region_id="bound", kind="keepout", bound_comp_id=parts[1].id,
                                         prohibit_types=["COPPER"], outer_ring_mm=ring)],
    )
    contract = Contractv2(component_keepouts=[
        ComponentKeepoutV2(comp_ref=parts[0].designator, prohibit_types=["Copper"], margin_mm=.1),
        ComponentKeepoutV2(comp_ref=parts[1].id, margin_mm=.1),
        ComponentKeepoutV2(comp_ref=parts[3].id, prohibit_types=["TRACK"]),
    ])
    halos = compute_routing_halos_mm(board, contract)
    assert halos[parts[0].id] == 1.5
    assert halos[parts[1].id] == 1.7
    assert all(halos[c.id] < 1.5 for c in parts[2:])
    tight = board.model_copy(update={"board_outline_bbox": BBox2D.from_bounds((0, 0, 5, 5))})
    assert max(compute_routing_halos_mm(tight, contract).values()) < 1.5


@pytest.fixture
def staggered_pair():
    parts = [
        ComponentV2(id=str(i), designator=f"R{i}", x_mm=3 + 2*i, y_mm=4 + .6*i,
                    courtyard_polygon_mm=list(box(-.7, -.15, .7, .15).exterior.coords),
                    silkscreen_bbox=BBox2D.from_bounds((-1.1, -.2, 1.1, .2)))
        for i in range(2)
    ]
    board = BoardIRv2(components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    return board, PlacementPlanV2(poses=list(pose_map(board, None).values()))


def test_alignment_preserves_silkscreen_clearance(staggered_pair):
    board, seed = staggered_pair
    parts = {c.id: c for c in board.components}
    bare = board.model_copy(update={"components": [
        c.model_copy(update={"silkscreen_bbox": None}) for c in board.components
    ]})
    aligned = apply_tex_box_glue_alignment(bare, seed, Contractv2())
    assert not silkscreen_overlaps(parts, pose_map(board, seed))
    assert silkscreen_overlaps(parts, pose_map(board, aligned))
    assert apply_tex_box_glue_alignment(board, seed, Contractv2()) == seed


@pytest.mark.parametrize("legacy", [False, True])
def test_orchestrator_filters_only_new_silkscreen_pairs(staggered_pair, monkeypatch, legacy):
    board, seed = staggered_pair
    first, second = seed.poses

    def shift(dy):
        return PlacementPlanV2(poses=[first, second.model_copy(update={"y_mm": first.y_mm + dy})])

    base = shift(.1) if legacy else seed
    trial = Trial("relocate_passive", shift(0))
    request = PlacementRequestV2(board=board, contract=Contractv2())
    scorer = PlacementScorer(request)
    assert scorer.legal(trial.placement, trial.unlocks)
    engine = CounterfactualOrchestratorV2(None)
    monkeypatch.setattr(engine, "_affected", lambda *args: ({"net"}, None))
    checked = engine._checked(CoOptResult(base, None, None), request, None, {"net"}, None,
                              set(), scorer, [trial], float("inf"))
    assert bool(checked) == legacy


def test_body_silkscreen_excludes_reference_text(tmp_path):
    rows = [
        ("DOCHEAD", dict(docType="PCB", uuid="pcb")),
        ("POLY", dict(layerId=11, path=["R", 0, 500, 500, 500])),
        ("COMPONENT", dict(designator="A1", footprintId="body", layerId=1, x=200, y=200)),
        ("DOCHEAD", dict(docType="FOOTPRINT", uuid="body")),
        ("POLY", dict(layerId=48, path=["R", -10, 10, 20, 20])),
        ("LINE", dict(layerId=3, startX=-40, startY=30, endX=40, endY=30, width=4)),
        ("FILL", dict(layerId=4, path=["R", -20, 10, 40, 30], lineWidth=2)),
        *((kind, dict(layerId=3, path=["R", -100, 100, 200, 200])) for kind in ("ATTR", "STRING", "TEXT")),
    ]
    path = tmp_path / "silk.epcb2"
    path.write_text("".join(json.dumps(dict(type=kind, id=str(i), ticket=i)) + "||" + json.dumps(data) + "|\n"
                            for i, (kind, data) in enumerate(rows)), encoding="utf-8")
    comp, = load_board_v2(path).components
    assert comp.courtyard_bbox.bounds == pytest.approx((-.254, -.254, .254, .254))
    assert comp.silkscreen_bbox.bounds == pytest.approx(tuple(v * .0254 for v in (-42, -21, 42, 32)))


@pytest.mark.parametrize("mode", ["fresh", "optimize"])
def test_silkscreen_packing_keeps_mating_face_flush(mode):
    silk = BBox2D.from_bounds((-1.13, -1.13, 1.13, 1.13))
    a, b = [ComponentV2(id=i, designator=i, x_mm=x, y_mm=5, silkscreen_bbox=silk)
            for i, x in (("a", .25), ("b", 1.25))]
    board = BoardIRv2(components=[a, b], board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    contract = Contractv2(
        spatial_locks=[dict(comp_ref="a", lock_type="board_edge", edge="LEFT",
                            facing="OUTWARD", mating_clearance_mm=1)],
        anchor_hints=[dict(comp_ref=c.id, x_mm=c.x_mm, y_mm=c.y_mm, radius_mm=0) for c in (a, b)],
    )
    plan = CPSATPlacementEngineV2().place(PlacementRequestV2(board=board, contract=contract, mode=mode))
    poses = pose_map(board, plan)
    assert courtyard_world(a, poses["a"]).bounds[0] == pytest.approx(0)
    ink = silkscreen_world(a, poses["a"])
    assert ink.bounds[0] < 0
    assert ink.intersection(silkscreen_world(b, poses["b"])).area < 1e-9


def test_reroute_warns_about_existing_ink_but_fresh_rebuild_separates_it():
    from coopt_v2.eval._benchmark import clear_unlocked_routing
    from coopt_v2.protocol.rules import SourceSnapshotV2

    silk = BBox2D.from_bounds((-1, -1, 1, 1))
    a, b = [ComponentV2(id=i, designator=i, x_mm=x, y_mm=5, silkscreen_bbox=silk)
            for i, x in (("a", 4), ("b", 5))]
    board = BoardIRv2(components=[a, b], board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)),
                      tracks=[TrackV2(id="line", layer_id=1, net="s", start_x_mm=1, start_y_mm=1,
                                      end_x_mm=3, end_y_mm=1, width_mm=.2)],
                      source_snapshot=SourceSnapshotV2(source_layer_track_counts={1: 1}))
    engine = CPSATPlacementEngineV2()
    cleared = clear_unlocked_routing(board)
    for source in (board, cleared):
        plan = engine.place(PlacementRequestV2(board=source, contract=Contractv2(), mode="optimize"))
        assert any("silkscreen" in w for w in plan.warnings)
    plan = engine.place(PlacementRequestV2(board=cleared, contract=Contractv2(), mode="fresh"))
    poses = pose_map(cleared, plan)
    assert silkscreen_world(a, poses["a"]).intersection(silkscreen_world(b, poses["b"])).area < 1e-9


@pytest.mark.parametrize("group_mode", ["rigid", "elastic"])
def test_fresh_silkscreen_fallback_requires_rigid_overlap_on_blank_board(group_mode):
    silk = BBox2D.from_bounds((-1, -1, 1, 1))
    a, b = [ComponentV2(id=i, designator=i, x_mm=x, y_mm=5, silkscreen_bbox=silk)
            for i, x in (("a", 4), ("b", 7 if group_mode == "rigid" else 5))]
    board = BoardIRv2(components=[a, b], board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    contract = Contractv2(module_groups=[dict(
        pack_id="pair", members=["a", "b"], mode=group_mode, anchor_ref="a",
        template_offsets_mm={"a": (0, 0, 0), "b": (1, 0, 0)},
    )])
    plan = CPSATPlacementEngineV2().place(PlacementRequestV2(board=board, contract=contract, mode="fresh"))
    poses = pose_map(board, plan)
    overlap = silkscreen_world(a, poses["a"]).intersection(silkscreen_world(b, poses["b"])).area
    if group_mode == "rigid":
        assert overlap == pytest.approx(2)
        assert any("rigid template" in w for w in plan.warnings)
    else:
        assert overlap < 1e-9
        assert not any("without silkscreen" in w for w in plan.warnings)


def test_sensor_detection_and_legacy_via_land():
    from cpco.ir import BBox2D, BoardIR, ComponentInstance, PadInstance, ViaInstance
    from cpco.pack.clustering import _needs_via_keepout, discover_modules

    part = ComponentInstance(
        id="sensor", designator="U7", x_mm=4, y_mm=5, layer="BOTTOM", angle_deg=90,
        courtyard_bbox=BBox2D(min_x_mm=-1, min_y_mm=-1, max_x_mm=2, max_y_mm=1),
        pads=[PadInstance(pad_number=str(i)) for i in range(6)],
    )
    for title in ("barometer", "Pressure sensor", "AK09918", "BME280", "magnetometer"):
        part.device_title = title
        assert _needs_via_keepout(part, "SENSOR")
    for role in ("CAPACITOR", "RESISTOR", "MCU", "CONNECTOR"):
        assert not _needs_via_keepout(part, role)
    part.device_title = "IMU"
    assert not _needs_via_keepout(part, "SENSOR")
    part.device_title = ""
    part.pads[0].net = "MAG_DRDY"
    assert _needs_via_keepout(part, "IC")
    assert not _needs_via_keepout(part.model_copy(update={"pads": part.pads[:3]}), "IC")
    board = BoardIR(project_name="fixture", components=[part])

    def specs():
        return [k for m in discover_modules(board, for_placement=True) for k in m.constraints.component_keepouts]

    spec, = specs()
    assert (spec.layer_ids, spec.prohibit_types, spec.margin_mm) == ([12], ["VIA"], 0)
    assert spec.reason == "sensor_underbody_via_keepout"
    # Only the annulus overlaps the mirrored, rotated courtyard at y=3.
    board.vias.append(ViaInstance(id="legacy", net="return", x_mm=4, y_mm=2.8,
                                  drill_mm=.3, diameter_mm=.6))
    assert not specs()
    board.vias[0].y_mm = 2.6
    assert specs() == [spec]
    board.vias[0].y_mm = 2.8
    board.components.append(part.model_copy(update={"id": "other", "designator": "U8"}))
    assert len(specs()) == 2  # overlapping, unplaced groups


def test_sensor_keepout_patch_and_native_roundtrip(tmp_path):
    from cpco.llm.agent_loop import apply_upstream_semantic_patch

    pcb = tmp_path / "multi.epcb2"
    records = [("DOCHEAD", "root", dict(docType="PCB", uuid="pcb", editVersion="4.1.126")),
               ("POLY", "edge", dict(layerId=11, path=["R", 0, 1000, 1000, 1000])),
               ("COMPONENT", "part", dict(designator="U7", x=200, y=200, layerId=1))]
    pcb.write_text("".join(
        json.dumps(dict(type=k, id=i, ticket=t)) + "||" + json.dumps(data) + "|\n"
        for t, (k, i, data) in enumerate(records)), encoding="utf-8")
    board = load_board_v2(pcb)
    base = Contractv2(component_keepouts=[ComponentKeepoutV2(comp_ref="U7")])
    patch = {"component_keepouts": [
        dict(comp_ref="part", prohibit_types=["TRACK"]),
        dict(comp_ref="part", prohibit_types=["via"], margin_mm=.25, reason="sensitive"),
        dict(comp_ref="U7", prohibit_types=["VIA"], margin_mm=0.0),
    ]}
    contract, changes, warnings = apply_upstream_semantic_patch(board, base, patch)
    assert changes and not warnings
    copper, track, via = contract.component_keepouts
    assert copper == base.component_keepouts[0] and track.prohibit_types == ["TRACK"]
    assert (via.prohibit_types, via.margin_mm, via.reason) == (["VIA"], 0, "sensitive")
    plan = PlacementPlanV2.from_board(board)
    for _ in range(2):
        writeback_v2(pcb, plan, RoutingResultV2(), pcb, contract=contract)
        regions = [r for r in load_board_v2(pcb).geometry_regions if r.kind == "keepout"]
        assert len(regions) == len({r.region_id for r in regions}) == 3
        assert all(r.bound_comp_id == "part" and r.layer_ids == [12] for r in regions)
        assert {tuple(r.prohibit_types) for r in regions} == {("TRACK",), ("COPPER",), ("VIA",)}


def test_sensor_keepout_audits_vias_only():
    from coopt_v2.protocol.board import GeometryRegion

    board = BoardIRv2(
        board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)),
        components=[ComponentV2(id="sensor", designator="U7", x_mm=5, y_mm=5)],
        tracks=[TrackV2(id="line", layer_id=1, net="return", start_x_mm=2, start_y_mm=5,
                        end_x_mm=8, end_y_mm=5, width_mm=.2)],
        geometry_regions=[GeometryRegion(region_id="fill", kind="copper_zone", layer_ids=[2],
                                         net="return", feature_role="derived_fill", fill_validity="valid",
                                         outer_ring_mm=list(box(2, 2, 8, 8).exterior.coords))],
    )
    spec = ComponentKeepoutV2(comp_ref="sensor", prohibit_types=["VIA"], margin_mm=0)
    board = board.with_placed_regions(PlacementPlanV2.from_board(board), Contractv2(component_keepouts=[spec]))
    assert not audit_board_v2(board).copper_keepout_violations
    board.vias.append(ViaV2(id="hole", net="return", x_mm=5, y_mm=5, diameter_mm=.6, drill_mm=.3))
    violation, = audit_board_v2(board).copper_keepout_violations
    assert violation["kind"] == "VIA" and violation["region_id"] == "cpco_ko_sensor"


def test_emc_switches():
    config = CoOptConfig()
    assert config.enable_stitch_vias and config.enable_crystal_guard
    for flags, expected in [
        ([], (True, True)),
        (["--no-stitch-vias", "--no-crystal-guard"], (False, False)),
        (["--stitch-vias", "--no-crystal-guard"], (True, False)),
        (["--no-stitch-vias", "--crystal-guard"], (False, True)),
    ]:
        args = _parser().parse_args(["coopt", "board", *flags])
        assert (args.stitch_vias, args.crystal_guard) == expected


def _emc_board(path, pours=(1, 2), side=1):
    rows = []

    def add(kind, key, **data):
        header = dict(type=kind, id=key, ticket=len(rows) + 1)
        rows.append(f"{json.dumps(header)}||{json.dumps(data)}|\n")

    add("DOCHEAD", "", docType="FOOTPRINT", uuid="land")
    add("PAD", "p", layerId=1, num="1", centerX=0, centerY=0,
        defaultPad=dict(padType="RECT", width=90, height=90))
    add("DOCHEAD", "", docType="PCB", uuid="pcb")
    outline = ["R", 0, 640, 640, 640]
    add("POLY", "outline", layerId=11, path=outline)
    for layer in pours:
        add("POUR", f"plane{layer}", layerId=layer, netName="GND", path=outline)
    add("COMPONENT", "landed", layerId=1, x=180, y=410, angle=0,
        footprintId="land", attrs={"Designator": "P1"})
    add("PAD_NET", json.dumps(["PAD_NET", "landed", "1", "p"]), padNet="GND")
    add("COMPONENT", "clock", layerId=side, x=330, y=330, designator="Y1")
    add("REGION", "sensor", layerId=12, regionType="PROHIBIT", prohibitType=["VIA"],
        path=[["R", 390, 215, 180, 165]])
    path.write_text("".join(rows), encoding="utf-8")
    plan = PlacementPlanV2.from_board(load_board_v2(path))
    # The fence must follow the final pose, including after a second writeback.
    clock = next(p for p in plan.poses if p.comp_id == "clock")
    clock.x_mm = clock.y_mm = 10
    contract = Contractv2(component_keepouts=[ComponentKeepoutV2(
        comp_ref="clock", margin_mm=1.25, reason="crystal_copper_keepout")])
    # A small closed signal loop encloses an unanchored top-layer island.
    loop = [(2, 2), (4.5, 2), (4.5, 4.5), (2, 4.5), (2, 2)]
    tracks = [TrackV2(id=f"loop{i}", net="signal", layer_id=1, width_mm=.2,
                      start_x_mm=x, start_y_mm=y, end_x_mm=u, end_y_mm=v,
                      ownership="router_generated")
              for i, ((x, y), (u, v)) in enumerate(pairwise(loop))]
    tracks.append(TrackV2(id="exit", net="clock", layer_id=side, width_mm=.2,
                          start_x_mm=10, start_y_mm=10, end_x_mm=15, end_y_mm=10,
                          ownership="router_generated"))
    via = ViaV2(id="anchor", net="GND", x_mm=2, y_mm=14, diameter_mm=.6,
                drill_mm=.3, ownership="router_generated")
    return plan, RoutingResultV2(tracks=tracks, vias=[via]), contract


def _emc_records(path):
    records = RecordStream.load(path).records
    schemas = {r.kind: set(r.payload) for r in records if r.id in {"anchor", "exit"}}
    generated = [r for r in records if r.id.startswith(("cpco_sv_", "cpco_cg_"))]
    assert len({r.id for r in generated}) == len(generated)
    for record in generated:
        assert set(record.payload) == schemas[record.kind]
        assert record.payload["netName"] == "GND" and not record.payload["locked"]
    return {r.id: r.payload for r in generated}


@pytest.mark.parametrize("stitch,guard,side", [(True, False, 1), (False, True, 2), (True, True, 1)])
def test_emc_native_roundtrip(tmp_path, stitch, guard, side):
    path = tmp_path / "fence.epcb2"
    plan, routing, contract = _emc_board(path, side=side)
    options = dict(enable_stitch_vias=stitch, enable_crystal_guard=guard, contract=contract)
    writeback_v2(path, plan, routing, path, **options)
    first = _emc_records(path)
    board = load_board_v2(path)
    report = audit_board_v2(board)
    assert report.lexicographic_key()[0] == 0, report
    poses = {p.comp_id: p for p in plan.poses}
    copper = list(copper_primitives(board, poses, RoutingResultV2(tracks=board.tracks, vias=board.vias)))
    pad, = [c for c in copper if c.kind == "PAD" and c.net == "GND"]
    sensor, = [r.polygon for r in board.geometry_regions if r.prohibit_types == ["VIA"]]
    crystal, = [r.polygon for r in board.geometry_regions if r.prohibit_types == ["COPPER"]]
    seeds = [c for c in copper if c.ref.startswith("cpco_sv_")]
    fence = [c for c in copper if c.ref.startswith("cpco_cg_v_")]
    traces = [c for c in copper if c.ref.startswith("cpco_cg_t_")]
    assert bool(seeds) == stitch and bool(fence) == bool(traces) == guard
    for via in seeds + fence:
        assert via.geometry.distance(pad.geometry) > board.default_clearance_mm
        for restriction in (sensor, crystal):
            assert via.geometry.distance(restriction) > board.default_clearance_mm
    if stitch:
        assert len(seeds) <= 36
        island, = [v for v in seeds if box(2, 2, 4.5, 4.5).contains(v.center)]
        assert (island.center.x, island.center.y) == pytest.approx((3.25, 3.25), abs=.06)
        assert all(a.center.distance(b.center) >= 2 - 1e-6 for a, b in combinations(seeds, 2))
        anchors = [c for c in copper if c.ref == "anchor"] + fence
        assert all(v.center.distance(a.center) >= 2.6 - 1e-6 for a in anchors for v in seeds)
    if guard:
        exit_trace, = [c for c in copper if c.ref == "exit"]
        x0, y0, x1, y1 = crystal.bounds
        assert min(v.center.x for v in fence) < x0 < x1 < max(v.center.x for v in fence)
        assert min(v.center.y for v in fence) < y0 < y1 < max(v.center.y for v in fence)
        for trace in traces:
            assert trace.layers == (side,)
            assert trace.geometry.disjoint(crystal)
            assert trace.geometry.distance(exit_trace.geometry) >= board.default_clearance_mm
            assert trace.centerline.length > 0
    writeback_v2(path, plan, routing, path, **options)
    assert _emc_records(path) == first
    # Disable through low-level defaults even when ordinary routes are retained.
    writeback_v2(path, plan, routing, path, contract=contract, replace_unlocked=False)
    assert not _emc_records(path)
    assert {v.id for v in load_board_v2(path).vias} == {"anchor"}


@pytest.mark.parametrize("pours,routed", [((), True), ((1,), True), ((1, 2), False)])
def test_emc_preconditions(tmp_path, pours, routed):
    path = tmp_path / "limited.epcb2"
    plan, routing, contract = _emc_board(path, pours=pours)
    writeback_v2(path, plan, routing if routed else RoutingResultV2(), path, contract=contract,
                 enable_stitch_vias=True, enable_crystal_guard=True)
    records = _emc_records(path)
    assert not any(key.startswith("cpco_sv_") for key in records)
    if not routed or not pours:
        assert not records


def test_emc_preserves_locked_land_and_regenerates_tapers(tmp_path):
    path = tmp_path / "retained.epcb2"
    plan, routing, contract = _emc_board(path)
    routing.tracks.append(TrackV2(id="return", net="GND", layer_id=1, width_mm=.15,
                                  start_x_mm=2, start_y_mm=14, end_x_mm=4, end_y_mm=14,
                                  ownership="router_generated"))
    routing.vias.append(ViaV2(id="cpco_sv_locked", net="GND", x_mm=14, y_mm=14,
                              diameter_mm=.6, drill_mm=.3, locked=True))
    options = dict(enable_stitch_vias=True, enable_crystal_guard=True, contract=contract)
    writeback_v2(path, plan, routing, path, **options)

    def generated():
        return {r.id: (r.header["ticket"], r.payload) for r in RecordStream.load(path).records
                if r.id.startswith("cpco_")}

    initial = generated()
    assert any(key.startswith("cpco_td_") for key in initial)
    assert len(routing.vias) == 2
    # A partial reroute omits protected source copper from its request.
    partial = routing.model_copy(update={"vias": routing.vias[:1]})
    writeback_v2(path, plan, partial, path, replace_unlocked=False, **options)
    assert generated() == initial
    reloaded = load_board_v2(path)
    assert audit_board_v2(reloaded).lexicographic_key()[0] == 0
    writeback_v2(path, plan, RoutingResultV2.from_board(reloaded), path, contract=contract,
                 enable_teardrops=False)
    assert generated() == {k: initial[k] for k in ("cpco_sv_locked", "cpco_ko_clock")}


def test_stitch_keepin_and_process_limits(tmp_path):
    from coopt_v2.protocol.rules import ManufacturingProfileV2

    path = tmp_path / "process.epcb2"
    plan, routing, contract = _emc_board(path)
    with path.open("a", encoding="utf-8") as pcb:
        pcb.write('{"type":"REGION","id":"corridor","ticket":20}||'
                  '{"layerId":2,"regionType":"ROUTE_KEEPIN","path":["R",0,640,300,640]}|\n')
    contract.manufacturing = ManufacturingProfileV2(
        profile_name="restricted", enforcement_mode="mandatory", via_min_diameter_mm=.7,
        via_max_drill_mm=.25, min_annular_ring_mm=.2)
    routing.vias.clear()
    writeback_v2(path, plan, routing, path, contract=contract, enable_stitch_vias=True)
    board = load_board_v2(path)
    assert board.vias
    for via in board.vias:
        assert via.x_mm + via.diameter_mm/2 <= 300 * .0254
        assert (via.diameter_mm, via.drill_mm) == pytest.approx((.7, .25))
    assert audit_board_v2(board, contract=contract).lexicographic_key()[0] == 0
