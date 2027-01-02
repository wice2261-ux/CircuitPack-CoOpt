"""P0-C2 synthetic placement and world-geometry acceptance tests."""
from math import cos, radians, sin

import pytest

from coopt_v2.adapters.intent_compiler import compile_intent_patch
from coopt_v2.eval import audit_board_v2
from coopt_v2.placer import cpsat_placer
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentPoseV2, ComponentV2, Contractv2, GeometryRegion,
    PlacementPlanV2, PlacementRequestV2, RegionConstraint, SpatialRelation, SymmetryArray, TrackV2,
)


def part(ref, x, y, *, pins=(), locked=False, bounds=(-1, -1, 1, 1)):
    l, b, r, t = bounds
    return ComponentV2(
        id="id-" + ref, designator=ref, x_mm=x, y_mm=y, locked=locked,
        courtyard_polygon_mm=[(l, b), (l, t), (r, t), (r, b)],
        pads=[dict(pad_id=f"{ref}-{k}", pad_number=str(k), rel_x_mm=u, rel_y_mm=v,
                   width_mm=.2, height_mm=.2) for k, (u, v) in enumerate(pins, 1)],
    )


def board_of(*parts, size=(32, 24)):
    return BoardIRv2(components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, *size)))


def place(board, contract, *, mode="optimize", budget=3):
    request = PlacementRequestV2(board=board, contract=contract, mode=mode, time_budget_s=budget)
    plan = cpsat_placer.CPSATPlacementEngineV2().place(request)
    report = audit_board_v2(board, plan, contract=contract)
    assert contract.preserve_schematic_pins and report.pin_net_invariant
    assert not report.overlap_pairs and not report.out_of_board_comps
    assert not report.fixed_comp_violations and not report.component_keepout_violations
    return plan, report


def evaluation(report, key):
    item, = [e for e in report.intent_evaluations if e.intent_id == key]
    assert "independent_auditor" in item.consumers
    return item


PINS = [(-.5, -.5), (-.5, .5), (.5, -.5), (.5, .5)]


@pytest.mark.parametrize("count,strength", [(4, "H1"), (24, "S1")])
def test_sensitive_grid_without_center_hint(count, strength):
    refs = ["U1", "U2", "U3", "U4"]
    offsets = dict(zip(refs, [(.6, -.4), (0, 0), (-.3, .2), (.2, -.1)]))
    array = SymmetryArray(
        intent_id="grid", strength=strength, pattern="grid", members=refs, rows=2, cols=2,
        pitch_x_mm=6, pitch_y_mm=6, sensitive_offsets_mm=offsets, orientation_mode="uniform",
        tolerance_mm=0, center_hint_mm=None,
    )
    sensors = [part(ref, 2, 2, pins=PINS, bounds=(-1, -1, 1.5, 1)) for ref in refs]
    # Force the offsets to rotate; the footprint origins cannot form the requested grid.
    sensors[0].angle_deg = 90
    contract = Contractv2(intents=[array], mobility_policies=[dict(comp_ref="U1", allowed_rotation=False)])
    board = board_of(*sensors, *(part(f"R{i}", 2, 2) for i in range(count - 4)))
    plan, report = place(board, contract, mode="fresh")
    item = evaluation(report, "grid")
    assert item.status == "SATISFIED" and item.residual_mm <= array.tolerance_mm + 1e-8
    poses = {p.designator: p for p in plan.poses}
    assert {poses[ref].angle_deg for ref in refs} == {90}
    centers = []
    for ref, (u, v) in offsets.items():
        p = poses[ref]
        a = radians(p.angle_deg)
        centers.append((p.x_mm + u*cos(a) - v*sin(a), p.y_mm + u*sin(a) + v*cos(a)))
    x0, y0 = centers[0]
    for k, (x, y) in enumerate(centers):
        assert (x - x0, y - y0) == pytest.approx((6 * (k % 2), 6 * (k // 2)))
    if count > 4:
        assert plan.metrics["polish_active"]
        assert "grid" not in plan.metrics["residual_intent_ids"]
        assert set(item.frozen_by_solver) == {s.id for s in sensors}
    poses["U4"].x_mm += .8
    bad = evaluation(audit_board_v2(board, plan, contract=contract), "grid")
    assert bad.status == "VIOLATED" and bad.residual_mm > 0 and bad.violated_refs


def test_mirror_free_pitch_and_orientation_are_independently_checked():
    board = board_of(part("A", 5, 5), part("B", 16, 5))
    array = SymmetryArray(intent_id="mirror", pattern="mirror", members=["A", "B"], axis="Y",
                          orientation_mode="mirrored", min_pitch_x_mm=4, max_pitch_x_mm=6,
                          tolerance_mm=0, strength="H0")
    contract = Contractv2(intents=[array])
    plan, report = place(board, contract)
    a, b = sorted(plan.poses, key=lambda p: p.designator)
    assert 4 <= b.x_mm - a.x_mm <= 6 and a.y_mm == b.y_mm
    assert (b.angle_deg - a.angle_deg) % 360 == 180
    assert evaluation(report, "mirror").status == "SATISFIED"
    b.angle_deg = a.angle_deg
    assert evaluation(audit_board_v2(board, plan, contract=contract), "mirror").status == "VIOLATED"
    b.angle_deg += 180
    b.x_mm = a.x_mm + 8
    assert evaluation(audit_board_v2(board, plan, contract=contract), "mirror").status == "VIOLATED"


def test_explicit_partial_slots_preserve_centroid_and_free_rotations():
    parts = [part(ref, 5, 5) for ref in "ABC"]
    for k, p in enumerate(parts):
        p.angle_deg = 90*k
    array = SymmetryArray(intent_id="slots", pattern="grid", members=list("ABC"), rows=2, cols=2,
                          orientation_mode="free", layout_slots=[(1, 1), (0, 0), (1, 0)],
                          pitch_x_mm=6, pitch_y_mm=6, tolerance_mm=0, strength="H1")
    locked = [dict(comp_ref=ref, allowed_rotation=False) for ref in "ABC"]
    plan, report = place(board_of(*parts), Contractv2(intents=[array], mobility_policies=locked))
    a, b, c = sorted(plan.poses, key=lambda p: p.designator)
    assert (a.angle_deg, b.angle_deg, c.angle_deg) == (0, 90, 180)
    assert (a.x_mm - b.x_mm, a.y_mm - b.y_mm, c.x_mm - b.x_mm, c.y_mm - b.y_mm) == (6, 6, 6, 0)
    assert evaluation(report, "slots").status == "SATISFIED"


AREA = BBox2D.from_bounds((2, 2, 10, 10))
CONTACTS = [(-.6, -.4), (-.6, .4)]


@pytest.mark.parametrize("relation,params,wrong", [
    ("near", dict(max_dist_mm=5), (4, 12)),
    ("near", dict(max_dist_mm=5, metric="euclidean_center"), (4, 12)),
    ("near", dict(max_dist_mm=5, metric="pad_to_pad_l1", subject_pin="1", object_pin="2"), (4, 12)),
    ("separate", dict(min_dist_mm=4, metric="linf_edge"), (9, 12)),
    ("inside", dict(object_refs=[], region_bbox=AREA), (16, 12)),
    ("outside", dict(object_refs=[], region_bbox=AREA), (4, 4)),
    ("side_of", dict(axis="RIGHT", min_dist_mm=2), (4, 12)),
    ("face_towards", {}, (17, 12)),
    ("between", dict(object_refs=["B", "C"], axis="X"), (4, 12)),
    ("ordered_path", dict(subject_refs=["A", "B", "C"], object_refs=[], min_dist_mm=3), (16, 12)),
    ("align", dict(subject_refs=["A", "B"], object_refs=[], axis="X", tolerance_mm=0), (4, 6)),
    ("align", dict(subject_refs=["A", "B"], object_refs=[], axis="Y", tolerance_mm=0), (4, 6)),
    ("opposite_side", dict(object_refs=["B", "C"], axis="X"), (16, 12)),
    ("opposite_side", dict(axis="-Y"), (12, 6)),
])
def test_hard_spatial_relation_repairs_violated_source(relation, params, wrong):
    board = board_of(part("A", *wrong, pins=CONTACTS), part("B", 12, 12, pins=CONTACTS, locked=True),
                     part("C", 22, 12, locked=True))
    spec = dict(intent_id="relative", relation=relation, subject_refs=["A"], object_refs=["B"], strength="H1")
    contract = Contractv2(intents=[SpatialRelation(**(spec | params))])
    bad = evaluation(audit_board_v2(board, contract=contract), "relative")
    assert bad.status == "VIOLATED" and bad.residual_mm > 0 and bad.violated_refs
    plan, report = place(board, contract)
    good = evaluation(report, "relative")
    assert good.status == "SATISFIED" and good.residual_mm == pytest.approx(0)
    assert good.measured and good.target
    if relation == "align":
        # PCB align X fixes the X coordinate. Align Y fixes the Y coordinate.
        p = next(p for p in plan.poses if p.designator == "A")
        assert (p.x_mm if params["axis"] == "X" else p.y_mm) == 12


@pytest.mark.parametrize("metric,distance", [
    ("l1_center", 7), ("linf_center", 4), ("euclidean_center", 5),
    ("l1_edge", 3), ("linf_edge", 2), ("pad_to_pad_l1", 7.8),
    ("pad_to_pad_euclidean", (3**2 + 4.8**2)**.5),
])
def test_auditor_measures_exact_distance(metric, distance):
    board = board_of(part("A", 5, 5, pins=CONTACTS), part("B", 8, 9, pins=CONTACTS))
    pins = dict(subject_pin="1", object_pin="2") if metric.startswith("pad_to_pad") else {}
    relation = SpatialRelation(intent_id="distance", relation="near", subject_refs=["A"], object_refs=["B"],
                               metric=metric, max_dist_mm=1, **pins)
    item = evaluation(audit_board_v2(board, contract=Contractv2(intents=[relation])), "distance")
    assert item.status == "VIOLATED" and item.residual_mm == pytest.approx(distance - 1)


def test_exact_alignment_across_distinct_source_lattices():
    board = board_of(part("A", 3.032, 4), part("B", 10.067, 12, locked=True))
    rule = SpatialRelation(intent_id="column", relation="align", axis="X", tolerance_mm=0,
                           subject_refs=["A", "B"], strength="H1")
    plan, report = place(board, Contractv2(intents=[rule]))
    assert {p.x_mm for p in plan.poses} == {10.067}
    assert evaluation(report, "column").status == "SATISFIED"


def test_keepin_keepout_and_owner_exemptions():
    board = board_of(part("U1", 6, 8, locked=True), part("U2", 3, 8), part("U3", 9, 8, locked=True))
    regions = [
        RegionConstraint(intent_id="exclude", bbox=BBox2D.from_bounds((1, 4, 7.5, 12)), except_refs=["U1"]),
        RegionConstraint(intent_id="include", mode="keepin", target_refs=["U2"],
                         polygon_mm=[(15, 3), (21, 3), (21, 12), (15, 12)]),
        RegionConstraint(intent_id="owner", scope="component_bound", owner_ref="U1",
                         except_refs=["U3"], margin_mm=3),
    ]
    result = compile_intent_patch(board, Contractv2(), {"intents": [r.model_dump() for r in regions]})
    assert not result.errors
    contract = result.resolved_v2
    source = audit_board_v2(board, contract=contract)
    assert {v["comp_id"] for v in source.component_keepout_violations} == {"id-U2"}
    for region in regions:
        bad = evaluation(source, region.intent_id)
        assert bad.status == "VIOLATED" and bad.residual_mm > 0
    plan, report = place(board, contract)
    u2 = next(p for p in plan.poses if p.designator == "U2")
    assert 16 <= u2.x_mm <= 20 and 4 <= u2.y_mm <= 11
    assert all(evaluation(report, r.intent_id).status == "SATISFIED" for r in regions)


def test_native_geometry_exemption_and_exact_polygon():
    board = board_of(part("A", 4, 4, locked=True), part("B", 7, 4))
    board.geometry_regions.append(GeometryRegion(
        region_id="native", kind="keepout", layer_ids=[1], prohibit_types=["COMPONENT"],
        except_comp_ids=["id-A"], outer_ring_mm=[(1, 1), (1, 8), (10, 8), (10, 1)],
    ))
    assert {v["comp_id"] for v in audit_board_v2(board).component_keepout_violations} == {"id-B"}
    place(board, Contractv2())
    # Only the envelope overlaps B. The exact triangle is clear.
    region = RegionConstraint(intent_id="triangle", target_refs=["B"], polygon_mm=[(1, 1), (1, 8), (8, 1)])
    board.geometry_regions.clear()
    board.components[1].y_mm = 7
    assert evaluation(audit_board_v2(board, contract=Contractv2(intents=[region])), "triangle").status == "SATISFIED"


@pytest.mark.parametrize("strength", ["S1", "S2"])
def test_soft_keepin_moves_target_but_can_relax_for_locked_member(strength):
    board = board_of(part("A", 16, 16), part("B", 21, 16, locked=True))
    region = RegionConstraint(intent_id="soft", mode="keepin", bbox=AREA, strength=strength)
    ignored = RegionConstraint(intent_id="other-layer", bbox=AREA, layer_ids=[2])
    exempt = RegionConstraint(intent_id="exception", bbox=AREA, except_refs=["A"])
    contract = Contractv2(intents=[region, ignored, exempt])
    plan, report = place(board, contract)
    a = next(p for p in plan.poses if p.designator == "A")
    assert 3 <= a.x_mm <= 9 and 3 <= a.y_mm <= 9
    assert evaluation(report, "soft").status == "VIOLATED"
    for key in ("other-layer", "exception"):
        assert evaluation(report, key).status == "SATISFIED"


def test_outward_and_swept_access_are_audited_independently():
    port = part("J", 28, 9, pins=CONTACTS)
    blocker = part("B", 31, 9, bounds=(-.4, -.4, .4, .4))
    board = board_of(port, blocker)
    contract = Contractv2(spatial_locks=[dict(intent_id="mouth", comp_ref="J", lock_type="board_edge",
                                              facing="OUTWARD", edge="RIGHT", mating_clearance_mm=3)])
    # The source inset passes the source-relative lock. Only the swept plug hits B.
    blocked = audit_board_v2(board, contract=contract)
    assert not blocked.overlap_pairs and blocked.board_edge_violations == [port.id]
    assert evaluation(blocked, "mouth").status == "VIOLATED"
    p, b = map(ComponentPoseV2.from_component, (port, blocker))
    p.x_mm, b.y_mm = 31, 16
    plan = PlacementPlanV2(poses=[p, b])
    clear = audit_board_v2(board, plan, contract=contract)
    assert not clear.board_edge_violations and evaluation(clear, "mouth").status == "SATISFIED"
    plan.poses[0].angle_deg = 180
    inward = audit_board_v2(board, plan, contract=contract)
    assert inward.board_edge_violations == [port.id] and evaluation(inward, "mouth").status == "VIOLATED"


def test_legacy_evidence_opt_in_and_skew_status():
    board = board_of(part("A", 4, 6), part("B", 10, 6))
    contract = Contractv2(module_groups=[dict(pack_id="group", members=["A", "B"])])
    assert "intent_evaluations" not in audit_board_v2(board, contract=contract).model_dump()
    contract.layer_policy.intent_id = "layer"
    enabled = audit_board_v2(board, contract=contract)
    assert evaluation(enabled, "layer").status == "SATISFIED"
    assert len(enabled.intent_evaluations) >= 2
    contract = Contractv2(schema_version="2.1", diff_pairs=[dict(
        intent_id="skew", name="bus", positive_net="p", negative_net="n", max_skew_mm=.2,
    )])
    assert evaluation(audit_board_v2(board, contract=contract), "skew").status == "PARTIALLY_SATISFIED"


@pytest.mark.parametrize("metric,budget,expected", [
    ("trace_centerline_2d", 5, "SATISFIED"),
    ("trace_centerline_2d", 3, "VIOLATED"),
    ("delay_weighted", 5, "UNVERIFIED"),
])
def test_decoupling_geometry_is_distinct_from_route_evidence(metric, budget, expected):
    board = board_of(part("C1", 3, 4, pins=[(0, 0)]), part("U1", 7, 4, pins=[(0, 0)]))
    for comp in board.components:
        comp.pads[0].net = "supply"
    board.tracks.append(TrackV2(id="trace", net="supply", layer_id=1, width_mm=.2,
                               start_x_mm=3, start_y_mm=4, end_x_mm=7, end_y_mm=4))
    contract = Contractv2(length_metric=metric, decoupling=[dict(
        intent_id="bypass", cap_ref="C1", target_ic="U1", target_pin="1", power_net="supply",
        max_dist_mm=5, max_routed_len_mm=budget,
    )])
    item = evaluation(audit_board_v2(board, contract=contract), "bypass")
    assert item.status == expected and item.measured["geom_pass"]
    assert item.measured["length_uncertain"] == (expected == "UNVERIFIED")


def install_source_seed(monkeypatch, board):
    def misaligned_seed(*args, **kwargs):
        # A legal but deliberately unsatisfied seed isolates polish from seed quality.
        return {c.id: (c.x_mm, c.y_mm) for c in board.components}, {c.id: 0 for c in board.components}

    monkeypatch.setattr(cpsat_placer, "hierarchical_seed", misaligned_seed)


@pytest.mark.parametrize("strength", ["H1", "S1"])
def test_polish_retries_after_indirect_blocker_prevents_alignment(monkeypatch, strength):
    board = board_of(*(part(f"D{i}", 5 + 8*(i % 5), 5 + 8*(i // 5), pins=PINS, locked=i in (4, 15))
                       for i in range(25)), size=(45, 45))
    install_source_seed(monkeypatch, board)
    # Two independent alignments intersect precisely at D19. It is not a party to
    # either rule, and can only move after the initial macro pins are lifted.
    contract = Contractv2(intents=[
        SpatialRelation(intent_id=axis, relation="align", axis=axis, tolerance_mm=0,
                        strength=strength, subject_refs=["D0", peer])
        for axis, peer in (("X", "D4"), ("Y", "D15"))
    ])
    plan, report = place(board, contract, mode="fresh")
    assert all(evaluation(report, key).status == "SATISFIED" for key in ("X", "Y"))
    assert plan.metrics["frozen_comp_ids"] == [] and plan.metrics["frozen_by_solver"] == 0
    assert plan.metrics["global_infeasibility_proven"] is False
    d0 = next(p for p in plan.poses if p.designator == "D0")
    assert (d0.x_mm, d0.y_mm) == (37, 29)


@pytest.mark.parametrize("count", [60, 100, 200])
def test_polish_unfreezes_residual_members_and_attributes_frozen_macros(monkeypatch, count):
    board = board_of(*(part(f"D{i}", 5 + 8*(i % 20), 5 + 8*(i // 20), pins=PINS if i < 10 else CONTACTS)
                       for i in range(count)), size=(165, 90))
    affected = ["D0", "D1"]
    if count == 60:
        # D9 has no zone hint, but its nearest edge is only 1 mm from the target.
        board.components[9].x_mm, board.components[9].y_mm = 22, 35
        contract = Contractv2(zone_hints=[dict(intent_id="repair", hint_id="zone", targets=affected,
                                                zone_bbox=BBox2D.from_bounds((2, 30, 20, 40)))])
    elif count == 100:
        contract = Contractv2(intents=[SpatialRelation(intent_id="repair", relation="near", strength="H1",
                                                       subject_refs=["D0"], object_refs=["D1"], max_dist_mm=4)])
    else:
        affected.extend(["D2", "D3"])
        contract = Contractv2(intents=[SymmetryArray(
            intent_id="repair", strength="H1", pattern="grid", rows=2, cols=2,
            members=affected, pitch_x_mm=6, pitch_y_mm=6, tolerance_mm=0,
        )])

    install_source_seed(monkeypatch, board)
    plan, report = place(board, contract, mode="fresh", budget=8)
    assert plan.score_breakdown["placement_seconds"] < 8
    metrics = PlacementPlanV2.model_validate_json(plan.model_dump_json()).metrics
    assert metrics["polish_active"] is True and metrics["global_infeasibility_proven"] is False
    assert metrics["frozen_by_solver"] == len(metrics["frozen_comp_ids"]) > 0
    assert metrics["unfrozen_for_residuals"] >= len(affected)
    assert {"id-" + ref for ref in affected} <= set(metrics["unfrozen_comp_ids"])
    if count == 60:
        assert "id-D9" in metrics["unfrozen_comp_ids"]
    assert set(metrics["frozen_comp_ids"]).isdisjoint(metrics["unfrozen_comp_ids"])
    assert "repair" in metrics["residual_intent_ids"]
    item = evaluation(report, "repair")
    assert not item.frozen_by_solver and item.status == "SATISFIED"
