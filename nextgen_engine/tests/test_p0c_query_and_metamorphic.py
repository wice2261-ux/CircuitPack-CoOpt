"""P0-C3 engineering queries and transformation-invariant placement checks."""
from math import dist

import pytest

from coopt_v2.query import EngineeringQueryService, EngineeringSession
from coopt_v2.protocol.feedback import ConflictWitness

from coopt_v2._geometry import pad_center_world
from coopt_v2.adapters.intent_compiler import compile_intent_patch
from coopt_v2.eval import audit_board_v2
from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, Contractv2, IntentEvaluation, PlacementPlanV2, PlacementRequestV2, RoutingOutputV2,
    RegionConstraint, RoutingResultV2, SpatialRelation, SymmetryArray, TrackV2,
)


def _part(ref, x, y, pins=(), *, half_width=1, angle=0, locked=False):
    w = half_width
    return ComponentV2(
        id=f"id-{ref}", designator=ref, x_mm=x, y_mm=y, angle_deg=angle, locked=locked,
        courtyard_polygon_mm=[(-w, -1), (-w, 1), (w, 1), (w, -1)],
        pads=[dict(pad_id=f"{ref}-{pin}", pad_number=pin, net="VDD", rel_x_mm=u,
                   width_mm=.3, height_mm=.3) for pin, u in pins],
    )


def _solve_and_audit(board, patch):
    result = compile_intent_patch(board, Contractv2(), patch)
    assert not result.errors, result.errors
    contract = result.resolved_v2
    assert contract.preserve_schematic_pins
    plan = CPSATPlacementEngineV2().place(PlacementRequestV2(
        board=board, contract=contract, mode="fresh", time_budget_s=3,
    ))
    poses = {p.comp_id: p for p in plan.poses}
    pads = {(c.id, pad.pad_id): pad for c in board.components for pad in c.pads}

    def point(endpoint):
        pad = pads[endpoint.comp_id, endpoint.pad_id]
        return pad_center_world(pad, poses[endpoint.comp_id])

    # A synthetic straight trace between the actual solved pads gives the independent
    # auditor measurable copper for every budget. Placement alone cannot prove length.
    routing = RoutingResultV2()
    for rule in contract.decoupling:
        a, b = point(rule.cap_endpoint), point(rule.target_endpoint)
        routing.tracks.append(TrackV2(
            id=rule.intent_id, layer_id=1, net=rule.power_net, width_mm=.2,
            start_x_mm=a.x, start_y_mm=a.y, end_x_mm=b.x, end_y_mm=b.y,
        ))
    report = audit_board_v2(board, plan, routing, contract)
    assert report.pin_net_invariant and not report.overlap_pairs
    assert not report.out_of_board_comps and not report.component_keepout_violations
    assert report.intent_evaluations
    for item in report.intent_evaluations:
        assert item.status == "SATISFIED", item
        assert "independent_auditor" in item.consumers
    return contract, {p.designator: p for p in plan.poses}, report


def test_three_supply_pins_exact_binding_and_length_budget():
    board = BoardIRv2(board_outline_bbox=BBox2D.from_bounds((0, 0, 32, 24)), components=[
        _part("U1", 16, 12, [("10", 3.5), ("2", -3.5), ("1", 0)], half_width=4, locked=True),
        _part("C1", 4, 4, [("1", 0)]), _part("C2", 28, 20, [("1", 0)]),
    ])
    # Distinguish natural order from both file order and lexicographic order.
    auto = {"decoupling": [dict(cap_ref="C1", target_ic="U1", power_net="VDD")]}
    subset = board.model_copy(deep=True)
    subset.components[0].pads.pop()
    for source, first in [(board, "1"), (subset, "2")]:
        result = compile_intent_patch(source, Contractv2(), auto)
        assert not result.errors and result.receipts[0].warnings
        assert result.resolved_v2.decoupling[0].target_endpoint.pad_number == first

    contract, poses, report = _solve_and_audit(board, dict(
        decoupling=[dict(intent_id="bypass", cap_ref="C1", target_ic="U1", target_pin="10",
                         power_net="VDD", max_dist_mm=2.5, strength="H1")],
        length_budgets=[dict(intent_id="wire", source_ref="C2", source_pin="1", target_ref="U1",
                             target_pin="2", net="VDD", max_routed_len_mm=3, max_dist_mm=2.5, strength="H1")],
    ))
    assert {r.intent_id for r in report.intent_evaluations} >= {"wire", "bypass"}
    for rule, audit in zip(contract.decoupling, report.decoupling_reports, strict=True):
        pin, x = {"C1": ("10", 19.5), "C2": ("2", 12.5)}[rule.cap_ref]
        assert rule.target_pin == rule.target_endpoint.pad_number == audit.target_pin == pin
        assert rule.target_endpoint.pad_id == f"U1-{pin}"
        pose = poses[rule.cap_ref]
        distance = dist((pose.x_mm, pose.y_mm), (x, 12))
        assert audit.pad_geom_dist_mm == pytest.approx(distance)
        assert distance <= 2.5 and audit.geom_pass and audit.routed_pass


def _array_case(transform):
    rotated = transform == "rotate"
    refs = ["S_A", "S_B", "S_C", "S_D", "CAP_Z"] if transform == "rename" else [
        "U1", "U2", "U3", "U4", "C1",
    ]
    a, b, c, d, cap = refs

    def xy(x, y):
        if rotated:
            return 24 - y, x
        if transform == "translate":
            return x + 17.5, y - 11.25
        return x, y

    def box(x0, y0, x1, y1):
        xs, ys = zip(xy(x0, y0), xy(x1, y1))
        return BBox2D.from_bounds((min(xs), min(ys), max(xs), max(ys)))

    parts = [_part(ref, *xy(x, y), [("1", 0)], angle=90 if rotated else 0)
             for ref, (x, y) in zip(refs, [(8, 8), (15, 8), (9, 15), (16, 16), (26, 5)], strict=True)]
    common = dict(strength="H1", object_refs=[a])
    intents = [
        SymmetryArray(intent_id="grid", strength="H1", members=refs[:4], rows=2, cols=2,
                      pattern="grid", pitch_x_mm=6, pitch_y_mm=6, tolerance_mm=0,
                      layout_slots=[(1, 0), (1, 1), (0, 0), (0, 1)] if rotated else None),
        SpatialRelation(intent_id="near", relation="near", subject_refs=[cap], max_dist_mm=4, **common),
        SpatialRelation(intent_id="gap", relation="separate", subject_refs=[d], metric="linf_center", min_dist_mm=5, **common),
        SpatialRelation(intent_id="side", relation="side_of", subject_refs=[b],
                        axis="+Y" if rotated else "+X", min_dist_mm=5, **common),
        RegionConstraint(intent_id="exclude", bbox=box(0, 0, 9, 9), except_refs=[a]),
    ]
    if transform == "shuffle":
        parts.reverse()
        intents.reverse()
    board = BoardIRv2(components=parts, board_outline_bbox=box(0, 0, 32, 24))
    patch = dict(intents=intents, decoupling=[dict(intent_id="bypass", cap_ref=cap, target_ic=a,
                 target_pin="1", power_net="VDD", strength="H1", max_dist_mm=3)])
    _, poses, report = _solve_and_audit(board, patch)
    evaluations = {item.intent_id: item for item in report.intent_evaluations}
    assert set(evaluations) >= {"grid", "near", "gap", "side", "exclude", "bypass"}
    centers = [(poses[ref].x_mm, poses[ref].y_mm) for ref in refs[:4]]
    distances = [dist(p, q) for i, p in enumerate(centers) for q in centers[i+1:]]
    return distances, {key: item.residual_mm for key, item in evaluations.items()}


@pytest.mark.parametrize("transform", ["translate", "rotate", "rename", "shuffle"])
def test_array_placement_metamorphic(transform):
    baseline, residuals = _array_case("baseline")
    actual, transformed = _array_case(transform)
    assert actual == pytest.approx(baseline)
    assert transformed == pytest.approx(residuals)


@pytest.fixture
def placement_query():
    board = BoardIRv2(board_outline_bbox=BBox2D.from_bounds((0, 0, 32, 24)), components=[
        _part("A", 4, 6, [("1", 0)]), _part("B", 16, 6, [("1", 0)]),
    ])
    contract = Contractv2(schema_version="2.1", intents=[
        SpatialRelation(intent_id="near", relation="near", subject_refs=["A"], object_refs=["B"],
                        metric="l1_center", max_dist_mm=5),
        RegionConstraint(intent_id="exclude", bbox=BBox2D.from_bounds((7, 11, 12, 16))),
    ])
    plan = PlacementPlanV2.from_board(board)
    plan.poses[0].x_mm = 5
    session = EngineeringSession.from_board(board, contract, placement=plan)

    def snapshot():
        return [m.model_dump_json() for m in (session.board, session.contract, session.placement)]

    before = snapshot()
    yield EngineeringQueryService(session).evaluate_placement
    assert snapshot() == before and session.audit is None


def test_rank_mating_orientation():
    port = _part("J", 31, 9, [("1", -.6), ("2", -.6)])
    port.pads[0].rel_y_mm, port.pads[1].rel_y_mm = -.4, .4
    board = BoardIRv2(board_outline_bbox=BBox2D.from_bounds((0, 0, 32, 24)), components=[port])
    contract = Contractv2(spatial_locks=[dict(comp_ref="J", lock_type="board_edge", edge="RIGHT",
                                             facing="OUTWARD", mating_clearance_mm=3)])
    query = EngineeringQueryService(EngineeringSession.from_board(board, contract))
    result = query.evaluate_placement("rank_orientations", comp_refs=["J"])
    trials = result.data["rankings"][0]["orientations"]
    assert {t["angle_deg"] for t in trials} == {0, 90, 180, 270}
    assert trials[0]["angle_deg"] == 0 and trials[0]["legal"] and trials[0]["mating_ok"]
    assert all(not t["legal"] and "mating" in t["rejection_reasons"] for t in trials[1:])


def test_pose_and_compare(placement_query):
    def pose(x, y=6, **kwargs):
        return [dict(comp_ref="A", x_mm=x, y_mm=y, **kwargs)]

    for coords, key in [((16, 6), "overlap_pairs"), ((-1, 6), "out_of_board_comps"),
                        ((9, 14), "component_keepout_violations")]:
        result = placement_query("preview_pose", poses=pose(*coords))
        assert result.evidence_level == "EXACT_GEOMETRY" and not result.data["legal"]
        assert result.data[key] and result.data["tier0_placement_defects"]
    assert any(e["intent_id"] == "near" and e["status"] == "VIOLATED" for e in result.data["intent_evaluations"])
    for invalid in [[], pose(7, angle_deg=45), pose(7, layer="inner"), [dict(comp_ref="X", x_mm=2, y_mm=3)]]:
        assert placement_query("preview_pose", poses=invalid).status == "error"
    result = placement_query("compare", candidate_b=pose(12))
    assert result.data["hpwl_delta_mm"] == -7
    assert result.data["intent_evaluations"]["improved"] == ["near"]
    assert len(result.data["moved_components"]) == 1
    assert placement_query("compare", candidate_a=pose(12), poses=pose(5)).data["hpwl_delta_mm"] == 7


def test_sketch_and_congestion(placement_query):
    patch = dict(intents=[dict(kind="spatial_relation", intent_id="align", relation="align",
                               axis="X", subject_refs=["A"], object_refs=["B"])])
    result = placement_query("preview_sketch", draft=patch, time_budget_s=3.)
    assert result.status == "ok", result.data
    assert result.data["receipts"][0]["status"] == "COMPILED"
    assert any(e["intent_id"] == "align" for e in result.data["intent_evaluations"])
    assert {"frozen_comp_ids", "unfrozen_comp_ids"} <= result.data["metrics"].keys()
    failed = placement_query("preview_sketch", draft={"base_revision": 999, **patch})
    assert failed.status == "error" and failed.data["errors"]
    tiny = placement_query("preview_sketch", time_budget_s=1e-8)
    assert tiny.status == "partial" and "preview_sketch_budget_exhausted" in tiny.unknowns
    assert tiny.data["global_infeasibility_proven"] is False
    grid = placement_query("congestion", bbox=[4, 4, 18, 8], limit=1)
    assert grid.truncated and grid.evidence_level == "HEURISTIC_ESTIMATE"
    assert grid.data["cells"][0]["demand_score"] == 2


def _space_service():

    parts = [ComponentV2(id=f"id{i}", designator=f"S{i}", x_mm=x, y_mm=y,
                         courtyard_polygon_mm=[(-1, -1), (-1, 1), (1, 1), (1, -1)])
             for i, (x, y) in enumerate([(2, 2), (6, 2), (2, 6), (6, 6)])]
    board = BoardIRv2(components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, 12, 10)))
    contract = Contractv2(module_groups=[dict(pack_id="sensors", members=[p.designator for p in parts])])
    return EngineeringQueryService(EngineeringSession.from_board(board, contract))


def test_fit_group_excludes_own_members_and_pages_rotations():
    query = _space_service().analyze_space
    args = dict(module_id="sensors", clearance_mm=.25, limit=1)
    page = query("fit_group", bbox=[1, 1, 7.5, 7.5], **args)
    assert page.data["fits"] and page.data["free_area_mm2"] == 6.5**2
    assert page.data["area_margin_ratio"] == 0
    assert page.data["candidate_regions"][0]["margin_x_mm"] == 0
    assert page.truncated and page.coverage.total == 2
    second = query("fit_group", bbox=[1, 1, 7.5, 7.5], cursor=page.next_cursor, **args)
    assert second.data["candidate_regions"][0]["rotation_deg"] == 90
    assert not query("fit_group", bbox=[1, 1, 5, 5], **args).data["fits"]


def test_fit_array_infers_grid_pitch_and_center_range():
    query = _space_service().analyze_space
    args = dict(comp_refs=["S0", "S1", "S2", "S3"], rows=2, clearance_mm=.5, pattern="grid")
    result = query("fit_array", **args).data
    assert result["fits"] and result["cols"] == 2
    assert result["min_feasible_pitch_mm"] == {"x": 2.5, "y": 2.5}
    site = result["candidate_sites"][0]
    assert site["center_range_bbox"] == [2.75, 2.75, 9.25, 7.25]
    assert site["recommended_center_mm"] == [6, 5]
    assert (site["max_feasible_pitch_x_mm"], site["max_feasible_pitch_y_mm"]) == (9, 7)
    assert not query("fit_array", pitch_x_mm=2, **args).data["fits"]
    assert query("fit_array", cols=1, **args).status == "error"
    assert query("fit_array", comp_refs=["S0", "id0"]).status == "error"


def _draft_board():
    parts = []
    for number, ref in enumerate(("U1", "U2", "C1")):
        nets = ["VDD", "plus", "minus"] if number < 2 else ["VDD", "GND"]
        parts.append(ComponentV2(
            id="id-" + ref, designator=ref, x_mm=4 + number * 5, y_mm=8,
            courtyard_polygon_mm=[(-1, -1), (-1, 1), (1, 1), (1, -1)],
            pads=[dict(pad_id=f"{ref}-{i}", pad_number=str(i), net=net, width_mm=.3, height_mm=.3)
                  for i, net in enumerate(nets, 1)]))
    return BoardIRv2(components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, 24, 16)))


def test_full_intent_draft_preview():
    board = _draft_board()
    session = EngineeringSession.from_board(board, Contractv2())
    check = EngineeringQueryService(session).validate_intent_draft
    bbox = BBox2D.from_bounds((1, 1, 3, 3)).model_dump()
    near = dict(kind="spatial_relation", intent_id="near", relation="near",
                subject_refs=["U1"], object_refs=["C1"], max_dist_mm=12)
    draft = dict(
        base_revision=session.revision, base_board_digest=session.board_digest, base_contract_digest=session.contract_digest,
        intents=[near, dict(kind="symmetry_array", pattern="linear", members=["U1", "U2"], pitch_x_mm=5),
                 dict(kind="region_constraint", bbox=bbox)],
        operations=[dict(op="add", section="mobility_policies", value=dict(comp_ref="U2", mode="free"))],
        layer_policy=dict(locked_layers={"U1": "TOP"}),
        spatial_locks=[dict(lock_type="forbid_zone", zone_bbox=bbox)],
        module_groups=[dict(pack_id="supply", members=["U1", "C1"], anchor_ref="U1", allow_rotation=False)],
        diff_pairs=[dict(name="pair", positive_net="plus", negative_net="minus", width_mm=.3, gap_mm=.3,
                         flow_chain=["U1", "U2"], max_skew_mm=.2)],
        decoupling=[dict(cap_ref="C1", target_ic="U1", target_pin="1", power_net="VDD")],
        length_budgets=[dict(source_ref="U1", target_ref="U2", source_pin="2", target_pin="2",
                             net="plus", max_routed_len_mm=15)],
        net_classes=[dict(name="power", nets=["VDD"], width_mm=.4, clearance_mm=.3, via_drill_mm=.35,
                          via_diameter_mm=.7, independent_branches=True)],
        zone_hints=[dict(hint_id="hint", targets=["U2"], preferred_zone="NORTH")],
        layer_policies=[dict(layer_id=2, net_filter=["plus"], route_track="forbid")],
        manufacturing=dict(profile_name="fab", copper_to_edge_mm=.4),
        named_fab_preset=dict(profile_name="preset", via_min_drill_mm=.3),
        run_policy=dict(placement_mode="fresh"),
    )
    data = check(draft).data
    assert data["valid"] and data["schema_version"] == "2.1", data
    assert {r["status"] for r in data["receipts"]} == {"COMPILED", "PARTIALLY_COMPILED"}
    assert {"length_budgets", "mobility_policies", "decoupling", "region_constraint",
            "spatial_relation", "symmetry_array"} <= {r["kind"] for r in data["receipts"]}
    stale = check(dict(draft, base_revision=99)).data
    assert not stale["valid"] and stale["conflicts"] and stale["receipts"][0]["status"] == "CONFLICTED"
    unsupported = check(dict(intents=[near, dict(kind="current_loop")])).data
    assert not unsupported["valid"] and {r["status"] for r in unsupported["receipts"]} == {"COMPILED", "UNSUPPORTED"}
    assert not check(dict(spatial_locks=[dict(lock_type="fixed", comp_ref="U1", edge_tolerance_mm="1")])).data["valid"]
    assert not session.contract.intents and session.contract.preserve_schematic_pins


def test_eval_trace_and_freeze_attribution():
    board = _draft_board()
    near = dict(kind="spatial_relation", intent_id="near", relation="near", strength="H1",
                subject_refs=["U1"], object_refs=["C1"], max_dist_mm=2)
    contract = Contractv2(schema_version="2.1", intents=[near])
    plan = PlacementPlanV2(metrics=dict(frozen_comp_ids=["id-U1"], unfrozen_comp_ids=["id-C1"], frozen_by_solver=1,
                                        residual_intent_ids=["near"], global_infeasibility_proven=True))
    session = EngineeringSession.from_board(board, contract, placement=plan)
    q = EngineeringQueryService(session).inspect_diagnostics
    residuals = q("residuals").data
    assert residuals["intent_evaluations"] and residuals["residual_intent_ids"] == ["near"]
    assert residuals["frozen_comp_ids"] == ["id-U1"] and residuals["unfrozen_comp_ids"] == ["id-C1"]
    for args in [dict(intent_id="near"), dict(comp_ref="U1")]:
        trace = q("explain_intent", **args)
        assert trace.data["status"] == "VIOLATED" and trace.data["residual_mm"] > 0
        assert trace.data["target"] and trace.data["measured"] and trace.data["violated_refs"]
        assert "independent_auditor" in trace.data["consumers"]
        assert trace.data["frozen_by_solver"] == ["id-U1"]
        assert "solver_freeze_count_only_no_component_attribution" not in trace.unknowns
    audit = session.ensure_audit().model_copy(deep=True)
    for status in ("SATISFIED", "VIOLATED", "PARTIALLY_SATISFIED", "UNSUPPORTED", "UNVERIFIED", "CONFLICTED"):
        audit.intent_evaluations = [IntentEvaluation(intent_id="near", kind="spatial_relation", status=status)]
        child = EngineeringQueryService(session.with_snapshot(audit=audit))
        assert child.inspect_diagnostics("explain_intent", intent_id="near").data["status"] == status
    data = q("infeasible").data
    assert any(c["intent_id"] == "near" and c["strength"] == "H1" for c in data["conflict_cores"])
    assert "frozen_comp_ids" in data["non_global_causes"] and not data["global_infeasibility_proven"]


def test_conflict_cores_and_non_global_causes():
    board = _draft_board()
    contract = Contractv2(schema_version="2.1", layer_policy=dict(policy="top_only", locked_layers={"U2": "BOTTOM"}),
                          intents=[dict(kind="symmetry_array", intent_id="tight", members=["U1", "U2"],
                                        pattern="linear", pitch_x_mm=.1)])
    for cause in ("polish_active", "solver_timeout"):
        routing = RoutingOutputV2(result=RoutingResultV2.from_board(board))
        plan = PlacementPlanV2(metrics=dict(global_infeasibility_proven=True))
        if cause == "solver_timeout":
            routing.feedback.witnesses.append(ConflictWitness(
                witness_id="timeout", kind=cause, evidence_level="HEURISTIC_CONGESTION",
                region_bbox=board.board_outline_bbox))
        else:
            plan.metrics[cause] = True
        session = EngineeringSession.from_board(board, contract, placement=plan, routing=routing)
        data = EngineeringQueryService(session).inspect_diagnostics("infeasible").data
        assert not data["global_infeasibility_proven"] and cause in data["non_global_causes"]
        assert any(c["strength"] == "H0" and "pitch" in c["reason"] for c in data["conflict_cores"])
        assert any("BOTTOM" in c["reason"] for c in data["conflict_cores"])
