"""Engineering identities and native spacing rules across counterfactual trials."""

import pytest

from coopt_v2.eval import audit_board_v2
from coopt_v2.orchestrator.coopt_v2 import accepts_trial
from coopt_v2.protocol import BoardIRv2, Contractv2, DecouplingV2Constraint, TrackV2, ViaV2
from coopt_v2.protocol.rules import NativeRuleInventory, resolve_effective_rules
from test_phase2_planner import component
from test_phase5_waivers import waiver


@pytest.mark.parametrize("intent_id", ["", "supply-loop"])
def test_relaxation_preserves_identity_but_not_endpoint_substitution(intent_id):
    board = BoardIRv2(components=[component(ref, x, 2, [("VCC", 0)])
                                  for ref, x in [("C1", 2), ("U1", 4.3), ("U2", 7)]])
    pair = DecouplingV2Constraint(cap_ref="C1", target_ic="U1", target_pin="1",
                                  power_net="VCC", max_dist_mm=2, intent_id=intent_id)
    contract = Contractv2(decoupling=[pair])
    baseline = audit_board_v2(board, contract=contract)
    contract.equity_waivers.append(waiver("relax_decoupling_mm", "C1", delta_mm=.5))
    relaxed = audit_board_v2(board, contract=contract)
    old, new = baseline.decoupling_reports[0], relaxed.decoupling_reports[0]
    assert not old.geom_pass and new.geom_pass
    assert old.constraint_id == new.constraint_id
    assert old.parameter_digest != new.parameter_digest
    assert accepts_trial(baseline, relaxed).accepted
    pair.target_ic = "U2"
    swapped = audit_board_v2(board, contract=contract)
    if intent_id:
        assert new.constraint_id == intent_id
    else:
        assert swapped.decoupling_reports[0].constraint_id != new.constraint_id
    assert accepts_trial(relaxed, swapped).rejection_reason == "constraint_identity_changed"


@pytest.mark.parametrize("kind,floor", [("TRACK", .35), ("PAD", .4), ("VIA", .4)])
def test_native_spacing_only_for_generated_tracks(kind, floor):
    track = TrackV2(id="line", net="A", layer_id=1, width_mm=.2, start_x_mm=1,
                    start_y_mm=2, end_x_mm=5, end_y_mm=2)
    board = BoardIRv2(tracks=[track], default_clearance_mm=.1, default_track_width_mm=.09,
                      native_rules=NativeRuleInventory(native_track_mm=.35, native_contact_mm=.4))
    if kind == "TRACK":
        board.tracks.insert(0, track.model_copy(update=dict(id="other", net="B", start_y_mm=2.5, end_y_mm=2.5)))
    elif kind == "PAD":
        board.components.append(component("U1", 3, 2.5, [("B", 0)]))
    else:
        board.vias.append(ViaV2(id="via", net="B", x_mm=3, y_mm=2.7, drill_mm=.3, diameter_mm=.6))
    assert resolve_effective_rules(board, Contractv2()).fab_min_track_width_mm == .09
    assert not audit_board_v2(board).copper_clearance_violations
    track.ownership = "router_generated"
    violations = audit_board_v2(board).copper_clearance_violations
    assert [v["required_clearance_mm"] for v in violations] == [floor]


@pytest.mark.parametrize("strength,policy,allowed", [
    ("H0", {"allow": True}, False), ("H1", None, False),
    ("H1", {"allow": True, "max_extra_vias": 0}, False),
    ("H1", {"allowed_rules": ["allow_extra_diff_via"], "max_extra_vias": 1}, True),
    ("S1", None, True), ("S2", None, True),
])
def test_docket_and_compiler_agree(strength, policy, allowed):
    from coopt_v2.advisor.engine import _docket
    from coopt_v2.protocol import DiffPairV2Constraint
    from coopt_v2.waivers import effective_contract
    from test_phase5_advisor import witness

    board = BoardIRv2()
    pair = DiffPairV2Constraint(name="DP", positive_net="P", negative_net="N", max_vias=0,
                                strength=strength, relax_policy=policy)
    contract = Contractv2(diff_pairs=[pair])
    rule = "allow_extra_diff_via"
    options = _docket(board, contract, witness("P"), [], [])["allowed"]
    assert ("DP" in options.get(rule, [])) is allowed
    contract.equity_waivers.append(waiver(rule, "DP"))
    assert effective_contract(board, contract).diff_pairs[0].max_vias == int(allowed)


def test_a5_bound_coverage_per_layer_and_margin():
    from coopt_v2.protocol import PlacementPlanV2
    from test_phase2_planner import region

    owner = component("owner", 5, 5, [("A", 0)])
    # Two adjacent shapes fully cover one face. The other face needs enlargement.
    board = BoardIRv2(components=[owner], geometry_regions=[
        region(str(i), "keepout", left, 3, right, 7, bound_comp_id=owner.id,
               prohibit_types=["via"], layer_ids=[layer])
        for i, (left, right, layer) in enumerate([(3, 5, 1), (5, 7, 1), (4.8, 5.2, 2)])
    ])
    contract = Contractv2(component_keepouts=[dict(comp_ref=owner.id, margin_mm=1, prohibit_types=["VIA"])])
    placed = board.with_placed_regions(PlacementPlanV2.from_board(board), contract)
    extra, = placed.geometry_regions[3:]
    assert extra.layer_ids == [2]
    x, y, u, v = owner.courtyard_bbox.bounds
    assert extra.polygon.bounds == pytest.approx((4 + x, 4 + y, 6 + u, 6 + v))


def test_a5_component_exclusion_only_exempts_owner():
    from coopt_v2.protocol import PlacementPlanV2

    board = BoardIRv2(components=[component(ref, x, 2, [("A", 0)]) for ref, x in [("owner", 2), ("other", 3)]])
    contract = Contractv2(component_keepouts=[dict(comp_ref="owner", margin_mm=1, prohibit_types=["COMPONENT"])])
    placed = board.with_placed_regions(PlacementPlanV2.from_board(board), contract)
    assert audit_board_v2(placed).component_keepout_violations == [
        dict(comp_id="other", region_id="cpco_ko_owner")]


@pytest.mark.parametrize("flag,via,track", [("Copper", True, True), ("via", False, True), ("track", True, False)])
def test_a5_stitch_operations(flag, via, track):
    from shapely.geometry import Point
    from coopt_v2.adapters.stitching import _Layout
    from coopt_v2.protocol import BBox2D, RoutingResultV2
    from test_phase2_planner import region

    board = BoardIRv2(board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)),
                      geometry_regions=[region("zone", "keepout", 4, 4, 6, 6, prohibit_types=[flag])])
    contract = Contractv2()
    layout = _Layout(board, {}, RoutingResultV2(), contract, "GND",
                     resolve_effective_rules(board, contract), (.6, .3))
    assert layout.via_zone.covers(Point(5, 5)) == via
    assert layout.safe_zone(.1, 1).covers(Point(5, 5)) == track


@pytest.mark.parametrize("label,reason,expected", [
    ("Antenna", "antenna", False), ("Antenna 433 MHz", "", False),
    ("Crystal 16 MHz", "", True), ("", "crystal_copper_keepout", True),
])
def test_a8a_guard_target(label, reason, expected):
    from cpco.eprj3.stream import RecordStream
    from coopt_v2.adapters.stitching import insert_crystal_guards
    from coopt_v2.protocol import BBox2D, PlacementPlanV2, RoutingResultV2

    owner = component("part", 8, 8, [("A", -.5), ("B", .5)])
    owner.device_title = label
    board = BoardIRv2(components=[owner], board_outline_bbox=BBox2D.from_bounds((0, 0, 16, 16)),
                      plane_layer_nets={1: "GND", 2: "GND"})
    contract = Contractv2(component_keepouts=[dict(comp_ref=owner.id, margin_mm=1, reason=reason)])
    routing = RoutingResultV2(tracks=[TrackV2(id="line", net="A", layer_id=1, width_mm=.2,
                                              start_x_mm=2, start_y_mm=2, end_x_mm=4, end_y_mm=2)])
    stream = RecordStream.parse('{"type":"DOCHEAD","id":""}||{"docType":"PCB","uuid":"pcb"}|\n')
    count = insert_crystal_guards(stream, 0, board, PlacementPlanV2.from_board(board), routing, contract)
    assert bool(count) == expected
    assert any(r.id.startswith("cpco_cg_v_") for r in stream.records) == expected
    assert any(r.id.startswith("cpco_cg_t_") for r in stream.records) == expected


def test_a8b_only_fixed_barriers_support_permanent_cuts():
    from coopt_v2.planner.channel_graph import build_channel_graph
    from coopt_v2.placer.scoped_master_slave import proven_cuts
    from coopt_v2.protocol import PlacementPlanV2
    from test_phase2_planner import region

    owner = component("owner", 5, 5, [])
    board = BoardIRv2(components=[component("left", 2, 3, [("signal", 0)], fixed=True),
                                  component("right", 8, 3, [("signal", 0)], fixed=True), owner],
                      geometry_regions=[region("outline", "board_outline", 0, 0, 10, 6),
                                        region("upper", "keepout", 4, 3, 6, 7),
                                        region("lower", "keepout", 4, -1, 6, 3, bound_comp_id=owner.id)])
    plan, contract = PlacementPlanV2.from_board(board), Contractv2()
    # An independent station remains at the same x even after removing the moving barrier.
    assert not build_channel_graph(board, plan, contract).proofs
    owner.locked = True
    proofs = build_channel_graph(board, plan, contract).proofs
    cut, = proven_cuts(board, plan, proofs, [], contract)
    assert cut.rule_digest == resolve_effective_rules(board, contract).effective_rule_digest
    assert cut.dependent_comp_poses[owner.id] == (5, 5, 0)
    owner.x_mm += 1
    assert not list(proven_cuts(board, plan, proofs, [], contract))
    owner.x_mm -= 1
    board.geometry_regions.pop()
    assert not list(proven_cuts(board, plan, proofs, [], contract))


def test_a8b_stale_cut_does_not_prune_cpsat():
    from coopt_v2.placer import CPSATPlacementEngineV2
    from coopt_v2.planner.placement import PlacementScorer
    from coopt_v2.protocol import BBox2D, BendersCut, ConflictWitness, PlacementPlanV2, PlacementRequestV2
    from coopt_v2.protocol.constraints import MobilityPolicy
    from test_phase2_planner import region

    board = BoardIRv2(components=[component("A", 2, 2, []), component("B", 6, 2, [], fixed=True)],
                      geometry_regions=[region("outline", "board_outline", 0, 0, 8, 4)])
    plan, contract = PlacementPlanV2.from_board(board), Contractv2()
    contract.mobility_policies.append(MobilityPolicy(comp_ref="A", allowed_rotation=False))
    window = BBox2D.from_bounds((1, 1, 3, 3))
    witness = ConflictWitness(witness_id="proof", kind="channel_overflow", region_bbox=window,
                              evidence_level="CAPACITY_CUT_PROOF", blocking_comp_ids=["A"])
    cut = BendersCut(cut_id="cut", witness=witness, dependent_comp_poses={"B": (6, 2, 0)},
                     rule_digest=resolve_effective_rules(board, contract).effective_rule_digest)
    request = PlacementRequestV2(board=board, contract=contract, previous_placement=plan,
                                 local_window=window, benders_cuts=[cut])
    assert not PlacementScorer(request).legal(plan)
    board.default_track_width_mm = .09
    assert cut.rule_digest != resolve_effective_rules(board, contract).effective_rule_digest
    assert PlacementScorer(request).legal(plan)
    assert CPSATPlacementEngineV2().place(request).poses == plan.poses


@pytest.mark.parametrize("perturb", [False, True])
def test_a2_large_seed_respects_zones_and_releases_violations(monkeypatch, perturb):
    from coopt_v2.placer import cpsat_placer as cp
    from coopt_v2.protocol import BBox2D, ModuleGroupV2, PlacementRequestV2, ZoneHint

    parts = [component(f"M{i:02}", 3+i, 3, [("", -.9), ("", -.3), ("", .3), ("", .9)])
             for i in range(24)]
    board = BoardIRv2(components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, 60, 40)))
    group = ModuleGroupV2(pack_id="cluster", members=["M02", "M03"], anchor_ref="M02",
                          template_offsets_mm={"M02": (0, 0, 0), "M03": (4, 0, 90)})
    zone = ZoneHint(hint_id="thermal", targets=["M00"], preferred_zone="EAST",
                    zone_bbox=BBox2D.from_bounds((40, 5, 55, 35)), repel_from=["M01"], min_separation_mm=8.)
    contract = Contractv2(module_groups=[group], zone_hints=[zone])
    original = cp.hierarchical_seed
    seen = []

    def seed_for_test(*args, **kwargs):
        sites, turns = original(*args, **kwargs)
        assert len(sites) == len(turns) == 24
        assert sites["M00"][0] >= 40
        assert max(abs(a-b) for a, b in zip(sites["M00"], sites["M01"])) >= 8
        dx, dy = cp._turns(4, 0)[turns["M02"]]
        x, y = sites["M02"]
        assert sites["M03"] == pytest.approx((x+dx, y+dy))
        assert turns["M02"] == turns["M03"]
        seen.append(True)
        if perturb:
            sites.update(M00=(5., 5.), M01=(8., 5.))
        return sites, turns

    monkeypatch.setattr(cp, "hierarchical_seed", seed_for_test)
    plan = cp.CPSATPlacementEngineV2().place(PlacementRequestV2(board=board, contract=contract, mode="fresh"))
    assert seen
    assert plan.metrics["frozen_by_solver"] == (21 if perturb else 23)
    assert plan.metrics["unfrozen_for_residuals"] == (2 if perturb else 0)
    assert next(p.x_mm for p in plan.poses if p.comp_id == "M00") >= 40


def test_a2_electrical_residuals_release_both_partners():
    from coopt_v2.placer import cpsat_placer as cp
    from test_phase2_planner import pair

    a = component("A", 2, 3, [("P", -.35), ("N", .35)])
    b = component("B", 8, 3, [("P", .35), ("N", -.35)])
    board = BoardIRv2(components=[a, b])
    blocks = [cp._Block(i, {i: (0, 0)}, False, True) for i in "AB"]
    sites = {"A": (2, 3), "B": (8, 3)}
    cap = DecouplingV2Constraint(cap_ref="A", target_ic="B", target_pin="1", power_net="P", max_dist_mm=2)
    for contract in (Contractv2(diff_pairs=[pair(a, b)]), Contractv2(decoupling=[cap])):
        dirty, electrical = cp._seed_intent_residuals(board, contract, blocks, sites, dict.fromkeys(sites, 0),
                                                      dict.fromkeys(sites, "TOP"), cp.component_refs(board))
        assert dirty == electrical == {"A", "B"}


def test_a2_large_satisfied_macros_keep_fast_polish(monkeypatch):
    from coopt_v2.placer import cpsat_placer as cp
    from coopt_v2.protocol import AnchorHintV2, BBox2D, PlacementRequestV2, ZoneHint

    parts = [component(f"M{i}", 2+i, 4, [("", -.9), ("", -.3), ("", .3), ("", .9)])
             for i in range(64)]
    board = BoardIRv2(components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, 80, 60)))
    hint = AnchorHintV2(comp_ref="M0", x_mm=60, y_mm=30, radius_mm=1)
    zone = ZoneHint(hint_id="east", targets=["M0"], preferred_zone="EAST")
    request = PlacementRequestV2(board=board, contract=Contractv2(anchor_hints=[hint], zone_hints=[zone]),
                                 mode="fresh")

    def unexpected(*args, **kwargs):
        pytest.fail("Satisfied macros should retain the fast polish path")

    monkeypatch.setattr(cp, "_refine_electrical", unexpected)
    engine = cp.CPSATPlacementEngineV2()
    first = engine.place(request)
    assert first.metrics == {"frozen_by_solver": 63, "unfrozen_for_residuals": 0}
    assert first.poses == engine.place(request).poses


def test_a2_impossible_rigid_envelope_falls_back():
    from shapely.geometry import box
    from coopt_v2.placer import cpsat_placer as cp
    from coopt_v2.protocol import PlacementRequestV2

    parts = [component(i, 2, 2, []) for i in "AB"]
    board = BoardIRv2(components=parts)
    scorer = cp.PlacementScorer(PlacementRequestV2(board=board, contract=Contractv2()))
    variants = {c.id: cp._rotated_bounds(c.courtyard_bbox.bounds) for c in parts}
    for distance in (0, 20):
        block = cp._Block("A", {"A": (0, 0), "B": (distance, 0)}, False, True)
        assert cp.hierarchical_seed(scorer, [block], {c.id: c for c in parts}, cp.pose_map(board, None),
                                    {"A": "TOP", "B": "TOP"}, box(0, 0, 10, 10), [], variants,
                                    {}, {}, {}) == ({}, {})
