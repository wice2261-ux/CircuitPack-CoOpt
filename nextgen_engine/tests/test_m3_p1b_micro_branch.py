"""Milestone 3 P1-B local placement and bounded exploration regressions."""

from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import pytest
from shapely.geometry import box

from coopt_v2.adapters import load_board_v2
from coopt_v2.adapters.resolve import resolve_contract_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.orchestrator.coopt_v2 import (
    CoOptResult, CounterfactualOrchestratorV2, Trial, colliding_routing_nets, eligible_edge_passives,
)
from coopt_v2.placer import CPSATPlacementEngineV2
from coopt_v2.placer.micro_perturb import diagnose_bottleneck, micro_perturb_trials, solve_min_norm_2d
from coopt_v2.planner.channel_graph import build_channel_graph, price_channel_congestion
from coopt_v2.planner.placement import (
    PlacementScorer, PortChannelPlacerV2, fixed_components, movable_blocks, pose_map, rotate_component, translate,
)
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, Contractv2, GeometryRegion, PadV2, PlacementPlanV2, PlacementRequestV2,
    ConflictWitness, EngineCapabilities, Feedbackv2, MobilityPolicy, RoutingOutputV2, RoutingResultV2, TrackV2,
    ModuleGroupV2, TypedEndpointRef, ViaV2, resolve_mobility_policies,
)


def test_window_speed_on_saved_layout():
    snapshot = Path(__file__).resolve().parents[1] / "work_temp/phase4/reference/winner.epcb2"
    if not snapshot.is_file():
        pytest.skip("The standalone Phase 4 layout is unavailable")
    board = load_board_v2(snapshot)
    plan, contract = PlacementPlanV2.from_board(board), Contractv2()
    x, y = median(p.x_mm for p in plan.poses), median(p.y_mm for p in plan.poses)
    window = BBox2D.from_bounds((x - 6, y - 6, x + 6, y + 6))
    start = perf_counter()
    full = build_channel_graph(board, plan, contract)
    elapsed = perf_counter() - start
    start = perf_counter()
    local = build_channel_graph(board, plan, contract, window=window)
    assert perf_counter() - start < elapsed * .65
    assert local.portals and local.demands and 0 < len(local.edges) < len(full.edges)


def test_window_keeps_physical_lattice_portals_and_overflow():
    # Four-layer, 61-component workload, independent of external project paths.
    outer = BoardIRv2().active_copper_layers
    layers = [outer[0], max(outer) + 1, max(outer) + 2, outer[-1]]
    positions = [(9, 11), (21, 11)] + [(30 + (i % 8) * 4, 4 + (i // 8) * 5) for i in range(59)]
    components = [
        ComponentV2(id=str(i), designator=f"terminal-{i}", x_mm=x, y_mm=y, pads=[
            PadV2(pad_number=str(i), net=f"signal-{i // 2}", width_mm=.2, height_mm=.2)
        ]) for i, (x, y) in enumerate(positions)
    ]
    board = BoardIRv2(active_copper_layers=layers, components=components, geometry_regions=[
        GeometryRegion(region_id="outline", kind="board_outline", outer_ring_mm=[(0, 0), (64, 0), (64, 48), (0, 48)]),
        GeometryRegion(region_id="separator", kind="keepout", prohibit_types=["COPPER"],
                       outer_ring_mm=[(14, -1), (16, -1), (16, 49), (14, 49)]),
    ])
    plan, contract = PlacementPlanV2.from_board(board), Contractv2()
    window = BBox2D.from_bounds((7.1, 6.2, 23.3, 15.8))
    start = perf_counter()
    full = build_channel_graph(board, plan, contract)
    elapsed = perf_counter() - start
    start = perf_counter()
    local = build_channel_graph(board, plan, contract, window=window)
    assert perf_counter() - start < elapsed * .65
    assert set(local.courtyards) == {c.id for c in components[:2]}
    assert local.portals and set(local.portals) <= set(full.portals)
    assert len(local.demands) == 1
    interior = [e for e in local.edges.values() if all(
        window.min_x_mm <= x <= window.max_x_mm and window.min_y_mm <= y <= window.max_y_mm
        for x, y, _ in (e.a, e.b))]
    assert any(e.layer_id is None for e in interior)
    assert any(e.layer_id is not None and not e.portal_net for e in interior)
    for edge in interior:
        assert edge.capacity_mm == pytest.approx(full.edges[edge.edge_id].capacity_mm)
    net = components[0].pads[0].net

    def deficit(graph):
        return sum(w.overflow_mm for w in price_channel_congestion(graph).witnesses if net in w.object_refs)

    expected = deficit(full)
    assert expected > 0 and deficit(local) == pytest.approx(expected)
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract, target_nets=[net]))
    assert scorer.channel_score(plan, window) == pytest.approx(expected)
    assert scorer.channel_score(plan, BBox2D.from_bounds((70, 70, 80, 80))) == 0
    assert scorer.channel_score(plan) == pytest.approx(expected)


@pytest.mark.parametrize("route_open, budget, success", [(True, 6, True), (False, 6, False), (True, 1, False)])
def test_coupled_corridor_branch(route_open, budget, success):
    # Both independent shutters have to clear the only straight track escape.
    signal = "crossing"
    launches = [ComponentV2(id=name, designator=name, locked=True, x_mm=x, y_mm=3,
                            pads=[PadV2(pad_number="contact", net=signal, width_mm=.2, height_mm=.2)])
                for name, x in (("left", .55), ("right", 5.45))]
    gates = [ComponentV2(id=name, designator=name, x_mm=x, y_mm=3.1,
                         pads=[PadV2(pad_number="land", net=name, width_mm=.3, height_mm=.3)])
             for name, x in (("near", 2), ("far", 4))]
    board = BoardIRv2(components=launches + gates, board_outline_bbox=BBox2D.from_bounds((0, 0, 6, 6)),
                      geometry_regions=[GeometryRegion(region_id=str(y), kind="keepout", prohibit_types=["TRACK"],
                                                       outer_ring_mm=list(box(0, y, 6, v).exterior.coords))
                                        for y, v in [(0, 2.65), (3.35, 6)]])
    contract = Contractv2(mobility_policies=[MobilityPolicy(comp_ref=g.id, allowed_rotation=False, max_drift_mm=.6)
                                             for g in gates])
    initial = PlacementPlanV2.from_board(board)
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract, target_nets=[signal]))
    baseline = audit_board_v2(board, initial, RoutingResultV2(), contract, target_nets=[signal])
    track = TrackV2(id="span", net=signal, layer_id=launches[0].layer_id, width_mm=board.default_track_width_mm,
                    start_x_mm=launches[0].x_mm, end_x_mm=launches[1].x_mm, start_y_mm=3, end_y_mm=3)
    connected = RoutingResultV2(tracks=[track])
    for gate in gates:
        single = translate(initial, {gate.id}, 0, .55)
        assert scorer.channel_score(single) < scorer.channel_score(initial) - .05
        assert audit_board_v2(board, single, connected, contract, target_nets=[signal]).copper_clearance_violations

    def blocked(gate):
        return ConflictWitness(witness_id=gate.id, kind="unconnected_endpoint", object_refs=[signal],
                               evidence_level="OBSERVED_GEOM_VIOLATION", blocking_comp_ids=[gate.id],
                               region_bbox=BBox2D.from_bounds((gate.x_mm, 3, gate.x_mm, 3)))

    original = RoutingOutputV2(result=RoutingResultV2(), feedback=Feedbackv2(witnesses=[blocked(gates[0])]))
    calls = []

    class StraightRouter:
        def describe(self):
            return EngineCapabilities(engine_name="straight", engine_version="1", role="routing",
                                      supports_local_window=True, supports_polygon_regions=True,
                                      semantic_capabilities=["certain_connectivity.v1", "length_metric.trace_2d.v1"])

        def route(self, request):
            calls.append(request)
            poses = pose_map(board, request.placement)
            remaining = [g for g in gates if poses[g.id].y_mm < 3.6]
            if not remaining and route_open:
                return RoutingOutputV2(result=connected)
            return RoutingOutputV2(result=RoutingResultV2(engine_name="partial"),
                                   feedback=Feedbackv2(witnesses=[blocked(g) for g in remaining]))

    class KeepSeed(PortChannelPlacerV2):
        def place(self, request):
            return request.previous_placement

    result = CounterfactualOrchestratorV2(StraightRouter(), KeepSeed(), rounds=1).run(
        board, contract, initial, initial_routing=original, initial_audit=baseline,
        source_audit=baseline, trial_budget=budget, target_nets=[signal])
    assert result.working_branch is result.solution_states()["working_branch"] is None
    assert len(calls) == len(result.trials) <= budget
    assert all(0 < r.time_budget_s <= 2 for r in calls)
    depth2 = [i for i, t in enumerate(result.trials) if t["working_branch_depth"] == 2]
    assert result.solution_states()["depth_two_trials"] == len(depth2)
    if budget == 1:
        assert not depth2 and len(calls) == 1
    else:
        assert 1 <= len(depth2) <= 2
        seed = result.trials[result.trials[depth2[0]]["parent_trial_index"]]
        assert not seed["accepted"] and seed["working_branch_depth"] == 1
        assert seed["action"] == "micro_perturb_2d"
        assert calls[depth2[0]].previous_routing.engine_name == "partial"
        assert result.trials[depth2[0]]["action"] == "micro_perturb_2d"
    if success:
        assert result.trials[-1]["accepted"] and result.trials[-1]["working_branch_depth"] == 2
        assert result.audit.certain_connected_endpoints == result.audit.total_endpoints == 2
        assert result.audit.lexicographic_key()[:2] == (0, 0)
    else:
        assert not any(t["accepted"] for t in result.trials)
        assert result.best_safe_partial.placement == initial
        assert result.best_safe_partial.routing is original
        assert result.best_safe_partial.audit is baseline


def test_policies_override_hull_and_passive_fallback():
    parts = [
        ComponentV2(id=key, designator=label, x_mm=x, y_mm=y)
        for key, label, x, y in (
            ("anchor", "core", 2, 2), ("edge", "R1", 8, 2), ("right", "right", 8, 8),
            ("left", "left", 2, 8), ("inside", "X99", 5, 4), ("rigid", "C7", 5, 2),
        )
    ]
    board = BoardIRv2(components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    group = ModuleGroupV2(pack_id="concave", members=[c.designator for c in parts],
                          anchor_ref=parts[0].designator, template_offsets_mm={
                              c.designator: (c.x_mm - 2, c.y_mm - 2, 0) for c in parts
                          })
    witness = ConflictWitness(witness_id="gap", kind="channel_overflow", object_refs=[group.pack_id],
                              evidence_level="HEURISTIC_CONGESTION", region_bbox=board.board_outline_bbox)
    contract = Contractv2(module_groups=[group])
    assert eligible_edge_passives(board, contract, witness, 2) == {"edge", "rigid"}
    contract.mobility_policies = [
        MobilityPolicy(comp_ref=parts[1].designator, mode="fixed"),
        MobilityPolicy(comp_ref=parts[4].designator, mode="elastic_member", max_drift_mm=.6),
        MobilityPolicy(comp_ref=parts[5].designator, mode="rigid_member"),
    ]
    resolved, warnings = resolve_contract_v2(board, contract)
    assert not warnings
    assert [p.comp_id for p in resolved.mobility_policies] == ["edge", "inside", "rigid"]
    assert not any(p.comp_id for p in contract.mobility_policies)
    assert resolve_mobility_policies(board, contract) == resolve_mobility_policies(board, resolved)
    assert fixed_components(board, contract) == {"edge"}
    unlocks = eligible_edge_passives(board, contract, witness, 2)
    assert unlocks == {"inside"}
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
    plan = PlacementPlanV2.from_board(board)
    for cid, distance, expected in (("inside", .6, True), ("inside", .61, False),
                                    ("edge", .2, False), ("rigid", .2, False)):
        trial = translate(plan, {cid}, 0, distance)
        requested = unlocks | {cid}
        assert scorer.legal(trial, requested) is expected
        audit = audit_board_v2(board, trial, contract=contract, rigid_edge_unlocks=requested)
        assert (audit.lexicographic_key()[:2] == (0, 0)) is expected


def test_policy_bounds_are_cumulative_and_shared_by_scorer_and_auditor():
    part = ComponentV2(id="movable", designator="subject", x_mm=4, y_mm=4)
    board = BoardIRv2(components=[part], board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    policy = MobilityPolicy(comp_ref=part.designator, max_drift_mm=1, allowed_rotation=False,
                            allowed_translation_region=BBox2D.from_bounds((3, 3, 4.5, 6)))
    contract = Contractv2(mobility_policies=[policy])
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
    assert list(movable_blocks(board, contract)) == [(None, {part.id})]
    assert not scorer.rotation_allowed({part.id})
    assert scorer.legal(CPSATPlacementEngineV2().place(scorer.request))
    plan = PlacementPlanV2.from_board(board)
    first = translate(plan, {part.id}, 0, .6)
    assert scorer.legal(first)
    assert scorer.legal(translate(plan, {part.id}, .5, 0))
    for trial, reason in (
        (translate(first, {part.id}, 0, .6), "max_drift"),
        (translate(plan, {part.id}, .51, 0), "translation_region"),
        (rotate_component(plan, part.id, 90), "rotation_locked"),
    ):
        assert not scorer.legal(trial)
        audit = audit_board_v2(board, trial, contract=contract)
        assert [v["reason"] for v in audit.rigid_drift_violations] == [reason]
        assert audit.lexicographic_key()[:2] == (0, 1)


def test_rigid_member_without_offsets_requires_joint_motion():
    board = BoardIRv2(components=[
        ComponentV2(id="base", designator="pivot", x_mm=2, y_mm=2),
        ComponentV2(id="follower", designator="member", x_mm=4, y_mm=2),
    ])
    group = ModuleGroupV2(pack_id="pair", anchor_ref="pivot", members=["pivot", "member"])
    policy = MobilityPolicy(comp_ref="member", mode="rigid_member")
    contract = Contractv2(module_groups=[group], mobility_policies=[policy])
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
    plan = PlacementPlanV2.from_board(board)
    assert scorer.legal(translate(plan, {"base", "follower"}, 0, 1))
    assert not scorer.legal(translate(plan, {"follower"}, 0, 1), {"follower"})
    assert not scorer.legal(translate(plan, {"base"}, 0, 1))


def test_active_sets_and_disk():
    assert solve_min_norm_2d([], 0) == (0, 0)
    assert solve_min_norm_2d([(0, 0, 1)], 1) is None
    assert solve_min_norm_2d([((3, 4), 5)], 1) == pytest.approx((.6, .8))
    rows = [(1, 2, 5), (2, -1, 1)]
    assert solve_min_norm_2d(rows, 3) == pytest.approx((1.4, 1.8))
    assert solve_min_norm_2d(reversed(rows), 2) is None
    assert solve_min_norm_2d([(1, 0, 1), (-2, 0, 0)], 3) is None
    assert solve_min_norm_2d([(1, 0, 1), (2, 0, 3)], 3) == (1.5, 0)


@pytest.mark.parametrize("prohibited", ["COMPONENT", "COPPER"])
def test_corner_exit_and_corridor_clearance(prohibited):
    part = ComponentV2(id="gate", designator="gate", x_mm=5.05, y_mm=5.1)
    region = GeometryRegion(region_id="exclusion", kind="keepout", prohibit_types=[prohibited],
                            outer_ring_mm=list(box(3, 3, 5, 7).exterior.coords))
    board = BoardIRv2(components=[part], geometry_regions=[region],
                      board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    contract = Contractv2(mobility_policies=[MobilityPolicy(comp_ref=part.id, max_drift_mm=.6)])
    start = PlacementPlanV2.from_board(board)
    witness = ConflictWitness(witness_id="throat", kind="channel_overflow", blocking_comp_ids=[part.id],
                              evidence_level="HEURISTIC_CONGESTION", region_bbox=BBox2D.from_bounds((4, 5, 6, 5)))
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
    audit = audit_board_v2(board, start, RoutingResultV2(), contract)
    diagnosis = diagnose_bottleneck(board, contract, start, witness, audit)
    assert diagnosis.level == 2 and diagnosis.keepout_intrusions[part.id] == (region.region_id,)
    trial, = micro_perturb_trials(scorer, start, diagnosis, source_audit=audit)
    pose = pose_map(board, trial.placement)[part.id]
    assert trial.action == "micro_perturb_2d"
    assert (pose.x_mm, pose.y_mm) == pytest.approx((5.4, 5.5))
    final = audit_board_v2(board, trial.placement, RoutingResultV2(), contract)
    assert final.lexicographic_key()[0] == 0
    assert diagnose_bottleneck(board, contract, trial.placement, witness, final).level == 1
    assert diagnose_bottleneck(board, contract, start, witness, audit, rounds=2).level == 3
    assert diagnose_bottleneck(board, contract, start, witness, audit, benders_cut=True).level == 3


def test_proximity_and_neighbor_bounds():
    pad = PadV2(pad_number="contact", net="supply", width_mm=.2, height_mm=.2)
    cap = ComponentV2(id="cap", designator="cap", x_mm=3, y_mm=3, pads=[pad])
    load = ComponentV2(id="load", designator="load", x_mm=6, y_mm=3, pads=[pad], locked=True)
    board = BoardIRv2(components=[cap, load], board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    ends = [TypedEndpointRef(comp_id=c.id, designator=c.designator, pad_number=pad.pad_number, net=pad.net)
            for c in board.components]
    contract = Contractv2().with_length_budget(*ends, max_routed_len_mm=4, max_dist_mm=2)
    witness = ConflictWitness(witness_id="span", kind="decoupling_detour", object_refs=[pad.net],
                              evidence_level="OBSERVED_GEOM_VIOLATION", region_bbox=BBox2D.from_bounds((3, 3, 6, 3)))

    def proposals():
        start = PlacementPlanV2.from_board(board)
        audit = audit_board_v2(board, start, RoutingResultV2(), contract)
        diagnosis = diagnose_bottleneck(board, contract, start, witness, audit)
        scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
        return list(micro_perturb_trials(scorer, start, diagnosis, source_audit=audit))

    trial, = proposals()
    audit = audit_board_v2(board, trial.placement, RoutingResultV2(), contract)
    assert audit.decoupling_reports[0].geom_pass
    assert pose_map(board, trial.placement)[cap.id].x_mm == pytest.approx(4)
    board.components.append(ComponentV2(id="stop", designator="stop", x_mm=4.2, y_mm=3, locked=True))
    assert not proposals()


def test_advisor_uses_same_local_window_for_deltas(monkeypatch):
    comp = ComponentV2(id="part", designator="part", x_mm=5, y_mm=6)
    board = BoardIRv2(components=[comp])
    start = PlacementPlanV2.from_board(board)
    request = PlacementRequestV2(board=board, contract=Contractv2(), iteration=1, previous_placement=start)
    best = CoOptResult(start, RoutingOutputV2(result=RoutingResultV2()), audit_board_v2(board))
    witness = ConflictWitness(witness_id="escape", kind="channel_overflow", object_refs=["victim"],
                              region_bbox=BBox2D.from_bounds((4, 4, 6, 6)), evidence_level="HEURISTIC_CONGESTION")
    trials = [Trial("relocate_passive", translate(start, {comp.id}, dx, 0), {"victim"}) for dx in (-1, 1)]
    loop = CounterfactualOrchestratorV2(None)
    monkeypatch.setattr(loop, "_candidates", lambda *args: trials)
    windows, choices = [], []

    def score(self, plan, window=None):
        windows.append(window)
        return plan.poses[0].x_mm

    monkeypatch.setattr(PlacementScorer, "channel_score", score)
    advisor = SimpleNamespace(config=SimpleNamespace(max_l1_calls=1, design_intents=["retain_verified_module_layout"]),
                              rank_stagnation_choices=lambda w, count, items, intents: choices.extend(items))
    loop._shortlist(best, request, witness, {}, {"victim"}, advisor, set(), "local", float("inf"), float("inf"))
    assert len(windows) == 3 and all(w is windows[0] for w in windows)
    assert windows[0].bounds == (-2, -2, 12, 12)
    assert [c["delta_overflow_mm"] for c in choices] == [-1, 1]


def test_moved_component_expands_colliding_third_party_nets():
    comp = ComponentV2(
        id="mover", designator="mover", x_mm=2, y_mm=2,
        pads=[PadV2(pad_number="1", net="net_a", width_mm=0.8, height_mm=0.8, layer_id=1)],
    )
    board = BoardIRv2(components=[comp], board_outline_bbox=BBox2D.from_bounds((0, 0, 12, 12)))
    contract = Contractv2()
    start = PlacementPlanV2.from_board(board)
    moved_plan = translate(start, {comp.id}, 3.0, 0.0)
    routing = RoutingResultV2(
        tracks=[
            TrackV2(id="t_hit", net="net_b", layer_id=1, start_x_mm=4.5, start_y_mm=2.0,
                    end_x_mm=5.5, end_y_mm=2.0, width_mm=0.2),
            TrackV2(id="t_far", net="net_far", layer_id=1, start_x_mm=10.0, start_y_mm=10.0,
                    end_x_mm=11.0, end_y_mm=10.0, width_mm=0.2),
            TrackV2(id="t_locked", net="net_locked", layer_id=1, start_x_mm=4.8, start_y_mm=2.0,
                    end_x_mm=5.2, end_y_mm=2.0, width_mm=0.2, locked=True),
        ],
        vias=[
            ViaV2(id="v_hit", net="net_v", x_mm=5.1, y_mm=2.1, diameter_mm=0.6, drill_mm=0.3),
        ],
    )
    active = {"net_a", "net_b", "net_far", "net_locked", "net_v"}
    hits = colliding_routing_nets(board, contract, routing, pose_map(board, moved_plan), {comp.id}, active)
    assert hits == {"net_b", "net_v"}
    best = CoOptResult(start, RoutingOutputV2(result=routing), audit_board_v2(board))
    subset, window = CounterfactualOrchestratorV2._affected(
        board, contract, best, Trial("micro_perturb_2d", moved_plan, {"net_a"}), active,
    )
    assert subset == {"net_a", "net_b", "net_v"}
    assert window is not None and window.bounds[0] <= 2.0 and window.bounds[2] >= 5.5
