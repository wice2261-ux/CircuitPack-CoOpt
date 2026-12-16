"""Deterministic P0-D acceptance, hotspot scheduling and request pricing."""
import pytest

from coopt_v2.eval import AuditReportV2, DecouplingAuditItem, audit_board_v2
from coopt_v2.orchestrator import coopt_v2 as loop
from coopt_v2.orchestrator.hotspots import FairScheduler, conflict_clusters
from coopt_v2.planner.channel_graph import ChannelEdge, ChannelGraph, CongestionPricing
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, ConflictWitness, Contractv2, EngineCapabilities, Feedbackv2,
    GeometryRegion, NetV2, PadV2, PlacementPlanV2, RoutingOutputV2, RoutingRequestV2, RoutingResultV2,
    TrackV2, TypedEndpointRef,
)
from coopt_v2.router.rust_router import RustRoutingEngineV2, find_rust_router


def _terminal(ref, x, net):
    return ComponentV2(id=ref, designator=ref, locked=True, x_mm=x, y_mm=4,
                       pads=[PadV2(pad_number="1", net=net, width_mm=.5, height_mm=.5)])


def _open(net, x, blockers=()):
    return ConflictWitness(witness_id=f"{net}-{x}", kind="unconnected_endpoint",
                           object_refs=[net], blocking_comp_ids=list(blockers),
                           evidence_level="OBSERVED_GEOM_VIOLATION",
                           region_bbox=BBox2D.from_bounds((x-.5, 3.5, x+.5, 4.5)))


@pytest.mark.skipif(find_rust_router() is None, reason="Rust router not built")
def test_f11_independent_length_audit_and_detour_roundtrip():
    board = BoardIRv2(
        components=[_terminal("start", 1, "rail"), _terminal("end", 7, "rail"),
                    _terminal("wall", 4, "foreign")],
        geometry_regions=[GeometryRegion(region_id="outline", kind="board_outline",
                                         outer_ring_mm=[(0, 0), (8, 0), (8, 8), (0, 8)])])
    pins = [TypedEndpointRef(comp_id=name, designator=name, pad_number="1", net="rail")
            for name in ("start", "end")]
    contract = Contractv2().with_length_budget(*pins, max_routed_len_mm=3, max_dist_mm=8)
    placement = PlacementPlanV2.from_board(board)
    routed = RustRoutingEngineV2().route(RoutingRequestV2(board=board, contract=contract, placement=placement))
    audit = audit_board_v2(board, placement, routed.result, contract)
    assert audit.lexicographic_key()[0] == 0
    assert audit.certain_connected_endpoints == audit.total_endpoints
    item, = audit.decoupling_reports
    assert item.geom_pass and not item.routed_pass
    witness, = [w for w in routed.feedback.witnesses if w.kind == "decoupling_detour"]
    assert witness.actual_len_mm == pytest.approx(item.routed_path_len_mm, abs=1e-6)
    assert witness.excess_mm == pytest.approx(witness.actual_len_mm - 3)
    assert witness.blocking_object_ids and witness.blocking_comp_ids == ["wall"]
    assert ConflictWitness.model_validate(witness.model_dump(exclude={"signature"})).signature == witness.signature


def test_f14_locked_overlap_can_accumulate_two_independent_repairs(monkeypatch):
    board = BoardIRv2(board_outline_bbox=BBox2D.from_bounds((0, 0, 32, 10)),
                      components=[ComponentV2(id=k, designator=k, locked=True, x_mm=2, y_mm=2)
                                  for k in ("FIX_A", "FIX_B")] + [
                          _terminal("J2", 6, "A"), _terminal("J3", 9, "A"),
                          _terminal("J4", 21, "B"), _terminal("J5", 24, "B")],
                      nets=[NetV2(name=n) for n in ("A", "B")])
    plan = PlacementPlanV2.from_board(board)
    contract = Contractv2()
    baseline = audit_board_v2(board, contract=contract)
    assert baseline.overlap_pairs == [("FIX_A", "FIX_B")]
    output = RoutingOutputV2(result=RoutingResultV2(), feedback=Feedbackv2(
        witnesses=[_open("A", 6), _open("B", 21)]))
    budgets = []

    class Router:
        def describe(self):
            return EngineCapabilities(engine_name="fixture", engine_version="1", role="routing",
                                      supports_local_window=True)

    def repair(router, board, contract, placement, *args, affected_nets, previous, time_budget_s, **kwargs):
        budgets.append(time_budget_s)
        net, = affected_nets
        x = {"A": 6, "B": 21}[net]
        routes = previous.model_copy(deep=True)
        routes.tracks.append(TrackV2(id=f"track-{net}", net=net, layer_id=1, width_mm=.2,
                                     start_x_mm=x, end_x_mm=x+3, start_y_mm=4, end_y_mm=4))
        return RoutingOutputV2(result=routes), audit_board_v2(board, placement, routes, contract)

    monkeypatch.setattr(loop, "route_and_audit", repair)
    result = loop.CounterfactualOrchestratorV2(Router(), rounds=1).run(
        board, contract, plan, initial_routing=output, initial_audit=baseline, source_audit=baseline)
    assert len(result.trials) == 2
    assert all(t["accepted"] and t["deltas"]["tier1"] < 0 for t in result.trials)
    assert all(0 < b <= 2 for b in budgets)
    assert result.best_safe_partial.audit.certain_connected_endpoints == 4
    assert result.best_complete is result.working_branch is None
    assert result.audit.compare_defects(baseline).inherited
    assert len({s["cluster"] for s in result.scheduling}) == 2
    assert all(s["elapsed_ms"] >= 0 for s in result.scheduling)


def test_partial_gain_survives_additional_unverified_checks():
    baseline = AuditReportV2(total_endpoints=4, connected_endpoints=2, certain_connected_endpoints=2,
                             manufacturing_status="resolved")
    repaired = baseline.model_copy(update=dict(connected_endpoints=4, certain_connected_endpoints=4,
                                               manufacturing_status="unresolved",
                                               unverified_manufacturing_checks=["mask:via"]))
    assert loop.accepts_trial(baseline, repaired, baseline).accepted
    assert not loop.complete(repaired)


def test_f24_same_count_cannot_hide_replaced_or_worse_defect():
    defect = dict(objects=["v", "w"], actual_mm=.1, required_mm=.3)
    source = AuditReportV2(total_endpoints=2, drill_clearance_violations=[defect])
    for mutation, reason in ((dict(objects=["v", "other"]), "new_defect"),
                             (dict(actual_mm=.05), "worsened_defect")):
        trial = source.model_copy(update=dict(connected_endpoints=2,
                                              drill_clearance_violations=[defect | mutation]))
        accepted, rejection, deltas = loop.accepts_trial(source, trial, source)
        assert not accepted and rejection == reason
        assert deltas["tier0"] == 0 and deltas["tier1"] < 0


def test_f15_local_resources_only_and_wall_time_cooldown():
    board = BoardIRv2(components=[_terminal(f"J{i}", x, "rail") for i, x in enumerate(range(2, 92, 10))],
                      nets=[NetV2(name="rail")])
    plan = PlacementPlanV2.from_board(board)
    audit = AuditReportV2()
    # The same global net and even the same blocker cannot connect distant windows.
    windows = [_open("rail", x, ["rail", "shield"]) for x in (2, 32, 72)]
    groups = conflict_clusters(board, plan, windows, audit, RoutingResultV2())
    assert len(groups) == 3
    scheduler = FairScheduler()
    a, b, c = scheduler.select(groups, audit, 1)
    scheduler.charge(a.signature, 1, 900, False)
    scheduler.charge(b.signature, 1, 20, False)
    assert scheduler.select(groups, audit, 2) == [c, b, a]
    scheduler.charge(a.signature, 2, 100, False)
    assert a not in scheduler.select(groups, audit, 3)
    assert a in scheduler.select(groups, audit, 4)
    assert scheduler.history[a.signature].elapsed_ms == 1000
    aggregate = windows[0].model_copy(update={"region_bbox": BBox2D.from_bounds((1, 3, 83, 5))})
    split = conflict_clusters(board, plan, [aggregate], audit, RoutingResultV2())
    assert len(split) == 9 and all(c.bounds[2] - c.bounds[0] <= 12 for c in split)
    incumbent = loop.CoOptResult(plan, RoutingOutputV2(result=RoutingResultV2()), audit)
    trial = loop.Trial("reroute_branch", plan, {"rail"})
    boxes = [loop.CounterfactualOrchestratorV2._affected(
        board, Contractv2(), incumbent, trial, {"rail"}, w)[1].bounds for w in windows]
    assert len(set(boxes)) == 3 and all(u - x <= 12 for x, _, u, _ in boxes)


def test_audit_supplements_detours_even_when_router_reports_none():
    board = BoardIRv2(components=[_terminal("C2", 2, "rail"), _terminal("IC2", 4, "rail")])
    item = DecouplingAuditItem(cap_ref="C2", target_ic="IC2", target_pin="1", power_net="rail",
                               max_dist_mm=3, max_routed_len_mm=3, routed_path_len_mm=5,
                               pad_geom_dist_mm=2, geom_pass=True, routed_pass=False)
    audit = AuditReportV2(decoupling_reports=[item])
    output = RoutingOutputV2(result=RoutingResultV2())
    witness, = loop._observations(board, Contractv2(), PlacementPlanV2.from_board(board), output, audit)
    assert witness.kind == "decoupling_detour" and witness.excess_mm == 2
    assert witness.actual_len_mm == 5 and witness.max_routed_len_mm == 3


def test_layered_price_survives_wire_roundtrip(monkeypatch):
    graph = ChannelGraph(edges={"priced": ChannelEdge("priced", (1, 2, 1), (2, 2, 1), .25)})
    pricing = CongestionPricing([], [], {"priced": 7.}, {}, "", {})
    monkeypatch.setattr(loop, "build_channel_graph", lambda *args, **kwargs: graph)
    monkeypatch.setattr(loop, "price_channel_congestion", lambda *args, **kwargs: pricing)
    board = BoardIRv2()
    request, _ = loop._route_request(board, Contractv2(), PlacementPlanV2.from_board(board), [], [])
    assert RoutingRequestV2.model_validate_json(request.model_dump_json()).channel_region_layers == {"priced": 1}
    assert not RoutingRequestV2.model_validate(request.model_dump(exclude={"channel_region_layers"})).channel_region_layers
