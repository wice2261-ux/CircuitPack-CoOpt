"""Physical routing regressions, with independent copper and connectivity checks."""

from math import hypot

from coopt_v2 import protocol as _tp
from coopt_v2.adapters.resolve import resolve_contract_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.copper import contact_evidence, copper_primitives
from coopt_v2.protocol import (
    BoardIRv2, ComponentPoseV2, ComponentV2, Contractv2, GeometryRegion, PadV2,
    PlacementPlanV2, RoutingRequestV2,
)
from coopt_v2.router.rust_router import resolve_routing_engine


def _land(key, x, y, net="link", w=.4, h=.4, **kwargs):
    pad = PadV2(pad_id=key, pad_number="1", net=net, width_mm=w, height_mm=h, **kwargs)
    return ComponentV2(id=key, designator=key, x_mm=x, y_mm=y, pads=[pad])


def _wall(key, left, bottom, right, top, layers=(1, 2)):
    return GeometryRegion(region_id=key, kind="keepout", layer_ids=list(layers),
                          prohibit_types=["TRACK", "VIA"], outer_ring_mm=[
                              (left, bottom), (right, bottom), (right, top), (left, top)])


def _panel(components, walls=(), width=12, height=8, **kwargs):
    outline = GeometryRegion(region_id="outline", kind="board_outline", outer_ring_mm=[
        (0, 0), (width, 0), (width, height), (0, height)])
    return BoardIRv2(components=components, geometry_regions=[outline, *walls], **kwargs)


def _solve(board, contract=None, budget=10., **kwargs):
    placement = PlacementPlanV2.from_board(board)
    contract = contract or Contractv2()
    request = RoutingRequestV2(board=board, placement=placement, contract=contract,
                               time_budget_s=budget, **kwargs)
    output = resolve_routing_engine("rust").route(request)
    audit = audit_board_v2(board, placement, output.result, contract)
    assert audit.lexicographic_key()[0] == 0, audit
    return output, audit


def _complete(board, **kwargs):
    output, audit = _solve(board, **kwargs)
    assert audit.certain_connected_endpoints == audit.total_endpoints > 0, output.feedback
    return output


def test_t01_fine_pitch_power_neck_down():
    row = _land("row", 2, 4, "VCC", .3, .2)
    for i, dy in enumerate((-.51, .51), 2):
        row.pads.append(PadV2(pad_id=str(i), pad_number=str(i), net=f"side{i}",
                              rel_y_mm=dy, width_mm=1., height_mm=.4))
    board = _panel([row, _land("end", 10, 4, "VCC")])
    contract, _ = resolve_contract_v2(board)
    rule = next(r for r in contract.net_classes if "VCC" in r.nets)
    neck = rule.width_profile.neck_down
    assert neck.min_width_mm + 2 * rule.clearance_mm <= .62 < rule.width_mm + 2 * rule.clearance_mm
    tracks = _complete(board, contract=contract).result.tracks
    assert {neck.min_width_mm, rule.width_mm} <= {t.width_mm for t in tracks}


def _check_tap(board):
    result = _complete(board).result
    poses = {c.id: ComponentPoseV2.from_component(c) for c in board.components}
    pad, *others = copper_primitives(board, poses, result)
    assert any(t.kind == "TRACK" and 1 in t.layers and
               contact_evidence(pad, t, 1).physical_state == "certain_contact" for t in others)
    return result


def test_t02_contact_auditor_parity():
    board = _panel([_land("tilted", 2, 4, w=2., h=.32, angle_deg=23),
                    _land("end", 10, 4.4)], [_wall("cap", .5, 3, 2.65, 5)])
    _check_tap(board)


def test_t03_drill_cavity_rejection():
    board = _panel([_land("ring", 2, 4, w=2., h=2., shape="CIRCLE", layer_id=12,
                          is_through_hole=True, hole_mm=1.2, plated=True),
                    _land("end", 10, 4)])
    for t in _check_tap(board).tracks:
        for x, y in [(t.start_x_mm, t.start_y_mm), (t.end_x_mm, t.end_y_mm)]:
            assert hypot(x - 2, y - 4) >= .6


def _maze():
    walls = [_wall(str(i), x, 0 if i % 2 else 2, x + .5, 14 if i % 2 else 16)
             for i, x in enumerate(range(4, 21, 4))]
    return _panel([_land("start", 2, 8), _land("end", 22, 8)], walls, 24, 16,
                  active_copper_layers=[1])


def test_t04_long_serpentine_budget_escalation():
    feedback = _complete(_maze()).feedback
    assert feedback.search_metrics["expanded_nodes"] > 6500
    assert feedback.budget_escalations > 0


def test_t05_ul_discipline_infeasible_vs_budget():
    ring = [_wall("left", 1, 2, 1.5, 6), _wall("right", 4.5, 2, 5, 6),
            _wall("top", 1, 5.5, 5, 6), _wall("bottom", 1, 2, 5, 2.5)]
    blocked, audit = _solve(_panel([_land("inside", 3, 4), _land("outside", 10, 4)], ring,
                                   active_copper_layers=[1]))
    assert audit.connected_endpoints < audit.total_endpoints
    assert blocked.feedback.route_failures
    assert blocked.feedback.solve_status in {"search_exhausted", "budget_exhausted", "candidate_truncated"}
    limited, audit = _solve(_maze(), budget=1e-9)
    assert audit.connected_endpoints < audit.total_endpoints
    feedback = limited.feedback
    assert feedback.failure_counts_by_code.keys() & {"Deadline", "NodeLimit"}
    allowed = {"budget_exhausted", "candidate_truncated", "search_exhausted"}
    assert feedback.solve_status in allowed
    assert all(f["solve_status"] in allowed for f in feedback.route_failures)


def test_t06_phase1_no_soft_pruning():
    board = _panel([_land("start", 2, 2), _land("end", 10, 2)],
                   [_wall("front", 5, 0, 7, 8, (1,)), _wall("back", 5, 0, 7, 6, (2,))])
    output = _complete(board)
    assert output.feedback.search_metrics["s2_invocations"] == 0
    result = output.result
    assert len(result.vias) >= 2
    assert max(max(t.start_y_mm, t.end_y_mm) for t in result.tracks) > 6


def test_negotiation_ablation_and_final_clearance():
    board = _panel([_land("left", 1, 4, "horizontal"), _land("right", 11, 4, "horizontal"),
                    _land("top", 6, 7, "vertical"), _land("bottom", 6, 1, "vertical")],
                   active_copper_layers=[1])
    # Both runs are independently audited by _solve, including any partial
    # solution left when a negotiated crossing runs out of time.
    normal, _ = _solve(board, budget=1)
    assert normal.result.metrics["overlap_pairs_peak"] == 1
    assert normal.feedback.search_metrics["congestion_history_updates"] > 0
    strict, _ = _solve(board, budget=1, ablation=dict(
        ablate_negotiation=True, ablate_shadow_price=True, ablate_ul_proof=True))
    assert strict.result.metrics["overlap_pairs_peak"] == strict.result.metrics["u_paths"] == 0
    assert strict.feedback.search_metrics["congestion_history_updates"] == 0


def _target_repair(board):
    """Try one placement update with feedback from the blocked original poses."""
    from coopt_v2.placer import CPSATPlacementEngineV2

    contract = Contractv2()
    original = PlacementPlanV2.from_board(board)
    request = RoutingRequestV2(board=board, contract=contract, placement=original, time_budget_s=2)
    router = resolve_routing_engine("rust")
    blocked = router.route(request)
    baseline = audit_board_v2(board, original, blocked.result, contract)
    assert baseline.lexicographic_key()[0] == 0
    assert baseline.connected_endpoints < baseline.total_endpoints
    proposal = CPSATPlacementEngineV2().place(_tp.PlacementRequestV2(
        board=board, contract=contract, previous_placement=original,
        feedback=blocked.feedback, iteration=1, time_budget_s=2))
    repaired = router.route(request.model_copy(update={"placement": proposal}))
    report = audit_board_v2(board, proposal, repaired.result, contract)
    assert report.lexicographic_key()[0] == 0, report
    return report


def _target_pad(name, net, x, y, w=.4, h=.4, *, movable=False, layer=1):
    pad = _tp.PadV2(pad_id="1", pad_number="1", net=net, width_mm=w, height_mm=h, layer_id=layer)
    return _tp.ComponentV2(id=name, designator=name, x_mm=x, y_mm=y, locked=not movable,
                           courtyard_polygon_mm=[(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)],
                           layer_id=layer, layer="TOP" if layer == 1 else "BOTTOM", pads=[pad])


def _target_rows(*ys):
    return [_target_pad(net + str(x), net, x, y)
            for net, y in zip("ABC", ys) for x in (1, 11)]


def _target_board(parts, *, bottom=False):
    outline = _tp.GeometryRegion(region_id="edge", kind="board_outline",
                                 outer_ring_mm=[(0, 0), (12, 0), (12, 8), (0, 8)])
    return _tp.BoardIRv2(components=parts, geometry_regions=[outline],
                         active_copper_layers=[1, 2] if bottom else [1])


def _target_route(board, contract=None, **options):
    req = _tp.RoutingRequestV2(board=board, contract=contract or _tp.Contractv2(),
                               placement=_tp.PlacementPlanV2.from_board(board),
                               time_budget_s=2, **options)
    result = resolve_routing_engine("rust").route(req).result
    audit = audit_board_v2(board, req.placement, result, req.contract)
    assert audit.lexicographic_key()[0] == 0, audit
    return result, audit


def _target_wall(lo, hi, name):
    return _target_pad(name, name, 6, (lo + hi) / 2, 2, hi - lo)


def test_t07_two_net_ordering_deadlock():
    _check_t07({})


def _check_t07(ablation):
    # A can detour through y=2. B needs .70 mm so only the .80 mm gate works.
    board = _target_board(_target_rows(4, 5) + [
        _target_wall(.25, 1.7, "D"), _target_wall(2.3, 3.6, "E"), _target_wall(4.4, 7.75, "F")])
    contract = _tp.Contractv2(net_classes=[
        _tp.NetClassV2(name="wide", nets=["B"], width_mm=.4, clearance_mm=.15)])
    first, _ = _target_route(board, contract, target_nets=["A"], ablation=ablation)
    _, greedy = _target_route(board, contract, previous_routing=first, target_nets=["B"], ablation=ablation)
    assert greedy.connected_endpoints < greedy.total_endpoints
    result, audit = _target_route(board, contract, previous_routing=first, ablation=ablation)
    assert audit.connected_endpoints == audit.total_endpoints >= 4
    # Strict routing can also recover by retrying blockers. Require evidence
    # of a priced conflict resolved on a later pass without that fallback.
    assert result.metrics["overlap_pairs_peak"] > 0, result.metrics
    assert result.metrics["ripup_passes"] > 0
    assert result.metrics["blocker_retries"] == 0


def _dual_trace_squeeze():
    # Gap .86 = 2*.20 + 3*.15 + .01. Feasible centres 3.873 and 4.227.
    return _target_board(_target_rows(3, 5) + [
        _target_wall(.25, 3.62, "D"), _target_wall(4.48, 7.75, "E")])


def test_t08_subgrid_dual_trace_squeeze():
    _check_t08(dict(ablate_continuous_shove=False))


def _check_t08(ablation):
    output, audit = _solve(_dual_trace_squeeze(), budget=2, ablation=ablation)
    pitch = output.result.metrics["grid_pitch_mm"]
    assert not any(3.87 <= i * pitch <= 3.88 for i in range(int(4 / pitch)))
    assert audit.certain_connected_endpoints == audit.total_endpoints >= 4
    assert output.feedback.shove_commits > 0
    # Intersect each routed centreline with the throat midsection.
    crossings = []
    for t in output.result.tracks:
        dx = t.end_x_mm - t.start_x_mm
        if dx and 0 <= (u := (6 - t.start_x_mm) / dx) < 1:
            crossings.append(t.start_y_mm + u * (t.end_y_mm - t.start_y_mm))
    lower, upper = sorted(crossings)
    assert 3.87 <= lower < upper <= 4.23
    assert upper - lower >= .35 - 1e-9


def test_t08_continuous_shove_ablation():
    output, audit = _solve(_dual_trace_squeeze(), budget=2, ablation=dict(ablate_continuous_shove=True))
    assert audit.connected_endpoints < audit.total_endpoints
    assert output.feedback.shove_commits == 0
    assert output.feedback.phase2_vias_removed == output.feedback.phase2_length_saved_mm == 0


def test_t09_shared_via_local_ripup_safety():
    board = _target_board([_target_pad("L", "A", 1, 3), _target_pad("R", "A", 10, 3),
                           _target_pad("S", "A", 3, 6, layer=2)], bottom=True)
    via = _tp.ViaV2(id="joint", net="A", x_mm=3, y_mm=3, diameter_mm=.6, drill_mm=.3, locked=True)
    trunk = _tp.TrackV2(id="trunk", net="A", layer_id=1, start_x_mm=1, start_y_mm=3,
                        end_x_mm=4, end_y_mm=3, width_mm=.2)
    branch = _tp.TrackV2(id="branch", net="A", layer_id=2, start_x_mm=3, start_y_mm=3,
                         end_x_mm=3, end_y_mm=6, width_mm=.2, locked=True)
    stub = trunk.model_copy(update=dict(id="stub", start_x_mm=4, end_x_mm=6))
    prior = _tp.RoutingResultV2(tracks=[trunk, branch, stub], vias=[via])
    result, audit = _target_route(board, previous_routing=prior, target_nets=["A"],
                                  local_window=_tp.BBox2D.from_bounds((3.5, 1, 11, 5)))
    assert via in result.vias and trunk in result.tracks and branch in result.tracks
    assert audit.connected_endpoints == audit.total_endpoints == 3
    for track in result.tracks:
        if track not in (trunk, branch):
            for x, y in [(track.start_x_mm, track.start_y_mm), (track.end_x_mm, track.end_y_mm)]:
                assert 3.5 <= x <= 11 and 1 <= y <= 5


def test_t10_three_way_cyclic_swap_deadlock():
    parts = [_target_pad(n + "L", n, 1, y) for n, y in zip("ABC", (2, 4, 6))]
    parts += [_target_pad(n + "R", n, 11, y) for n, y in zip("ABC", (4, 6, 2))]
    parts += [_target_wall(a, b, n) for n, a, b in
              [("D", .25, 1.73), ("E", 2.27, 3.73), ("F", 4.27, 5.73), ("G", 6.27, 7.75)]]
    board = _target_board(parts, bottom=True)
    board.geometry_regions.append(_tp.GeometryRegion(
        region_id="bottom_cut", kind="keepout", layer_ids=[2], prohibit_types=["TRACK", "VIA"],
        outer_ring_mm=[(5, 0), (12, 0), (12, 8), (5, 8)]))
    # Isolate the right-hand exits. Only the left chamber permits crossovers.
    for y in (3, 5):
        board.geometry_regions.append(_wall(f"divider{y}", 6, y - .1, 12, y + .1, (1,)))
    prior = _tp.RoutingResultV2(tracks=[
        _tp.TrackV2(id=n, net=n, layer_id=1, start_x_mm=1, start_y_mm=y,
                    end_x_mm=7.5, end_y_mm=y, width_mm=.2) for n, y in zip("ABC", (2, 4, 6))])
    repaired, audit = _target_route(board, previous_routing=prior)
    for net, y in zip("ABC", (4, 6, 2)):
        assert any(t.net == net and t.layer_id == 1 and
                   min(t.start_x_mm, t.end_x_mm) <= 6 <= max(t.start_x_mm, t.end_x_mm) and
                   abs(t.start_y_mm - y) < .27 and abs(t.end_y_mm - y) < .27
                   for t in repaired.tracks)
    assert audit.connected_endpoints == audit.total_endpoints >= 6


def _t11_board():
    blocker = _target_pad("E", "E", 6, 5.7, 2, 2.8, movable=True)
    board = _target_board(_target_rows(3, 5) + [_target_wall(.25, 3.7, "D"), blocker])
    board.geometry_regions.append(_tp.GeometryRegion(
        region_id="seal", kind="keepout", prohibit_types=["TRACK", "VIA"],
        outer_ring_mm=[(5, 7), (7, 7), (7, 8), (5, 8)]))
    return board


def _run_push(board, disabled):
    from coopt_v2.orchestrator.coopt_v2 import CounterfactualOrchestratorV2

    result = CounterfactualOrchestratorV2(
        resolve_routing_engine("rust"), ablation={"ablate_force_push": disabled}).run(board, Contractv2())
    assert result.audit.lexicographic_key()[0] == 0
    return result


def test_t11_force_driven_component_push():
    board = _t11_board()
    # .60 mm available, .85 required. Verify the legal shifted placement independently.
    shifted = board.model_copy(deep=True)
    shifted.components[-1].y_mm += .32
    _, witness = _target_route(shifted)
    assert witness.connected_endpoints == witness.total_endpoints >= 4
    initial = resolve_routing_engine("rust").route(RoutingRequestV2(
        board=board, contract=Contractv2(), placement=PlacementPlanV2.from_board(board), time_budget_s=2))
    assert any(p.comp_id == board.components[-1].id and abs(p.dy_mm - .25) < 1e-6 and set(p.nets) == {"A", "B"}
               for p in initial.feedback.force_pushes)
    result = _run_push(board, False)
    assert result.audit.connected_endpoints == result.audit.total_endpoints >= 4
    assert any(t["accepted"] and t["action"] == "force_push_2d" for t in result.trials)


def test_t11_force_push_ablation():
    result = _run_push(_t11_board(), True)
    assert result.audit.connected_endpoints < result.audit.total_endpoints
    assert not result.routing.feedback.force_pushes
    assert all(t["action"] != "force_push_2d" for t in result.trials)


def _caged_board():
    parts = [_target_pad("L", "A", 4, 4), _target_pad("R", "A", 11, 4)]
    for i, (x, y) in enumerate(( (x, y) for x in range(3, 6) for y in range(3, 6)
                                if (x, y) != (4, 4) )):
        name = f"P{i}"
        parts.append(_target_pad(name, name, x, y, .65, .65, movable=True))
    return _target_board(parts)


def test_t12_cage_placement_density_field():
    board = _caged_board()
    opened = board.model_copy(deep=True)
    opened.components[-2].y_mm += 2
    _, witness = _target_route(opened)
    assert witness.connected_endpoints == witness.total_endpoints >= 2
    audit = _target_repair(board)
    assert audit.connected_endpoints == audit.total_endpoints >= 2


def test_t12_density_cuts_ablation():
    from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2

    board = _caged_board()
    original = PlacementPlanV2.from_board(board)
    contract = Contractv2()
    router = resolve_routing_engine("rust")
    for disabled in (True, False):
        # No router feedback or other repair steps to confound attribution.
        proposal = CPSATPlacementEngineV2().place(_tp.PlacementRequestV2(
            board=board, contract=contract, previous_placement=original,
            ablation={"ablate_density_cuts": disabled}, time_budget_s=2))
        result = router.route(RoutingRequestV2(board=board, contract=contract,
                                              placement=proposal, time_budget_s=2)).result
        report = audit_board_v2(board, proposal, result, contract)
        assert report.lexicographic_key()[0] == 0
        assert report.total_endpoints >= 2
        if disabled:
            assert report.connected_endpoints < report.total_endpoints
        else:
            assert report.certain_connected_endpoints == report.total_endpoints


def test_t10_swap_chains_ablation():
    # Two intact U detours each seal a single-layer crossing. Neither
    # individual displacement unlocks the victim, and both barriers lie
    # beyond the reach of an endpoint-local rip-up.
    parts = [_land("left", 1, 4, "V"), _land("right", 17, 4, "V")]
    prior = _tp.RoutingResultV2()
    for net, x in (("A", 7), ("B", 10)):
        parts.extend([_land(net + "L", x, 7.2, net), _land(net + "R", x + 1, 7.2, net)])
        path = [(x, 7.2), (x, .7), (x + 1, .7), (x + 1, 7.2)]
        for i, ((a, b), (c, d)) in enumerate(zip(path, path[1:])):
            prior.tracks.append(_tp.TrackV2(
                id=f"{net}{i}", net=net, layer_id=1, width_mm=.2,
                start_x_mm=a, start_y_mm=b, end_x_mm=c, end_y_mm=d))
    board = _panel(parts, [_wall("floor", 0, 0, 18, .4, (1,)),
                           _wall("ceiling", 0, 7.6, 18, 8, (1,))],
                   width=18, active_copper_layers=[1])
    for disabled in (True, False):
        out, audit = _solve(
            board, budget=3, previous_routing=prior,
            local_window=_tp.BBox2D.from_bounds((0, 0, 18, 8)),
            ablation=dict(ablate_swap_chains=disabled, ablate_negotiation=True,
                          ablate_continuous_shove=True))
        if disabled:
            assert out.feedback.swap_chain_commits == 0
            assert audit.connected_endpoints < audit.total_endpoints
        else:
            assert out.feedback.swap_chain_commits >= 1
            assert audit.certain_connected_endpoints == audit.total_endpoints == 6


def test_local_exact_coupled_solve_and_ablation():
    from coopt_v2.orchestrator.coopt_v2 import CounterfactualOrchestratorV2

    # Two gates in series. Either remaining pad closes the entire opening.
    board = _target_board(_target_rows(3.65, 4.35) + [
        _target_pad(name, name, x, 4.4, 3., 3., movable=True)
        for x, name in ((4, "left"), (8, "right"))])
    board.geometry_regions.extend([_wall("floor", 2, 0, 10, 3.3),
                                   _wall("roof", 2, 4.7, 10, 8)])
    for gate in board.components[-2:]:
        single = board.model_copy(deep=True)
        next(c for c in single.components if c.id == gate.id).y_mm = 6.15
        _, audit = _target_route(single)
        assert audit.connected_endpoints < audit.total_endpoints

    for disabled in (True, False):
        result = CounterfactualOrchestratorV2(
            resolve_routing_engine("rust"), rounds=1,
            ablation={"ablate_local_exact": disabled}).run(board, Contractv2())
        assert result.audit.lexicographic_key()[0] == 0
        complete = result.audit.certain_connected_endpoints == result.audit.total_endpoints >= 4
        assert complete == (not disabled), result.trials
        assert result.local_exact_commits == int(not disabled)
        assert any(t["action"] == "local_exact_coupled" and t["accepted"]
                   for t in result.trials) == (not disabled)
