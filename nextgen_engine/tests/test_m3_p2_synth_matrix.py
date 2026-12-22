"""Synthetic cross-board acceptance against the release router and independent auditor."""

from math import dist

import pytest

from coopt_v2.eval import audit_board_v2
from coopt_v2.placer.micro_perturb import diagnose_bottleneck, micro_perturb_trials
from coopt_v2.planner.placement import PlacementScorer, pose_map
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, ConflictWitness, Contractv2, DiffPairStageRef,
    DiffPairV2Constraint, GeometryRegion, LayerOperationPolicyV2, LayerSpecV2, ManufacturingProfileV2,
    MobilityPolicy, ModuleGroupV2, NetClassV2, PadV2, PlacementPlanV2, PlacementRequestV2,
    RoutingRequestV2, RoutingResultV2, TrackV2, TypedEndpointRef, ViaV2,
)
from coopt_v2.router.rust_router import RustRoutingEngineV2, find_rust_router

TOP, BOTTOM = BoardIRv2().active_copper_layers


@pytest.fixture(scope="module")
def router():
    binary = find_rust_router()
    if not binary or binary.parent.name != "release":
        pytest.skip("Build the release router to run the synthetic matrix")
    return RustRoutingEngineV2(binary)


def _box(key, x, y, u, v, kind="keepout", **options):
    return GeometryRegion(region_id=key, kind=kind, outer_ring_mm=[(x, y), (u, y), (u, v), (x, v)],
                          **options)


def _pad(key, net, dx=0, dy=0, size=.4, **options):
    return PadV2(pad_number=key, pad_id=key, net=net, rel_x_mm=dx, rel_y_mm=dy,
                 width_mm=size, height_mm=size, **options)


def _part(key, x, y, pads, **options):
    return ComponentV2(id=key, designator=key, x_mm=x, y_mm=y, pads=pads, **options)


def _terminal(key, net, x, y):
    return _part(key, x, y, [_pad(key, net)], locked=True)


def _endpoint(part, pad, role="generic"):
    return TypedEndpointRef(comp_id=part.id, designator=part.designator, pad_id=pad.pad_id,
                            pad_number=pad.pad_number, net=pad.net, role=role)


def _route(router, board, contract, count, *, placement=None, unlocks=(), **options):
    plan = placement or PlacementPlanV2.from_board(board)
    output = router.route(RoutingRequestV2(board=board, placement=plan, contract=contract, **options))
    audit = audit_board_v2(board, plan, output.result, contract, rigid_edge_unlocks=unlocks)
    assert audit.certain_connected_endpoints == audit.total_endpoints == count, (
        audit.unconnected_endpoints, output.feedback.route_failures)
    assert audit.lexicographic_key()[:2] == (0, 0), audit
    assert not audit.drill_clearance_violations and not audit.via_in_pad_violations
    assert not audit.preserved_feature_violations
    return output.result, audit, output.feedback.search_metrics


def test_synth_1_fine_pitch_thermal_only(router):
    layers = [1, 3, 5, 7, 9, 2]
    thermal = _pad("slug", "HEAT", size=1.5, allow_via_in_pad=True)
    signals = [_pad(f"edge{i}", f"SIG_{i}", 1.5, y, .3, allow_via_in_pad=False)
               for i, y in enumerate((-.6, 0, .6))]
    reference = layers[1]
    stack = [LayerSpecV2(layer_id=layer, z_index=z, native_layer_type="SIGNAL",
                         side="OUTER_TOP" if layer == TOP else "OUTER_BOTTOM" if layer == BOTTOM else "INNER",
                         pour_nets=[thermal.net] if layer == reference else []) for z, layer in enumerate(layers)]
    returns = [_pad(f"return{i}", thermal.net, x, y, .3, allow_via_in_pad=False)
               for i, (x, y) in enumerate([(-1.5, 0), (0, -1.5), (0, 1.5)])]
    chip = _part("ARRAY", 3, 4, [thermal, *signals, *returns], package="QFN")
    sinks = [_part("BANK", 11, 4, [_pad(p.pad_id, p.net, 0, p.rel_y_mm * 3) for p in signals]),
             _terminal("RETURN", "HEAT", 1, 1)]
    # A through-wall on both outer layers forces genuine inner-layer signal escapes.
    board = BoardIRv2(
        active_copper_layers=layers, layer_stack=stack, components=[chip, *sinks],
        geometry_regions=[
            _box("edge", 0, 0, 13, 8, "board_outline"),
            _box("wall", 7, 0, 8, 8, layer_ids=[TOP, BOTTOM], prohibit_types=["TRACK", "VIA"]),
        ], vias=[ViaV2(id="heat_path", net=thermal.net, x_mm=3, y_mm=4, diameter_mm=.6, drill_mm=.3,
                       locked=True, mutation_policy="preserve")],
    )
    contract = Contractv2(
        manufacturing=ManufacturingProfileV2(profile_name="thermal_only", via_in_pad_policy="authorized_only",
                                             same_net_drill_clearance_mm=.15, diff_net_drill_clearance_mm=.15),
        layer_policies=[LayerOperationPolicyV2(layer_id=layer, route_track="prefer_avoid" if layer == reference
                                               else "allow", overflow_cost_multiplier=8 if layer == reference else 1)
                        for layer in layers],
    )
    result, _, _ = _route(router, board, contract, 11)
    assert {t.net for t in result.tracks if t.layer_id in layers[2:-1]} == {p.net for p in signals}
    assert all(t.layer_id != reference for t in result.tracks)
    forbidden = board.model_copy(deep=True)
    forbidden.components[0].pads[0].allow_via_in_pad = False
    assert audit_board_v2(forbidden, routing=result, contract=contract).via_in_pad_violations


def test_synth_2_interleaved_dual_pair(router):
    def bank(prefix, dx, offsets):
        return [_pad(prefix + polarity + suffix, f"DIFF_{prefix}_{polarity}", dx, dy, .35)
                for polarity, suffix, dy in offsets]

    connector = _part("J_A", 2, 4, bank("X", 0, [("P", "a", -1.2), ("N", "a", -.4)])
                      + bank("X", -.8, [("P", "b", .4), ("N", "b", 1.2)])
                      + bank("Y", -.8, [("P", "a", 4.6), ("N", "a", 5.4)]))
    protector = _part("P_A", 7, 4, bank("X", -.6, [("P", "i", -.4), ("N", "i", .4)])
                      + bank("X", .6, [("P", "o", -.4), ("N", "o", .4)]))
    receiver = _part("IC_A", 12, 4, bank("X", 0, [("P", "", -.4), ("N", "", .4)])
                     + bank("Y", 0, [("P", "", 4.6), ("N", "", 5.4)]))

    def stage(part, *ports):
        return DiffPairStageRef(comp_id=part.id, designator=part.designator, endpoint_refs=[
            _endpoint(part, pad, f"diff_{sign}_{direction}")
            for direction, offset in ports
            for sign, pad in zip(("pos", "neg"), part.pads[offset:offset + 2])
        ])

    pairs = [
        DiffPairV2Constraint(name="X", positive_net="DIFF_X_P", negative_net="DIFF_X_N", max_vias=2,
                             stages=[stage(connector, ("out", 0)), stage(protector, ("in", 0), ("out", 2)),
                                     stage(receiver, ("in", 0))],
                             endpoint_refs=[_endpoint(connector, p) for p in connector.pads[2:4]]),
        DiffPairV2Constraint(name="Y", positive_net="DIFF_Y_P", negative_net="DIFF_Y_N", max_vias=2,
                             stages=[stage(connector, ("out", 4)), stage(receiver, ("in", 2))]),
    ]
    rules = NetClassV2(name="paired", width_mm=.15, clearance_mm=.15,
                       nets=[net for p in pairs for net in (p.positive_net, p.negative_net)])
    board = BoardIRv2(components=[connector, protector, receiver],
                      geometry_regions=[_box("edge", 0, 0, 14, 12, "board_outline")])
    _, audit, _ = _route(router, board, Contractv2(diff_pairs=pairs, net_classes=[rules]), 14)
    assert len(audit.diff_pair_reports) == 2
    for pair in audit.diff_pair_reports:
        assert pair.flow_chain_pass and not pair.polarity_crossings and not pair.bypass_violations
        assert not pair.same_layer_copper_conflicts
        assert pair.via_pass and max(pair.vias_per_net.values()) <= pair.max_vias


def test_synth_3_preserved_holes_slots_and_cutout(router):
    outline = GeometryRegion(region_id="outline", kind="board_outline", outer_ring_mm=[
        (0, 0), (20, 0), (20, 11), (15, 11), (15, 10), (6, 10), (6, 11), (0, 11)])
    holes = [ViaV2(id=f"mount{i}", x_mm=x, y_mm=y, diameter_mm=3, drill_mm=2.4, net=net,
                   mutation_policy="preserve", feature_role="grounded_mount" if net else "mounting_hole")
             for i, (x, y, net) in enumerate([(4, 3, ""), (16, 3, ""), (4, 8, "REF_ZERO"), (16, 8, "REF_ZERO")])]
    slots = [_part(f"FRAME_{x}", x, 5, [_pad("tab", "", size=2.2, is_through_hole=True, hole_shape="SLOT",
                                            hole_width_mm=1.4, hole_height_mm=.6, hole_angle_deg=90,
                                            hole_offset_x_mm=.12, hole_offset_y_mm=-.1)], locked=True)
             for x in (7, 13)]
    pins = [_terminal(f"{net}_{x}", net, x, y) for net, y in (("ROW_A", 3), ("ROW_B", 5)) for x in (1, 19)]
    board = BoardIRv2(components=slots + pins, vias=holes, geometry_regions=[
        outline, _box("void", 9, 4, 11, 6, "cutout")])
    contract = Contractv2(manufacturing=ManufacturingProfileV2(
        profile_name="mechanical", same_net_drill_clearance_mm=.2,
        diff_net_drill_clearance_mm=.3, hole_to_copper_clearance_mm=.15))
    result, audit, _ = _route(router, board, contract, 4)
    assert not audit.copper_out_of_board_violations
    assert sorted(result.vias, key=lambda v: v.id) == holes
    assert [(p.hole_width_mm, p.hole_height_mm, p.hole_angle_deg, p.hole_offset_x_mm, p.hole_offset_y_mm)
            for c in board.components for p in c.pads if p.hole_shape == "SLOT"] == [(1.4, .6, 90, .12, -.1)] * 2


def test_synth_4_buck_elastic_throat(router):
    rail = "PWR_BUS"
    core = _terminal("REG", rail, 5, 6)
    caps = [_part(f"K_CAP{i}", x, y, [_pad("supply", rail, size=.3)])
            for i, (x, y) in enumerate([(3, 6), (7, 6), (5, 3.2)], 1)]
    gate = caps[-1]
    choke = _terminal("INDUCTOR", "SWITCH", 5, 2.2)
    members = [core, *caps, choke]
    group = ModuleGroupV2(pack_id="buck", members=[c.id for c in members], anchor_ref=core.id,
                          template_offsets_mm={c.id: (c.x_mm - core.x_mm, c.y_mm - core.y_mm, 0) for c in members})
    policy = MobilityPolicy(comp_ref=gate.id, mode="elastic_member", allowed_rotation=False, max_drift_mm=.6)
    contract = Contractv2(module_groups=[group], mobility_policies=[policy])
    for cap in caps:
        contract = contract.with_length_budget(_endpoint(cap, cap.pads[0], "decoupling_cap_pwr"),
                                               _endpoint(core, core.pads[0], "ic_power_pin"), 3.5, max_dist_mm=3)
    pins = [_terminal(f"port{x}", "SENSE", x, 3) for x in (1, 9)]
    pins.append(_terminal("LOW", "SWITCH", 5, 1))
    board = BoardIRv2(components=members + pins, geometry_regions=[_box("edge", 0, 0, 10, 8, "board_outline")])
    initial = PlacementPlanV2.from_board(board)
    baseline = audit_board_v2(board, initial, contract=contract)
    witness = ConflictWitness(witness_id="gap", kind="channel_overflow", object_refs=["SENSE"],
                              evidence_level="HEURISTIC_CONGESTION", blocking_comp_ids=[gate.id],
                              region_bbox=BBox2D.from_bounds((4, 3, 6, 3)))
    diagnosis = diagnose_bottleneck(board, contract, initial, witness, baseline)
    scorer = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
    trial, = micro_perturb_trials(scorer, initial, diagnosis, source_audit=baseline)
    pose = pose_map(board, trial.placement)[gate.id]
    assert trial.unlocks == {gate.id}
    assert 0 < dist((gate.x_mm, gate.y_mm), (pose.x_mm, pose.y_mm)) <= policy.max_drift_mm
    required = board.default_track_width_mm / 2 + board.default_clearance_mm + gate.pads[0].height_mm / 2
    assert gate.y_mm - 3 < required <= pose.y_mm - 3
    result, audit, _ = _route(router, board, contract, 8, placement=trial.placement, unlocks=trial.unlocks)
    assert any(t.net == "SENSE" and t.layer_id == TOP and t.start_y_mm == t.end_y_mm == 3
               and min(t.start_x_mm, t.end_x_mm) < gate.x_mm < max(t.start_x_mm, t.end_x_mm)
               for t in result.tracks)
    # The same copper cannot clear the unrelieved gate.
    assert audit_board_v2(board, initial, result, contract).copper_clearance_violations
    assert audit.length_metric == "trace_centerline_2d"
    assert len(audit.decoupling_reports) == 3
    assert all(d.geom_pass and d.routed_pass and d.routed_path_len_mm <= d.max_routed_len_mm
               for d in audit.decoupling_reports)


def test_synth_5_displace_early_leaf(router):
    y = 3.55
    leaf = TrackV2(id="leaf", net="BRANCH", layer_id=TOP, start_x_mm=2, end_x_mm=6,
                   start_y_mm=y, end_y_mm=y, width_mm=.2)
    pins = [_terminal("west", leaf.net, 2, y), _terminal("east", leaf.net, 6, y)]
    pins.extend(_terminal(f"lane{i}_{j}", f"BUS_{i}", x, height)
                for i, x in enumerate([4, 1, 7, 3, 5]) for j, height in enumerate((3, 5)))
    walls = [_box(key, *bounds, layer_ids=[TOP], prohibit_types=["TRACK", "VIA"]) for key, bounds in [
        ("left", (3.45, 2.4, 3.6, 3.3)), ("right", (4.4, 2.4, 4.55, 3.3)), ("base", (3.6, 2.4, 4.4, 2.55))]]
    board = BoardIRv2(components=pins, geometry_regions=[_box("edge", 0, 0, 8, 7, "board_outline"), *walls])
    result, _, metrics = _route(router, board, Contractv2(), 12, previous_routing=RoutingResultV2(tracks=[leaf]),
                                local_window=BBox2D.from_bounds((.5, 1, 7.5, 6)))
    assert metrics["leaf_ripup_commits"] >= 1
    assert leaf not in result.tracks
    assert {t.net for t in result.tracks} == {p.pads[0].net for p in pins}
