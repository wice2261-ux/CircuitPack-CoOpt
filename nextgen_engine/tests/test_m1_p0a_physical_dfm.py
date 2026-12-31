"""P0-A physical acceptance. Real-board fixtures are discovered read-only."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import Point

from coopt_v2._geometry import footprint_to_world
from coopt_v2.adapters import load_board_v2, resolve_contract_v2, writeback_v2
from coopt_v2.adapters.eprj3_v2 import _native_rules, infer_layer_operation_policies
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval._benchmark import clear_unlocked_routing
from coopt_v2.eval.place_benchmark import build_placement_request
from coopt_v2.protocol import (
    BoardIRv2, ComponentPoseV2, ComponentV2, Contractv2, EngineCapabilities, GeometryRegion,
    LayerOperationPolicyV2, LayerSpecV2, ManufacturingProfileV2, PadV2, PlacementPlanV2,
    RoutingRequestV2, RoutingResultV2, TrackV2, ViaV2, assert_capabilities_compatible,
    resolve_effective_rules,
)
from coopt_v2.router import ReferenceRoutingEngineV2, RustRoutingEngineV2, resolve_routing_engine
from coopt_v2.router import rust_router

BOARDS = sorted((Path(__file__).resolve().parents[2] / "benchmarks/boards").glob("*/pcb/*.epcb2"))


@pytest.fixture(scope="module")
def four_layer():
    return load_board_v2(next(path for path in BOARDS if "4L" in path.parents[1].name))


def test_partial_safe_and_pair_bounds(four_layer):
    contract, _ = resolve_contract_v2(four_layer)
    rules = resolve_effective_rules(four_layer, contract)
    assert rules.native_track_mm == pytest.approx(4.0157 * .0254)
    assert rules.native_contact_mm == pytest.approx(5.9843 * .0254)
    assert rules.native_edge_mm == pytest.approx(11.8 * .0254)
    assert contract.diff_pairs
    for pair in contract.diff_pairs:
        assert (pair.width_mm, pair.gap_mm, pair.max_skew_mm) == pytest.approx((.254, .1524, .254))
    contract.diff_pairs[0].width_mm = .18
    assert resolve_contract_v2(four_layer, contract)[0].diff_pairs[0].width_mm == .18


def test_safe_partial_decoder_rejects_unknown_layouts(four_layer):
    context = four_layer.native_rules.model_copy(deep=True).safe_matrix_raw
    record = SimpleNamespace(kind="RULE", keyed_id=["RULE", "SAFE", "test"],
                             payload={"ruleContext": context})
    for version in ("", "4.0"):
        assert not _native_rules([record], [1, 2], version).native_contact_mm
    context["safeSpacing"][0]["content"].pop()
    assert not _native_rules([record], [1, 2], "3.2").native_edge_mm


def via(key, x, **kwargs):
    return ViaV2(id=key, net="supply", x_mm=x, y_mm=0, drill_mm=0.3, diameter_mm=0.6, **kwargs)


def contract(**kwargs):
    return Contractv2(manufacturing=ManufacturingProfileV2(profile_name="process", **kwargs))


@pytest.mark.parametrize("pitch,gap,violation", [(0.4, 0.1, False), (0.4, 0.2, True), (0.29, 0, True)])
def test_f01_thermal_pitch(pitch, gap, violation):
    board = BoardIRv2(vias=[via(str(i), i * pitch) for i in range(4)])
    report = audit_board_v2(board, contract=contract(same_net_drill_clearance_mm=gap))
    assert bool(report.drill_clearance_violations) is violation
    assert bool(report.lexicographic_key()[0]) is violation


def test_f02_stacked_drills_require_approval_and_common_span():
    board = BoardIRv2(active_copper_layers=[1, 7, 8, 2], vias=[
        via("a", 0, physical_drill_span=[1, 7], approved_structure_id="stack"),
        via("b", 0, physical_drill_span=[7, 8], approved_structure_id="stack", unused_inner_layers=[7]),
    ])
    assert audit_board_v2(board).drill_clearance_violations
    assert not audit_board_v2(board, contract=contract(approved_via_structures=["stack"])).drill_clearance_violations
    board.vias[1].physical_drill_span = [8, 2]
    assert not audit_board_v2(board).drill_clearance_violations


def test_f03_f20_annulus_mask_and_drill_are_independent():
    pad = PadV2(pad_number="a", net="supply", width_mm=1, height_mm=1)
    board = BoardIRv2(components=[ComponentV2(id="c", designator="part", pads=[pad])], vias=[via("v", 0.72)])
    rules = contract(min_solder_mask_bridge_mm=0.1)
    before = audit_board_v2(board, contract=rules)
    assert not before.via_in_pad_violations
    assert any("solder_mask_bridge" in item for item in before.unverified_manufacturing_checks)
    pad.solder_mask_expansion_mm = board.vias[0].top_solder_expansion_mm = 0
    issue, = audit_board_v2(board, contract=rules).via_in_pad_violations
    assert (issue["copper_relation"], issue["drill_relation"], issue["mask_relation"], issue["authorization"]) == (
        "overlap", "outside", "bridge_insufficient", "none")
    board.vias[0].x_mm = 0
    assert audit_board_v2(board).via_in_pad_violations[0]["drill_relation"] == "inside"
    pad.allow_via_in_pad = True
    assert not audit_board_v2(board).via_in_pad_violations


@pytest.mark.parametrize("side,sign", [("TOP", 1), ("BOTTOM", -1)])
def test_f04_real_rotated_offset_slot_end_caps(four_layer, side, sign):
    slots = [(c, p) for c in four_layer.components for p in c.pads if p.hole_shape == "SLOT"]
    assert len(slots) == 4 and len({c.id for c, _ in slots}) == 1
    assert sorted(round(p.hole_width_mm, 2) for _, p in slots) == [1.4, 1.4, 1.7, 1.7]
    for component, pad in slots:
        assert pad.hole_angle_deg == 90 and pad.hole_offset_x_mm and pad.hole_offset_y_mm
        pose = ComponentPoseV2(comp_id=component.id, x_mm=0, y_mm=0, layer=side, angle_deg=90)
        hole = footprint_to_world(pad.local_hole(), pose)
        x = -(pad.rel_y_mm + pad.hole_offset_x_mm)
        y = sign * (pad.rel_x_mm - pad.hole_offset_y_mm)
        assert hole.centroid.distance(Point(x, y)) < 1e-9
        assert footprint_to_world(pad.local_copper(), pose).covers(hole)
        inner = four_layer.active_copper_layers[1]
        isolated = pad.model_copy(update={"unused_inner_layers": [inner]})
        part = component.model_copy(update={"pads": [isolated]})
        tracks = []
        for direction in (-1, 1):
            end = x + direction * (pad.hole_width_mm / 2 - 0.02)
            tracks.append(TrackV2(id=str(direction), net="probe", layer_id=inner, width_mm=0.01,
                                  start_x_mm=end, end_x_mm=end, start_y_mm=y - 0.1, end_y_mm=y + 0.1))
        board = BoardIRv2(active_copper_layers=four_layer.active_copper_layers, components=[part], tracks=tracks)
        errors = audit_board_v2(board, PlacementPlanV2(poses=[pose])).drill_clearance_violations
        assert len([e for e in errors if e["rule_id"] == "hole_to_copper"]) == 2


def test_f05_no_prior_first_poured_signal_is_preferred_reference():
    stack = [LayerSpecV2(layer_id=i, z_index=z, side=side, native_layer_type="SIGNAL", pour_nets=["return"])
             for z, (i, side) in enumerate([(1, "OUTER_TOP"), (6, "INNER"), (9, "INNER"), (2, "OUTER_BOTTOM")])]
    board = BoardIRv2(layer_stack=stack, active_copper_layers=[s.layer_id for s in stack],
                      components=[ComponentV2(id=s, designator=s, layer=s) for s in ("TOP", "BOTTOM")])
    policies = infer_layer_operation_policies(board.layer_stack)
    assert [p.route_track for p in policies] == ["allow", "prefer_avoid", "allow", "allow"]
    assert [p.overflow_cost_multiplier for p in policies[1:-1]] == [3, 1]
    assert all(p.drill_through == "allow" for p in policies[1:-1])
    stack[1].native_layer_type = "INNER_PLANE"
    assert [p.route_track for p in infer_layer_operation_policies(stack)[1:-1]] == ["forbid", "prefer_avoid"]


def test_f06_untrusted_fills_never_bridge_pads():
    def region(role, **kwargs):
        return GeometryRegion(region_id=role, feature_role=role, kind="copper_zone", net="n", layer_ids=[1],
                              outer_ring_mm=[(-1, -1), (4, -1), (4, 1), (-1, 1)], **kwargs)

    board = BoardIRv2(components=[ComponentV2(id=str(x), designator=str(x), x_mm=x, pads=[
        PadV2(pad_number="p", width_mm=0.2, height_mm=0.2, net="n")]) for x in (0, 3)],
        geometry_regions=[region("pour_intent", locked=True, mutation_policy="preserve"),
                          region("derived_fill", fill_validity="stale", mutation_policy="derived_rebuildable")])
    assert audit_board_v2(board).connected_endpoints == 0
    board.geometry_regions.append(region("fixed_copper", mutation_policy="preserve"))
    clean = clear_unlocked_routing(board)
    assert [r.feature_role for r in clean.geometry_regions] == ["pour_intent", "fixed_copper"]
    assert audit_board_v2(clean).connected_endpoints == 2


def test_f16_capabilities_before_dispatch(monkeypatch, tmp_path, four_layer):
    old = EngineCapabilities(engine_name="old", engine_version="1", role="routing")
    for board, rules, token in [
        (BoardIRv2(), contract(), "manufacturing_rules"),
        (BoardIRv2(), Contractv2(layer_policies=[LayerOperationPolicyV2(layer_id=1)]), "layer_operation_policy"),
        (BoardIRv2(vias=[via("v", 0, mutation_policy="preserve")]), Contractv2(), "preserved_features"),
        (BoardIRv2(authorized_via_spans=[[1, 2]]), Contractv2(), "writeback_expressibility"),
    ]:
        with pytest.raises(ValueError, match=token):
            assert_capabilities_compatible(old, board, rules)
    monkeypatch.setattr(rust_router, "_TARGET", tmp_path)
    for router in (ReferenceRoutingEngineV2(), resolve_routing_engine()):
        with pytest.raises(ValueError, match="drill_geometry.slot"):
            router.route(RoutingRequestV2(board=four_layer, contract=Contractv2(),
                                          placement=PlacementPlanV2.from_board(four_layer)))


@pytest.mark.parametrize("source", BOARDS, ids=lambda path: path.parents[1].name)
def test_f17_i1_i3_i9_real_inventory_roundtrip(source, tmp_path):
    assert len(BOARDS) == 3
    board = load_board_v2(source)
    native = board.native_rules
    assert native.safe_matrix_status == "unknown_layout"
    assert native.safe_matrix_row_lengths == [*range(1, 12), 11, 12]
    assert native.solder_mask_status == "unknown_sentinel"
    assert native.hole_to_hole_plated.value == pytest.approx(0.3, abs=1e-5)
    assert native.via_def_diameter_mm.value == pytest.approx(0.61, abs=1e-5)
    assert native.via_def_drill_mm.value == pytest.approx(0.305, abs=1e-5)
    working = clear_unlocked_routing(board)
    result = RoutingResultV2.from_board(working)
    if rust_router.find_rust_router():
        result = RustRoutingEngineV2().route(RoutingRequestV2(
            board=working, placement=PlacementPlanV2.from_board(working), contract=Contractv2(),
            target_nets=[], previous_routing=RoutingResultV2())).result
        assert result.metrics["request_bytes"] > result.metrics["response_bytes"] > 0
        assert all(result.metrics[k] >= 0 for k in ("rust_parse_ms", "world_build_ms", "routing_search_ms",
                                                    "connectivity_ms", "python_decode_ms", "python_encode_ms"))
    before = audit_board_v2(working, routing=result)
    output = tmp_path / "physical.epcb2"
    writeback_v2(source, PlacementPlanV2.from_board(working), result, output, clear_unlocked_fills=True)
    after = audit_board_v2(load_board_v2(output), baseline_board=working)
    assert not after.preserved_feature_violations and not after.drill_clearance_violations
    assert after.semantic_digest() == before.semantic_digest()
    assert after.manufacturing_status == "unresolved"


def test_f17_disabled_intersection_and_empty_range(four_layer):
    record = SimpleNamespace(kind="RULE", keyed_id=["RULE", "OTHER", "default"],
                             payload={"ruleContext": {"otherClearance": {"holeClearance": 0}}})
    native = _native_rules([record], [1, 2], four_layer.native_rules.edit_version)
    assert native.hole_to_hole_plated.status == "disabled" and native.hole_to_hole_plated.value is None
    board = BoardIRv2(native_rules=native, vias=[via("a", 0), via("b", 0.2)])
    assert audit_board_v2(board).drill_clearance_violations[0]["rule_id"] == "physical_drill_overlap"
    rules = contract(enforcement_mode="mandatory", via_min_drill_mm=0.35, authorized_via_spans=[[1, 2], [1, 6]])
    rules.named_fab_preset = ManufacturingProfileV2(profile_name="fab", via_min_drill_mm=0.4,
                                                    via_max_drill_mm=0.38, authorized_via_spans=[[1, 2]])
    raw = BoardIRv2()
    fallback = resolve_effective_rules(raw, rules)
    assert fallback.via_min_drill_mm == 0.35 and fallback.manufacturing_status == "fallback_used"
    rules.named_fab_preset.enforcement_mode = "mandatory"
    resolved = resolve_effective_rules(raw, rules)
    assert resolved.via_min_drill_mm == 0.4 and resolved.rule_conflicts
    assert resolved.authorized_via_spans == [[1, 2]]
    assert resolved.effective_rule_digest != fallback.effective_rule_digest


@pytest.mark.parametrize("mode", ["fresh", "optimize"])
def test_f18_snapshot_retention_and_ignore(four_layer, mode):
    board = build_placement_request(four_layer, mode=mode).board
    reference, used = board.layer_stack[1:-1]
    assert board.source_snapshot.source_layer_track_counts[used.layer_id] == 99
    assert [p.route_track for p in board.layer_operation_policies[1:-1]] == ["forbid", "allow"]
    assert reference.pour_nets == used.pour_nets
    assert len(board.vias) == 4
    assert all(not v.net and v.drill_mm == pytest.approx(2.4, abs=0.001) and v.mutation_policy == "preserve"
               for v in board.vias)
    stripped = clear_unlocked_routing(board, evidence_policy="ignore_source_routing_evidence")
    assert not stripped.source_snapshot.source_layer_track_counts
    assert [p.route_track for p in stripped.layer_operation_policies[1:-1]] == ["prefer_avoid", "allow"]
    assert stripped.source_snapshot.preserved_feature_fingerprints == board.source_snapshot.preserved_feature_fingerprints
    assert audit_board_v2(stripped, routing=RoutingResultV2()).preserved_feature_violations



def test_drill_against_cutout_and_foreign_copper_on_unused_land():
    cutout = GeometryRegion(region_id="cut", kind="cutout",
                            outer_ring_mm=[(0.2, -1), (1, -1), (1, 1), (0.2, 1)])
    trace = TrackV2(id="line", layer_id=6, net="other", start_x_mm=-1, start_y_mm=0.25,
                    end_x_mm=1, end_y_mm=0.25, width_mm=0.1)
    board = BoardIRv2(active_copper_layers=[1, 6, 2], geometry_regions=[cutout], tracks=[trace],
                      vias=[via("v", 0, unused_inner_layers=[6])])
    report = audit_board_v2(board, contract=contract(drill_to_edge_mm=0.1, hole_to_copper_clearance_mm=0.1))
    assert {e["rule_id"] for e in report.drill_clearance_violations} == {"drill_to_edge", "hole_to_copper"}


@pytest.mark.skipif(not rust_router.find_rust_router(), reason="requires Rust release")
def test_i9_atomic_promotion_and_wall_profile(tmp_path, monkeypatch):
    from coopt_v2.eval import full_benchmark

    report = full_benchmark.run_full_benchmark(BOARDS[0], router="rust", rounds=0, out_dir=tmp_path)
    assert not (tmp_path / "winner.candidate.epcb2").exists()
    timing = report["timing_profile_ms"]
    assert set(timing) == {
        "source_load_ms", "rule_resolve_ms", "placement_ms", "request_bytes", "response_bytes",
        "python_encode_ms", "spawn_transport_ms", "rust_parse_ms", "world_build_ms", "routing_search_ms",
        "connectivity_ms", "python_decode_ms", "audit_ms", "writeback_reload_ms", "total_wall_ms",
    }
    assert timing["total_wall_ms"] > timing["spawn_transport_ms"] > 0
    published = Path(report["written_pcb"])
    original = published.read_bytes()

    def corrupt_candidate(path):
        board = load_board_v2(path)
        if path.name == "winner.candidate.epcb2":
            board.vias[0].drill_mm += 0.001
        return board

    monkeypatch.setattr(full_benchmark, "load_board_v2", corrupt_candidate)
    with pytest.raises(ValueError, match="drill_inventory_digest"):
        full_benchmark.run_full_benchmark(BOARDS[0], router="rust", rounds=0, out_dir=tmp_path)
    assert published.read_bytes() == original
