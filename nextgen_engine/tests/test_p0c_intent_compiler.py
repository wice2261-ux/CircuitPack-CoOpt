"""P0-C1 contract, compiler and upstream integration, using synthetic board data."""
import json

import pytest
from pydantic import ValidationError

from coopt_v2.adapters.intent_compiler import compile_intent_patch
from coopt_v2.adapters.resolve import resolve_contract_v2
from coopt_v2.keepouts import generate_keepouts
from coopt_v2.planner.urban import derive_urban_zone_hints
from coopt_v2.protocol import BBox2D, BoardIRv2, ComponentV2, Contractv2, IntentPatch
from cpco.cli import _parser
from cpco.ir import BoardIR
from cpco.llm.agent_loop import apply_upstream_semantic_patch
from cpco.orchestrator.coopt import load_contract_file


BOX = BBox2D.from_bounds((2, 3, 12, 13)).model_dump()
NEAR = dict(kind="spatial_relation", relation="near", subject_refs=["C1"], object_refs=["U1"], max_dist_mm=5)
PAIR = dict(name="channel", positive_net="plus", negative_net="minus",
            width_mm=.25, gap_mm=.2, flow_chain=["U1", "U2"], max_vias=1)


@pytest.fixture
def board():
    def component(ref, value, x, pins):
        return ComponentV2(
            id="id-" + ref, designator=ref, value=value, x_mm=x, y_mm=8,
            courtyard_polygon_mm=[(-1, -1), (-1, 1), (1, 1), (1, -1)],
            pads=[dict(pad_id=f"{ref}-{num}", pad_number=num, net=net, width_mm=.3, height_mm=.3)
                  for num, net in pins],
        )

    pins = [("10", "VDD"), ("2", "VDD"), ("3", "plus"), ("4", "minus")]
    return BoardIRv2(
        components=[component("U1", "LDO", 4, pins), component("U2", "IMU", 12, pins),
                    component("C1", "100nF", 8, [("1", "VDD"), ("2", "GND")])],
        board_outline_bbox=BBox2D.from_bounds((0, 0, 24, 16)),
        native_rules=dict(native_track_mm=.18, native_edge_mm=.25,
                          via_min_drill_mm=dict(status="enforced", value=.2)),
    )


def compile_ok(board, base=None, **patch):
    result = compile_intent_patch(board, base or Contractv2(), patch)
    assert not result.errors, result.errors
    assert result.contract.preserve_schematic_pins and result.resolved_v2.preserve_schematic_pins
    assert result.receipts and all(r.intent_id and r.status in ("COMPILED", "PARTIALLY_COMPILED")
                                   for r in result.receipts)
    return result


def test_round_trip_load_and_cli(board, tmp_path):
    base = Contractv2(component_keepouts=[dict(comp_ref="U2")])
    legacy = base.model_dump_json()
    assert "intents" not in legacy and "intent_meta" not in legacy and "except_refs" not in legacy
    assert Contractv2.model_validate_json(legacy).model_dump_json() == legacy
    assert compile_intent_patch(board, base, {}).contract.model_dump_json() == legacy
    current = compile_ok(board, base, intents=[dict(NEAR, intent_id="distance")],
                         intent_meta={"distance": dict(intent_id="distance", tags=["power"])}).contract
    assert current.schema_version == "2.1" and current.spatial_relations[0].intent_id == "distance"
    assert Contractv2.model_validate_json(current.model_dump_json()) == current
    assert resolve_contract_v2(board, current.model_dump())[0] == current
    path = tmp_path / "contract.json"
    path.write_text(current.model_dump_json(), encoding="utf-8")
    _, loaded, messages = load_contract_file(path, BoardIR(project_name="example"))
    assert not messages and loaded == current
    args = _parser().parse_args(["coopt", "project", "--intent-patch", str(path)])
    assert args.intent_patch == path


def test_pipeline_rejects_conflicts_before_placement(board, tmp_path, monkeypatch):
    from cpco.ir import ComponentInstance
    from cpco.orchestrator import coopt

    legacy = BoardIR(project_name="example", components=[ComponentInstance(id="id-U1", designator="U1")])
    monkeypatch.setattr(coopt, "resolve_project_files", lambda _: {"root": tmp_path})
    monkeypatch.setattr(coopt, "load_board", lambda _: legacy)
    monkeypatch.setattr("coopt_v2.adapters.load_board_v2", lambda _: board)
    path = tmp_path / "intent.json"
    path.write_text(json.dumps({"manufacturing": {"profile_name": "test", "via_min_drill_mm": .01}}))
    with pytest.raises(ValueError, match="H0_RULE_CONFLICT"):
        coopt.run_coopt_project(tmp_path, contract=Contractv2(), intent_patch_path=path)


@pytest.mark.parametrize("patch", [
    {"typo": 1}, {"intents": [dict(NEAR, typo=True)]},
    {"intents": [dict(NEAR, min_dist_mm=6)]},
    {"intents": [dict(kind="region_constraint", scope="component_bound")]},
    {"intents": [dict(kind="symmetry_array", pattern="grid", members=["U1", "U2"], layout_slots=[[1, 2]])]},
])
def test_strict_patch(patch):
    with pytest.raises(ValidationError):
        IntentPatch.model_validate(patch)


@pytest.mark.parametrize("guard", [dict(base_revision=9), dict(base_board_digest="old"),
                                    dict(base_contract_digest="old")])
def test_stale_precondition_is_atomic(board, guard):
    base = Contractv2()
    result = compile_intent_patch(board, base, dict(guard, intents=[NEAR]), current_revision=1,
                                  board_digest="board", contract_digest="contract")
    assert result.errors and result.receipts[0].status == "CONFLICTED"
    assert result.contract == base == Contractv2() and not result.changes


def test_future_kinds_are_reported(board):
    result = compile_intent_patch(board, Contractv2(), {
        "eco_request": [{"intent_id": "eco"}],
        "intents": [dict(kind="future_custom_intent", intent_id="imp"), NEAR],
    }, allow_unsupported_passthrough=True)
    assert sorted(r.status for r in result.receipts) == ["COMPILED", "UNSUPPORTED", "UNSUPPORTED"]
    assert len(result.contract.intents) == 1


def test_placement_capabilities_and_upstream(board):
    group = dict(pack_id="supply", members=["U1", "C1"], anchor_ref="U1", mode="rigid",
                 allow_rotation=False, core_locked_members=["U1"], template_offsets_mm={"C1": [4, 0, 0]},
                 allow_edge_fallback_elastic=False, edge_fallback_tolerance_mm=.5)
    patch = dict(
        layer_policy=dict(policy="both", bottom_penalty=13, locked_layers={"U1": "TOP"}),
        spatial_locks=[dict(comp_ref="", lock_type="forbid_zone", zone_bbox=BOX),
                       dict(comp_ref="U2", lock_type="board_edge", edge="RIGHT", facing="OUTWARD",
                            edge_tolerance_mm=.1, allow_courtyard_overhang=True, mating_clearance_mm=2)],
        module_groups=[group],
        mobility_policies=[dict(comp_ref="U2", mode="free", allowed_translation_region=BOX,
                                allowed_rotation=False, max_drift_mm=3, electrical_dependencies=["U1"])],
    )
    result = compile_ok(board, **patch)
    contract = result.resolved_v2
    assert len(result.receipts) >= 5
    assert contract.layer_policy.bottom_penalty == 13 and "TOP" in contract.layer_policy.locked_layers.values()
    zone, edge = contract.spatial_locks
    assert zone.zone_bbox.model_dump() == BOX and not zone.comp_ref
    assert result.contract.spatial_locks[1].edge_tolerance_mm == .1
    assert edge.facing == "OUTWARD" and edge.mating_clearance_mm == 2 and edge.edge_tolerance_mm >= .1
    pack, = contract.module_groups
    assert not pack.allow_rotation and pack.core_locked_members == [pack.anchor_ref]
    assert not pack.allow_edge_fallback_elastic and pack.edge_fallback_tolerance_mm == .5
    policy, = contract.mobility_policies
    assert policy.comp_id == "id-U2" and not policy.allowed_rotation and policy.max_drift_mm == 3
    updated = compile_ok(board, contract, module_groups=[dict(group, members=["U1", "U2"],
                                                             template_offsets_mm={}, allow_rotation=True)])
    assert len(updated.contract.module_groups) == 1
    assert updated.contract.module_groups[0].members != pack.members and updated.contract.module_groups[0].allow_rotation
    upstream, changes, warnings = apply_upstream_semantic_patch(board, Contractv2(), dict(patch, intents=[NEAR]))
    assert changes and not warnings and upstream.spatial_relations and upstream.module_groups
    assert upstream.layer_policy.locked_layers == contract.layer_policy.locked_layers


def test_diff_pairs_and_independent_zone_dimensions(board):
    stages = [dict(comp_id=f"id-{ref}", designator=ref) for ref in PAIR["flow_chain"]]
    hint = dict(hint_id="place", targets=["U1"], preferred_zone="NORTH", zone_bbox=BOX, rationale="cooling")
    result = compile_ok(board, diff_pairs=[dict(PAIR, stages=stages, max_skew_mm=.3)], zone_hints=[hint])
    receipt, = [r for r in result.receipts if r.kind == "diff_pairs"]
    assert receipt.status == "COMPILED"
    assert "independent_auditor" in receipt.consumers
    assert "diff_pair_skew_independent_audit_planned_p1" not in receipt.assumptions
    pair, = result.resolved_v2.diff_pairs
    assert (pair.width_mm, pair.gap_mm, pair.max_skew_mm, pair.max_vias) == (.25, .2, .3, 1)
    assert [s.comp_id for s in pair.stages] == ["id-U1", "id-U2"]
    hints = {h.hint_id: h for h in derive_urban_zone_hints(board, result.contract)}
    assert "U1" in hints["flow:channel"].targets and "U1" in hints["thermal:power"].targets
    updated = compile_ok(board, result.contract, zone_hints=[
        dict(hint, flow_axis="-Y", repel_from=["U2"], min_separation_mm=5)])
    explicit, = updated.contract.zone_hints
    assert explicit.flow_axis == "-Y" and explicit.min_separation_mm == 5 and explicit.zone_bbox.model_dump() == BOX
    inferred = {h.hint_id: h for h in derive_urban_zone_hints(board, updated.contract)}
    assert "U1" not in inferred["flow:channel"].targets and "thermal:power" not in inferred


def test_precise_pin_and_length_budget(board):
    base = Contractv2(decoupling=[dict(cap_ref="C1", target_ic="U1", power_net="VDD")])
    auto = compile_ok(board, base, decoupling_targets={"C1": "U1"})
    assert auto.resolved_v2.decoupling[0].target_endpoint.pad_number == "2"
    result = compile_ok(board, auto.resolved_v2, decoupling_targets={"C1": dict(target_ic="U1", target_pin="10")},
                        decoupling_max_dist_mm={"C1": 1.5}, length_budgets=[
                            dict(intent_id="wire", source_ref="U1", source_pin="3", target_ref="U2",
                                 target_pin="3", net="plus", max_routed_len_mm=15, max_dist_mm=12,
                                 strength="H1", relax_policy={"allow": False})])
    cap, budget = result.resolved_v2.decoupling
    assert cap.target_endpoint.pad_number == cap.target_pin == "10" and cap.max_dist_mm == 1.5
    assert budget.intent_id == "wire" and budget.strength == "H1" and budget.relax_policy == {"allow": False}
    assert budget.cap_endpoint.net == budget.target_endpoint.net == "plus"
    assert budget.max_routed_len_mm == 15 and budget.max_dist_mm == 12


NET_CLASS = dict(name="supply", nets=["VDD"], width_mm=.4, clearance_mm=.2,
                 via_drill_mm=.35, via_diameter_mm=.7, independent_branches=True)


def test_layer_and_manufacturing_rules(board):
    result = compile_ok(
        board, manufacturing=dict(profile_name="fab", copper_to_edge_mm=.3, min_annular_ring_mm=.12),
        named_fab_preset=dict(profile_name="default", via_min_drill_mm=.22),
        layer_policies=[dict(layer_id=2, net_filter=["plus"], region_bbox=BOX, route_track="forbid")],
        run_policy=dict(placement_mode="fresh"), net_classes=[NET_CLASS],
        net_class_neck_down=[dict(net_class_name="supply", min_width_mm=.2, max_length_mm=1)],
    )
    contract = result.contract
    policy, = contract.layer_policies
    assert policy.net_filter == ["plus"] and policy.route_track == "forbid" and policy.region_bbox.model_dump() == BOX
    assert contract.manufacturing.copper_to_edge_mm == .3 and contract.named_fab_preset.via_min_drill_mm == .22
    assert contract.run_policy.placement_mode == "fresh"
    nc, = contract.net_classes
    assert nc.independent_branches and (nc.via_drill_mm, nc.via_diameter_mm) == (.35, .7)
    assert nc.width_profile.neck_down.min_width_mm == .2


@pytest.mark.parametrize("patch", [
    dict(manufacturing=dict(profile_name="fab", copper_to_edge_mm=.1)),
    dict(manufacturing=dict(profile_name="fab", via_min_drill_mm=.1)),
    dict(net_classes=[dict(NET_CLASS, clearance_mm=.1)]),
    dict(net_classes=[dict(NET_CLASS, via_drill_mm=.1)]),
    dict(net_classes=[dict(NET_CLASS, via_diameter_mm=.3)]),
    dict(diff_pairs=[dict(PAIR, width_mm=.01)]),
    dict(diff_pairs=[dict(PAIR, gap_mm=.01)]),
])
def test_h0_native_and_fab_floors(board, patch):
    result = compile_intent_patch(board, Contractv2(), patch)
    assert "H0_RULE_CONFLICT" in " ".join(result.errors)
    assert result.receipts[0].status == "CONFLICTED"


def test_primitives_and_keepout_projection(board):
    result = compile_ok(board, module_groups=[dict(pack_id="pair", members=["U1", "U2"])], intents=[
        dict(NEAR, metric="euclidean_center", object_refs=["pair"]),
        dict(kind="symmetry_array", pattern="linear", members=["U1", "U2"], pitch_x_mm=4,
             sensitive_offsets_mm={"U2": [.2, .1]}),
        dict(kind="region_constraint", scope="component_bound", owner_ref="U1", except_refs=["C1"],
             prohibit_types=["COMPONENT", "VIA"]),
        dict(kind="region_constraint", bbox=BOX, except_refs=["U2"]),
    ])
    contract = result.contract
    relation, = contract.spatial_relations
    assert len(relation.object_refs) == 2
    receipt, = [r for r in result.receipts if r.intent_id == relation.intent_id]
    assert "cpsat_linear_l1_linf_proxy_exact_auditor_check" in receipt.assumptions
    assert set(receipt.consumers) == {"hierarchical_seed", "cpsat_placer", "independent_auditor"}
    assert contract.symmetry_arrays[0].cols == 2
    assert len(contract.region_constraints) == 2 and not contract.spatial_locks
    keepout, = contract.component_keepouts
    assert len(keepout.except_refs) == 2
    assert any("rust_router" in r.consumers for r in result.receipts if r.intent_id == keepout.intent_id)
    region, = generate_keepouts(board, [], {c.id: c for c in board.components}, contract.component_keepouts)
    assert set(region.except_comp_ids) == {"id-U1", "id-C1"}


@pytest.mark.parametrize("patch", [
    dict(intents=[dict(NEAR, relation="between")]),
    dict(intents=[dict(NEAR, relation="inside", region_bbox=BBox2D.from_bounds((41, 21, 45, 23)).model_dump())]),
    dict(intents=[dict(NEAR, strength="H1"), dict(kind="spatial_relation", strength="H1", relation="separate",
                                                 subject_refs=["U1"], object_refs=["C1"], min_dist_mm=8)]),
    dict(intents=[dict(kind="symmetry_array", pattern="linear", members=["U1", "U2"], pitch_x_mm=1)]),
    dict(intents=[dict(kind="symmetry_array", pattern="linear", members=["U1", "id-U1"])]),
    dict(intents=[dict(kind="region_constraint", bbox=BOX, layer_ids=[87])]),
    dict(diff_pairs=[dict(PAIR, negative_net="plus")]),
    dict(layer_policies=[dict(layer_id=5, route_track="forbid")]),
    dict(module_groups=[dict(pack_id="bad", members=["unknown"])]),
    dict(spatial_locks=[dict(comp_ref="U1", lock_type="forbid_zone")]),
    dict(decoupling=[dict(cap_ref="C1", target_ic="U1", target_pin="3", power_net="VDD")]),
])
def test_invalid_semantics_are_attributed(board, patch):
    result = compile_intent_patch(board, Contractv2(), patch)
    assert result.errors and any(r.status == "CONFLICTED" for r in result.receipts)


def test_stable_ids_and_operations(board):
    first = compile_ok(board, intents=[NEAR]).contract
    intent_id = first.intents[0].intent_id
    second = compile_ok(board, intents=[dict(NEAR, max_dist_mm=3)]).contract
    assert second.intents[0].intent_id == intent_id
    updated = compile_ok(board, first, operations=[
        dict(op="update", section="intents", intent_id=intent_id, value={"max_dist_mm": 3}),
        dict(op="add", section="module_groups", value=dict(pack_id="pair", members=["U1", "U2"])),
    ]).contract
    assert updated.intents == second.intents and first.intents[0].max_dist_mm == 5
    removed = compile_ok(board, updated, operations=[
        dict(op="remove", section="module_groups", key="pair"),
        dict(op="remove", section="intents", intent_id=intent_id),
    ]).contract
    assert not removed.intents and not removed.module_groups


@pytest.mark.parametrize("strength,allowed", [("H0", False), ("H1", False), ("H1", True)])
def test_waivers_authorized_only_by_previous_policy(board, strength, allowed):
    authority = dict(strength=strength, relax_policy={"allow": True} if allowed or strength == "H0" else None)
    base = Contractv2(
        module_groups=[dict(pack_id="pair", members=["U1", "U2"], **authority)],
        layer_policy=dict(policy="top_only", locked_layers={"U1": "TOP"}, **authority),
        diff_pairs=[dict(PAIR, **authority)], intents=[dict(NEAR, intent_id="close", **authority)],
        schema_version="2.1",
    )
    for patch in [
        dict(module_groups=[dict(pack_id="pair", mode="elastic")]),
        dict(layer_policy=dict(policy="both")),
        dict(diff_pair_max_vias={"channel": 2}),
        dict(operations=[dict(op="remove", section="intents", intent_id="close")]),
    ]:
        result = compile_intent_patch(board, base, patch)
        assert bool(result.errors) != allowed, (patch, result.errors)
        if not allowed:
            assert result.receipts[0].status == "CONFLICTED" and result.contract == base
