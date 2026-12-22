"""Differential intent, conditional width profiles and bounded electrical refinement."""

import pytest

from coopt_v2.adapters import resolve_contract_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.placer import CPSATPlacementEngineV2
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, Contractv2, DecouplingV2Constraint, DiffPairV2Constraint,
    MobilityPolicy, NeckDownPolicyV2, NetClassV2, PlacementRequestV2, TypedEndpointRef, WidthProfileV2,
)
from test_phase1 import track
from test_phase2_planner import component


@pytest.mark.parametrize("nominal,minimum,gap", [(.5, .2, .1), (.4, .5, .1), (.4, .2, .3)])
def test_invalid_profile_bounds(nominal, minimum, gap):
    neck = NeckDownPolicyV2(min_width_mm=minimum, max_length_mm=1, min_clearance_mm=gap)
    with pytest.raises(ValueError):
        NetClassV2(name="profile", nets=["supply"], width_mm=.4, clearance_mm=.2,
                   width_profile=WidthProfileV2(nominal_width_mm=nominal, neck_down=neck))


def test_only_derived_classes_receive_legacy_provenance(monkeypatch):
    from coopt_v2.adapters import resolve

    board = BoardIRv2()
    rule = NetClassV2(name="profile", nets=["supply"], width_mm=.4, clearance_mm=.2)
    contract = Contractv2(net_classes=[rule])
    monkeypatch.setattr(resolve, "derive_default_contract", lambda board: contract)
    derived = resolve_contract_v2(board)[0].net_classes[0]
    assert derived.provenance == "legacy_derived_contract" and derived.width_profile is None
    assert resolve_contract_v2(board, contract)[0].net_classes[0].provenance == ""


def test_auto_through_lands_require_unambiguous_adjacent_stages(monkeypatch):
    from coopt_v2.adapters import resolve

    board = BoardIRv2(components=[
        component("first", 2, 2, [("P", -.3), ("N", .3)]),
        component("middle", 2, 6, [("P", 1), ("P", -1), ("N", -.7), ("N", .7)]),
        component("last", 2, 10, [("P", -.3), ("N", .3)]),
    ])
    pair = DiffPairV2Constraint(name="link", positive_net="P", negative_net="N",
                                flow_chain=["first", "middle", "last"])
    contract = Contractv2(diff_pairs=[pair])
    monkeypatch.setattr(resolve, "derive_default_contract", lambda board: contract)
    derived = resolve_contract_v2(board)[0].diff_pairs[0]
    assert {e.role: e.pad_id for e in derived.stages[1].endpoint_refs} == {
        "diff_pos_in": "p2", "diff_pos_out": "p1", "diff_neg_in": "p3", "diff_neg_out": "p4"}
    assert resolve_contract_v2(board, contract)[0].diff_pairs[0].intent_status == "ambiguous"
    board.components[-1].y_mm = 3
    assert resolve_contract_v2(board)[0].diff_pairs[0].intent_status == "ambiguous"


def test_resolve_boundary_lands_and_ambiguous_interior():
    left = component("left", 2, 2, [("P", -1), ("P", 1), ("N", 0)])
    middle = component("middle", 6, 3, [("P", -.5), ("N", .5), ("P", 0)])
    right = component("right", 10, 3, [("P", 0), ("N", .5), ("N", -.5)])
    board = BoardIRv2(components=[left, middle, right])
    pair = DiffPairV2Constraint(name="link", positive_net="P", negative_net="N",
                                flow_chain=["left", "middle", "right"])
    contract, warnings = resolve_contract_v2(board, Contractv2(diff_pairs=[pair]))
    resolved, = contract.diff_pairs
    assert resolved.intent_status == "ambiguous"
    assert any("ambiguous stage" in warning for warning in warnings)
    assert sum("ambiguous boundary" in warning for warning in warnings) == 2
    assert {(e.comp_id, e.pad_id) for e in resolved.endpoint_refs if e.role == "generic"} == {
        ("left", "p1"), ("right", "p3"),
    }
    assert {(e.role, e.pad_id) for e in resolved.stages[0].endpoint_refs} == {
        ("diff_pos_out", "p2"), ("diff_neg_out", "p3"),
    }
    assert not audit_board_v2(board, contract=contract).diff_pair_reports[0].flow_chain_pass
    assert resolve_contract_v2(board, contract)[0] == contract
    pair.endpoint_refs = [
        TypedEndpointRef(comp_id=middle.id, designator=middle.designator, pad_number=pin,
                         net="P", role=role)
        for pin, role in [("3", "diff_pos_in"), ("1", "diff_pos_out")]
    ]
    explicit = resolve_contract_v2(board, Contractv2(diff_pairs=[pair]))[0].diff_pairs[0]
    assert explicit.intent_status == "resolved"
    assert [(e.role, e.pad_number) for e in explicit.stages[1].endpoint_refs if e.net == "P"] == [
        ("diff_pos_in", "3"), ("diff_pos_out", "1"),
    ]


@pytest.mark.parametrize("blocked", [False, True])
def test_small_plateau_respects_verification(blocked):
    # Manhattan lengths and summed excess are constant along this horizontal
    # interval. A small displacement satisfies one Euclidean ceiling. The
    # second remains impossible and must not veto the entire refinement.
    a = component("left", 2, 2, [("supply", 0)], fixed=True)
    b = component("right", 7, 4, [("supply", 0)], fixed=True)
    cap = component("cap", 4.3, 3, [("supply", 0)])
    tracks = [track("obstacle", (3.8, 2), (3.8, 4), net="other")] if blocked else []
    board = BoardIRv2(components=[a, b, cap], tracks=tracks)
    contract, _ = resolve_contract_v2(board, Contractv2(
        mobility_policies=[MobilityPolicy(comp_ref="cap", allowed_rotation=False,
                                          allowed_translation_region=BBox2D.from_bounds((3.9, 2.99, 4.3, 3.01)))],
        decoupling=[DecouplingV2Constraint(cap_ref="cap", target_ic=ref,
                                           power_net="supply", max_dist_mm=radius)
                    for ref, radius in [("left", 2.4), ("right", 1)]],
    ))
    assert not any(d.geom_pass for d in audit_board_v2(board, contract=contract).decoupling_reports)
    plan = CPSATPlacementEngineV2().place(PlacementRequestV2(board=board, contract=contract))
    report = audit_board_v2(board, plan, contract=contract)
    assert report.lexicographic_key()[0] == 0
    assert [item.geom_pass for item in report.decoupling_reports] == [not blocked, False]
    assert plan.poses[-1].x_mm == pytest.approx(4.3 if blocked else 3.9)


def test_halo_excludes_structural_boardwide_rails_independently_of_net_name():
    from coopt_v2.placer.halo import compute_routing_halos_mm

    def make_board(rail_name):
        comps = [component("hub", 5, 5, [(rail_name, i * 0.4) for i in range(6)] + [("sig_a", 0), ("sig_b", 0.5)])]
        for i in range(5):
            comps.append(component(f"p{i}", i * 2, 1, [(rail_name, 0), (f"s{i}", 0.5)]))
        return BoardIRv2(components=comps)

    halos_gnd = compute_routing_halos_mm(make_board("GND"), Contractv2())
    halos_renamed = compute_routing_halos_mm(make_board("NET_REF_99"), Contractv2())
    assert halos_gnd == halos_renamed
    # Six shared-rail pads on hub must not inflate its signal escape halo.
    assert halos_renamed["hub"] < 0.25
