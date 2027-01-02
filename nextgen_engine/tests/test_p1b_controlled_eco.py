"""P1-B unit tests for EcoRequest, digest checks, scope derivation, and atomic rollback."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from coopt_v2.orchestrator.eco import (
    _build_placement_contract,
    compute_eco_digests,
    derive_eco_scope,
    run_controlled_eco,
)
from coopt_v2.protocol import (
    BBox2D,
    BoardIRv2,
    ComponentPoseV2,
    ComponentV2,
    Contractv2,
    EcoRequest,
    EngineCapabilities,
    IntentPatch,
    LayerPolicyV2,
    NetV2,
    PadV2,
    PlacementPlanV2,
    RoutingEngineV2,
    RoutingOutputV2,
    RoutingRequestV2,
    RoutingResultV2,
    SpatialLockV2,
    SpatialRelation,
    TrackV2,
    ViaV2,
)
from coopt_v2.query import EngineeringSession


def _make_board(*, with_tracks: bool = True, include_tht: bool = False) -> BoardIRv2:
    comps = [
        ComponentV2(
            id="c_u1",
            designator="U1",
            x_mm=10.0,
            y_mm=10.0,
            pads=[
                PadV2(pad_number="1", net="SIG_A", rel_x_mm=0.5, rel_y_mm=0.0, width_mm=0.4, height_mm=0.4),
                PadV2(pad_number="2", net="PROT_SIG", rel_x_mm=-0.5, rel_y_mm=0.0, width_mm=0.4, height_mm=0.4),
            ],
        ),
        ComponentV2(
            id="c_c1",
            designator="C1",
            x_mm=12.0,
            y_mm=10.0,
            pads=[
                PadV2(pad_number="1", net="SIG_A", rel_x_mm=-0.5, rel_y_mm=0.0, width_mm=0.4, height_mm=0.4),
                PadV2(pad_number="2", net="GND", rel_x_mm=0.5, rel_y_mm=0.0, width_mm=0.4, height_mm=0.4),
            ],
        ),
        ComponentV2(
            id="c_r2",
            designator="R2",
            x_mm=30.0,
            y_mm=10.0,
            pads=[
                PadV2(pad_number="1", net="PROT_SIG", rel_x_mm=-0.5, rel_y_mm=0.0, width_mm=0.4, height_mm=0.4),
                PadV2(pad_number="2", net="GND", rel_x_mm=0.5, rel_y_mm=0.0, width_mm=0.4, height_mm=0.4),
            ],
        ),
    ]
    if include_tht:
        comps.append(
            ComponentV2(
                id="c_j1",
                designator="J1",
                x_mm=20.0,
                y_mm=20.0,
                pads=[
                    PadV2(
                        pad_number="1",
                        net="SIG_B",
                        rel_x_mm=0.0,
                        rel_y_mm=0.0,
                        width_mm=1.2,
                        height_mm=1.2,
                        layer_id=11,
                        is_through_hole=True,
                        hole_mm=0.8,
                    ),
                ],
            )
        )
    tracks = []
    vias = []
    if with_tracks:
        tracks = [
            TrackV2(
                id="t_sig_a",
                net="SIG_A",
                layer_id=1,
                start_x_mm=10.5,
                start_y_mm=10.0,
                end_x_mm=11.5,
                end_y_mm=10.0,
                width_mm=0.2,
            ),
            TrackV2(
                id="t_prot_1",
                net="PROT_SIG",
                layer_id=1,
                start_x_mm=9.5,
                start_y_mm=10.0,
                end_x_mm=9.5,
                end_y_mm=14.0,
                width_mm=0.2,
            ),
            TrackV2(
                id="t_prot",
                net="PROT_SIG",
                layer_id=1,
                start_x_mm=9.5,
                start_y_mm=14.0,
                end_x_mm=29.5,
                end_y_mm=14.0,
                width_mm=0.2,
            ),
            TrackV2(
                id="t_prot_2",
                net="PROT_SIG",
                layer_id=1,
                start_x_mm=29.5,
                start_y_mm=14.0,
                end_x_mm=29.5,
                end_y_mm=10.0,
                width_mm=0.2,
            ),
            TrackV2(
                id="t_in_region",
                net="REG_NET",
                layer_id=1,
                start_x_mm=29.5,
                start_y_mm=8.5,
                end_x_mm=31.0,
                end_y_mm=8.5,
                width_mm=0.2,
            ),
        ]
        vias = [
            ViaV2(
                id="v_prot",
                net="PROT_SIG",
                x_mm=20.0,
                y_mm=14.0,
                drill_mm=0.3,
                diameter_mm=0.6,
                layer_ids=[1, 2],
            ),
        ]
    return BoardIRv2(
        project_name="synth_eco",
        board_outline_bbox=BBox2D.from_bounds((0.0, 0.0, 40.0, 30.0)),
        active_copper_layers=[1, 2],
        components=comps,
        nets=[NetV2(name="SIG_A"), NetV2(name="PROT_SIG"), NetV2(name="GND"), NetV2(name="REG_NET")],
        tracks=tracks,
        vias=vias,
    )


class _StubRouter(RoutingEngineV2):
    def __init__(self, *, mutate_protected: bool = False):
        self.mutate_protected = mutate_protected
        self.last_request: RoutingRequestV2 | None = None

    def describe(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_name="stub_eco_router",
            engine_version="1.0",
            role="routing",
            supports_local_window=True,
        )

    def route(self, request: RoutingRequestV2) -> RoutingOutputV2:
        self.last_request = request
        prev = request.previous_routing or RoutingResultV2.from_board(request.board)
        poses = {p.comp_id: p for p in request.placement.poses}
        tracks = [t.model_copy(deep=True) for t in prev.tracks]
        vias = [v.model_copy(deep=True) for v in prev.vias]

        if self.mutate_protected:
            for t in tracks:
                if t.net == "PROT_SIG":
                    t.end_y_mm += 0.5
        else:
            # Reconnect SIG_A cleanly between U1.1 and C1.1.
            u1_pose = poses["c_u1"]
            c1_pose = poses["c_c1"]
            tracks = [t for t in tracks if t.net != "SIG_A" or t.locked]
            tracks.append(
                TrackV2(
                    id="t_sig_a_eco",
                    net="SIG_A",
                    layer_id=1,
                    start_x_mm=u1_pose.x_mm + 0.5,
                    start_y_mm=u1_pose.y_mm,
                    end_x_mm=c1_pose.x_mm - 0.5,
                    end_y_mm=c1_pose.y_mm,
                    width_mm=0.2,
                    ownership="router_generated",
                )
            )
        return RoutingOutputV2(result=RoutingResultV2(engine_name="stub_eco_router", tracks=tracks, vias=vias))


def test_eco_request_validation():
    # Reject unknown fields (extra="forbid").
    with pytest.raises(ValidationError):
        EcoRequest(target_comp_refs=["C1"], unknown_field=123)

    # Reject empty request.
    with pytest.raises(ValidationError):
        EcoRequest()

    # Reject unordered local_window.
    with pytest.raises(ValidationError):
        EcoRequest(local_window=BBox2D.from_bounds((5.0, 0.0, 5.0, 10.0)))

    # Reject unordered protected_regions.
    with pytest.raises(ValidationError):
        EcoRequest(
            target_comp_refs=["C1"],
            protected_regions=[BBox2D.from_bounds((0.0, 10.0, 5.0, 2.0))],
        )

    # Reject out-of-range caps.
    with pytest.raises(ValidationError):
        EcoRequest(target_comp_refs=["C1"], max_unfreeze_hops=3)
    with pytest.raises(ValidationError):
        EcoRequest(target_comp_refs=["C1"], max_unfreeze_comps=25)


def test_eco_digests_match_engineering_session_and_reject_stale():
    board = _make_board()
    contract = Contractv2(
        spatial_locks=[SpatialLockV2(comp_ref="U1", lock_type="fixed")],
    )
    session = EngineeringSession.from_board(board, contract)
    bd, cd, rd = compute_eco_digests(board, contract)
    assert (bd, cd, rd) == (session.board_digest, session.contract_digest, session.rule_digest)

    # Missing digest when require_base_digest=True.
    res = run_controlled_eco(
        board, contract, EcoRequest(target_comp_refs=["C1"]),
        router=_StubRouter(), require_base_digest=True,
    )
    assert not res.report.accepted
    assert not res.report.rollback_applied
    assert any("STALE_BASE_DIGEST" in r for r in res.report.rejection_reasons)

    # Wrong board/contract/rule digests.
    for kw in (
        {"base_board_digest": "sha256:bad"},
        {"base_board_digest": bd, "base_contract_digest": "sha256:bad"},
        {"base_board_digest": bd, "base_contract_digest": cd, "base_rule_digest": "sha256:bad"},
    ):
        res = run_controlled_eco(
            board, contract, EcoRequest(target_comp_refs=["C1"], **kw),
            router=_StubRouter(), require_base_digest=True,
        )
        assert not res.report.accepted
        assert any("STALE_BASE_DIGEST" in r for r in res.report.rejection_reasons)

    # Matching digests pass gate.
    res = run_controlled_eco(
        board,
        contract,
        EcoRequest(
            base_board_digest=bd,
            base_contract_digest=cd,
            base_rule_digest=rd,
            target_comp_refs=["C1"],
            max_unfreeze_hops=0,
        ),
        router=_StubRouter(),
        require_base_digest=True,
    )
    assert res.report.accepted, res.report.rejection_reasons


def test_protected_comp_and_region_zero_disturbance():
    board = _make_board()
    contract = Contractv2(layer_policy=LayerPolicyV2(policy="both"))
    orig_board = board.model_copy(deep=True)
    orig_contract = contract.model_copy(deep=True)

    eco_req = EcoRequest(
        target_comp_refs=["C1"],
        protected_comp_refs=["U1"],
        protected_regions=[BBox2D.from_bounds((28.0, 8.0, 32.0, 12.0))],
        protected_nets=["PROT_SIG"],
        max_unfreeze_hops=0,
    )
    stub = _StubRouter()
    res = run_controlled_eco(board, contract, eco_req, router=stub)
    assert res.report.accepted, res.report.rejection_reasons
    assert not res.report.rollback_applied
    assert res.report.disturbed_protected_comps == []
    assert res.report.protected_route_violations == []
    assert "c_u1" in res.report.protected_comp_ids
    assert "c_r2" in res.report.protected_comp_ids
    assert "c_c1" in res.report.unfrozen_comp_ids
    assert "PROT_SIG" not in res.report.rerouted_nets

    # Confirm router received locked=True on protected copper.
    assert stub.last_request is not None
    prev_tracks = {t.id: t for t in stub.last_request.previous_routing.tracks}
    prev_vias = {v.id: v for v in stub.last_request.previous_routing.vias}
    assert prev_tracks["t_prot"].locked is True
    assert prev_tracks["t_in_region"].locked is True
    assert prev_vias["v_prot"].locked is True

    # Confirm protected component poses unchanged.
    poses = {p.comp_id: p for p in res.placement.poses}
    assert (poses["c_u1"].x_mm, poses["c_u1"].y_mm, poses["c_u1"].layer) == (10.0, 10.0, "TOP")
    assert (poses["c_r2"].x_mm, poses["c_r2"].y_mm, poses["c_r2"].layer) == (30.0, 10.0, "TOP")

    # Confirm inputs were not mutated.
    assert board == orig_board
    assert contract == orig_contract

    # Confirm naughty router disturbing protected track triggers atomic rollback.
    bad_stub = _StubRouter(mutate_protected=True)
    rolled = run_controlled_eco(board, contract, eco_req, router=bad_stub)
    assert not rolled.report.accepted
    assert rolled.report.rollback_applied
    assert "t_prot" in rolled.report.protected_route_violations
    assert any("PROTECTED_ROUTE_VIOLATION:t_prot" in r for r in rolled.report.rejection_reasons)
    rolled_tracks = {t.id: t for t in rolled.routing.tracks}
    assert rolled_tracks["t_prot"].end_y_mm == 14.0


def test_protected_target_and_net_conflicts_rejected():
    board = _make_board()
    contract = Contractv2()
    scope_comp = derive_eco_scope(
        board, contract,
        EcoRequest(target_comp_refs=["U1"], protected_comp_refs=["U1"]),
    )
    assert "PROTECTED_TARGET_CONFLICT:U1" in scope_comp.conflicts

    scope_net = derive_eco_scope(
        board, contract,
        EcoRequest(target_nets=["PROT_SIG"], protected_nets=["PROT_SIG"]),
    )
    assert "PROTECTED_NET_CONFLICT:PROT_SIG" in scope_net.conflicts

    res = run_controlled_eco(
        board, contract,
        EcoRequest(target_comp_refs=["U1"], protected_comp_refs=["U1"]),
        router=_StubRouter(),
    )
    assert not res.report.accepted
    assert "PROTECTED_TARGET_CONFLICT:U1" in res.report.rejection_reasons


def test_intent_regression_triggers_atomic_rollback():
    board = _make_board(with_tracks=False)
    contract = Contractv2(
        schema_version="2.1",
        layer_policy=LayerPolicyV2(policy="both"),
        spatial_locks=[
            SpatialLockV2(comp_ref="U1", lock_type="fixed"),
            SpatialLockV2(comp_ref="R2", lock_type="fixed"),
        ],
        intents=[
            SpatialRelation(
                intent_id="keep_c1_near_u1",
                strength="S2",
                relation="near",
                subject_refs=["C1"],
                object_refs=["U1"],
                max_dist_mm=3.0,
            ),
        ],
    )
    base_placement = PlacementPlanV2.from_board(board)
    eco_req = EcoRequest(
        target_comp_refs=["C1"],
        protected_intent_ids=["keep_c1_near_u1"],
        max_unfreeze_hops=0,
        intent_patch=IntentPatch(
            intents=[
                SpatialRelation(
                    intent_id="pull_c1_near_r2",
                    strength="H1",
                    relation="near",
                    subject_refs=["C1"],
                    object_refs=["R2"],
                    max_dist_mm=5.0,
                ),
            ],
        ),
    )
    res = run_controlled_eco(
        board, contract, eco_req,
        baseline_placement=base_placement,
        router=_StubRouter(),
    )
    assert not res.report.accepted
    assert res.report.rollback_applied
    assert "keep_c1_near_u1" in res.report.regressed_intent_ids
    assert "INTENT_REGRESSION:keep_c1_near_u1" in res.report.rejection_reasons
    # Atomic rollback preserves exact baseline pose for C1.
    c1_pose = next(p for p in res.placement.poses if p.comp_id == "c_c1")
    assert (c1_pose.x_mm, c1_pose.y_mm) == (12.0, 10.0)


def test_eco_with_intent_patch_and_dynamic_side_flip():
    board = _make_board(with_tracks=False, include_tht=True)
    contract = Contractv2(
        layer_policy=LayerPolicyV2(policy="both"),
        spatial_locks=[SpatialLockV2(comp_ref="U1", lock_type="fixed")],
    )
    eco_req = EcoRequest(
        target_comp_refs=["C1"],
        max_unfreeze_hops=1,
        allow_dynamic_side_flip=True,
        intent_patch=IntentPatch(
            intents=[
                SpatialRelation(
                    intent_id="c1_near_u1",
                    strength="S1",
                    relation="near",
                    subject_refs=["C1"],
                    object_refs=["U1"],
                    max_dist_mm=6.0,
                ),
            ],
        ),
    )
    scope = derive_eco_scope(board, contract, eco_req)
    p_contract = _build_placement_contract(board, contract, scope, allow_dynamic_side_flip=True)
    side_policies = [p for p in p_contract.side_policies if p.intent_id == "eco_dynamic_side_flip"]
    assert len(side_policies) == 1
    assert "C1" in side_policies[0].comp_refs
    assert "U1" not in side_policies[0].comp_refs
    assert "J1" not in side_policies[0].comp_refs
    assert len(side_policies[0].comp_refs) <= 15

    res = run_controlled_eco(board, contract, eco_req, router=_StubRouter())
    assert res.report.accepted, res.report.rejection_reasons
    assert any(r["intent_id"] == "c1_near_u1" and r["status"] == "COMPILED" for r in res.report.intent_receipts)
