"""Behavior of the minimal placement and routing SPI implementations."""

import pytest

from cpco.engines.geometry import bbox_contains, bbox_intersects, component_world_bbox
from cpco.engines.placer import MinimalPlacementEngine
from cpco.ir import BBox2D, BoardIR, ComponentInstance, ConstraintContract, PadInstance
from cpco.ir.board import KeepoutZone
from cpco.ir.constraints import (
    DecouplingConstraint,
    LayerPolicyConstraint,
    ModuleGroupConstraint,
    SpatialLockConstraint,
)
from cpco.spi.models import CongestionHotspot, DecouplingDetour, DiffPairViolation, PlacementRequest, RoutingFeedback


def _box(x0, y0, x1, y1):
    return BBox2D(min_x_mm=x0, min_y_mm=y0, max_x_mm=x1, max_y_mm=y1)


def _part(ref, x, y, **kwargs):
    return ComponentInstance(id=ref.lower(), designator=ref, x_mm=x, y_mm=y, **kwargs)


def _place(board, contract, **kwargs):
    result = MinimalPlacementEngine().place(PlacementRequest(board=board, contract=contract, **kwargs))
    return {pose.designator: pose for pose in result.poses}


def test_placement_respects_fixed_edge_layer_and_forbidden_zones():
    board = BoardIR(
        project_name="placement",
        board_outline_bbox=_box(0, 0, 30, 25),
        components=[
            _part("J1", 5, 3, layer="BOTTOM", layer_id=2),
            _part("U1", 5, 8, layer="BOTTOM", layer_id=2, angle_deg=25),
            _part("C1", 15, 10),
            _part("C2", 20, 13),
            _part("R1", 15, 19),
        ],
        keepouts=[KeepoutZone(id="k", bbox=_box(13, 8, 16, 11), prohibit_types=["COMPONENT"])],
    )
    forbid = _box(19, 12, 22, 15)
    contract = ConstraintContract(
        layer_policy=LayerPolicyConstraint(policy="top_only", locked_layers={"R1": "BOTTOM"}),
        spatial_locks=[
            SpatialLockConstraint(comp_ref="J1", lock_type="board_edge", edge="LEFT"),
            SpatialLockConstraint(comp_ref="U1", lock_type="fixed"),
            SpatialLockConstraint(comp_ref="C2", lock_type="forbid_zone", zone_bbox=forbid),
        ],
    )
    poses = _place(board, contract)
    assert (poses["U1"].x_mm, poses["U1"].y_mm, poses["U1"].angle_deg, poses["U1"].layer) == (
        5, 8, 25, "BOTTOM",
    )
    assert poses["R1"].layer == "BOTTOM"
    edge_bbox = component_world_bbox(board.components[0], poses["J1"])
    assert 0 <= edge_bbox.min_x_mm < 1
    assert poses["J1"].layer == "TOP"
    for index, zone in [(2, board.keepouts[0].bbox), (3, forbid)]:
        comp = board.components[index]
        actual = component_world_bbox(comp, poses[comp.designator])
        assert bbox_contains(board.board_outline_bbox, actual)
        assert not bbox_intersects(actual, zone)


@pytest.mark.parametrize("iteration, anchor_x, passive_x", [(1, 12, 15), (2, 10, 14)])
def test_placement_shifts_rigid_group_then_limits_passive_fallback(iteration, anchor_x, passive_x):
    board = BoardIR(
        project_name="rigid",
        board_outline_bbox=_box(0, 0, 30, 30),
        components=[_part("U1", 10, 10), _part("C1", 13, 10), _part("J1", 20, 20, angle_deg=30)],
    )
    contract = ConstraintContract(module_groups=[ModuleGroupConstraint(
        pack_id="u1",
        members=["C1", "U1"],
        template_offsets_mm={"U1": (0, 0, 0), "C1": (3, 0, 0)},
        core_locked_members=["U1"],
        edge_fallback_tolerance_mm=1,
    )])
    feedback = RoutingFeedback(
        congestion_hotspots=[CongestionHotspot(
            bbox=_box(12, 9, 14, 11), blocking_components=["C1"], push_vectors_mm={"C1": (2, 0)},
        )],
        diff_pair_violations=[DiffPairViolation(
            pair_name="USB", issue="polarity_crossed_near_pads", components=["J1"],
            suggested_action="rotate_180",
        )],
    )
    poses = _place(board, contract, feedback=feedback, iteration=iteration)
    assert poses["U1"].x_mm == pytest.approx(anchor_x)
    assert poses["C1"].x_mm == pytest.approx(passive_x)
    assert poses["J1"].angle_deg == 210
    assert board.components[0].x_mm == 10
    assert board.components[1].x_mm == 13


def test_placement_legalizes_overlap_without_moving_locked_component():
    board = BoardIR(
        project_name="overlap",
        board_outline_bbox=_box(0, 0, 20, 20),
        components=[_part("U1", 8, 8, locked=True), _part("U2", 8, 8)],
    )
    poses = _place(board, ConstraintContract(), iteration=1)
    assert (poses["U1"].x_mm, poses["U1"].y_mm) == (8, 8)
    assert not bbox_intersects(*(component_world_bbox(c, poses[c.designator]) for c in board.components))


def test_placement_pulls_a_decoupling_cap_closer_after_routing_feedback():
    board = BoardIR(
        project_name="decoupling",
        board_outline_bbox=_box(0, 0, 30, 30),
        components=[
            _part("U1", 4, 10, locked=True, pads=[PadInstance(pad_number="2", net="VCC")]),
            _part("C1", 16, 10, pads=[PadInstance(pad_number="1", net="VCC")]),
        ],
    )
    contract = ConstraintContract(decoupling=[DecouplingConstraint(
        cap_ref="C1", target_ic="U1", target_pin="2", power_net="VCC", max_dist_mm=2,
    )])
    feedback = RoutingFeedback(decoupling_detours=[
        DecouplingDetour(cap_ref="C1", target="U1", routed_len_mm=12, limit_mm=2),
    ])
    baseline = _place(board, contract, iteration=0)
    gentle = _place(board, contract, iteration=1)
    corrected = _place(board, contract, iteration=1, feedback=feedback)
    assert baseline["C1"].x_mm == 16
    assert 4 < corrected["C1"].x_mm < gentle["C1"].x_mm < 16
    assert corrected["U1"].x_mm == 4
def test_builtin_engine_aliases():
    from cpco.spi import load_placement_engine, load_routing_engine

    assert load_placement_engine("builtin").name == load_placement_engine("default").name == "coopt-v2-cpsat"
    assert load_routing_engine("builtin").name == load_routing_engine("default").name == "coopt-v2-rust"
    assert load_placement_engine("minimal").name == load_placement_engine("mvp").name == "minimal-placer"
    assert load_routing_engine("minimal").name == load_routing_engine("mvp").name == "minimal-router"
    assert load_placement_engine("identity").name == "identity"
    assert load_routing_engine("passthrough").name == "passthrough"
