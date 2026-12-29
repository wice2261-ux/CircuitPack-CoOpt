from pathlib import Path

import pytest
from shapely.geometry import box

from coopt_v2._geometry import courtyard_world, pad_center_world
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.place_benchmark import build_placement_request
from coopt_v2.placer.cpsat_placer import CPSATPlacementEngineV2
from coopt_v2.planner.placement import PlacementScorer, pose_map
from coopt_v2.protocol import (
    BBox2D, BoardIRv2, ComponentV2, Contractv2, PadV2, PlacementRequestV2, SpatialLockV2,
)
from cpco.engines.coopt_v2_bridge import contract_v1_to_v2
from cpco.eprj3.reader import load_board
from cpco.ir import BoardIR, ComponentInstance
from cpco.llm.agent_loop import apply_upstream_semantic_patch, compile_upstream_semantic_contract
from cpco.llm.constraints_compiler import compile_constraints
from cpco.orchestrator.coopt import derive_default_contract


def test_outward_language():
    board = BoardIR(project_name="fixture", components=[ComponentInstance(id="a", designator="J7")])
    for text in ("J7 朝外", "J7 接口朝板边", "J7 贴在板左边，接口朝外"):
        lock, = compile_constraints(board, text, mode="rule")[0].spatial_locks
        assert (lock.lock_type, lock.facing) == ("board_edge", "OUTWARD")
    assert lock.edge == "LEFT"


@pytest.mark.parametrize("edge,angle", [("LEFT", 270), ("RIGHT", 90), ("TOP", 180), ("BOTTOM", 0)])
def test_rear_contacts_rotate_away_from_mouth(edge, angle):
    c = ComponentV2(id="socket", designator="J7", x_mm=5, y_mm=5, angle_deg=90,
                    courtyard_polygon_mm=list(box(-2, -1.75, 2, 1).exterior.coords),
                    pads=[PadV2(pad_number=str(k), rel_x_mm=k, rel_y_mm=.6,
                                width_mm=.4, height_mm=.4, net=str(k)) for k in (-1, 1)])
    board = BoardIRv2(components=[c], board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    lock = SpatialLockV2(comp_ref=c.designator, lock_type="board_edge", edge=edge, facing="OUTWARD",
                         mating_clearance_mm=3, allow_courtyard_overhang=True)
    request = PlacementRequestV2(board=board, contract=Contractv2(spatial_locks=[lock]))
    scorer = PlacementScorer(request)
    plan = CPSATPlacementEngineV2().place(request)
    pose, = plan.poses
    assert pose.angle_deg == angle
    assert scorer.legal(plan)
    assert courtyard_world(c, pose).distance(box(0, 0, 10, 10).boundary) <= .001
    poses = pose_map(board, plan)
    # An obstacle beyond the board still obstructs the external insertion path.
    if edge == "LEFT":
        poses["blocker"] = pose
        assert not scorer.mating_legal(poses, {
            c.id: courtyard_world(c, pose),
            "blocker": box(-2, pose.y_mm - .2, -1, pose.y_mm + .2),
        })


def test_board_a_rule_contract_and_real_mating_face():
    path = Path(__file__).parents[1] / "benchmarks/boards/BoardA_USB_Power/pcb/PCB1.epcb2"
    request = build_placement_request(path, contract_mode="generic")
    board = request.board
    raw = contract_v1_to_v2(board, derive_default_contract(load_board(path)), derived=True)
    request.contract = compile_upstream_semantic_contract(board, raw, mode="rule", client=None)[0]
    connector = next(c for c in board.components if c.designator == "USB1")
    lock = next(l for l in request.contract.spatial_locks if l.comp_ref == connector.designator)
    assert (lock.facing, lock.edge) == ("OUTWARD", "BOTTOM")
    assert lock.mating_clearance_mm > 0
    plan = CPSATPlacementEngineV2().place(request)
    poses = pose_map(board, plan)
    pose = poses[connector.id]
    bounds = courtyard_world(connector, pose).bounds
    assert abs(bounds[1] - board.board_outline_bbox.min_y_mm) < .02
    assert all(pad_center_world(p, pose).y > pose.y_mm for p in connector.pads if not p.is_through_hole)
    front = box(bounds[0], bounds[1] - lock.mating_clearance_mm, bounds[2], bounds[1])
    assert all(front.disjoint(courtyard_world(c, poses[c.id])) for c in board.components if c != connector)
    audit = audit_board_v2(board, plan, contract=request.contract)
    assert not audit.board_edge_violations and audit.lexicographic_key()[0] == 0


def test_api_preserves_valid_overhang_and_rejects_negative_depth():
    c = ComponentV2(id="port", designator="J8", x_mm=5, y_mm=1.5,
                    courtyard_polygon_mm=list(box(-2, -2, 2, 1).exterior.coords),
                    pads=[PadV2(pad_number="1", rel_y_mm=.6, width_mm=.4, height_mm=.4)])
    board = BoardIRv2(components=[c], board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    patch = dict(comp_ref=c.id, edge="BOTTOM", lock_type="board_edge", facing="OUTWARD",
                 allow_courtyard_overhang=True, mating_clearance_mm=4)
    contract, changes, warnings = apply_upstream_semantic_patch(
        board, Contractv2(), {"spatial_locks": [patch, dict(patch, mating_clearance_mm=-1)]})
    assert changes and warnings
    lock, = contract.spatial_locks
    assert lock.allow_courtyard_overhang and lock.mating_clearance_mm == 4
    request = PlacementRequestV2(board=board, contract=contract)
    plan = CPSATPlacementEngineV2().place(request)
    assert plan.poses[0].y_mm == 1.5
    assert not audit_board_v2(board, plan, contract=contract).fixed_comp_violations
