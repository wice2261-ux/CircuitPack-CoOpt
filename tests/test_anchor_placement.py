"""Anchor protocol, layout intent and from-scratch placement of a real four-layer board."""

from math import hypot
from pathlib import Path
from random import Random
from time import perf_counter

import pytest

from coopt_v2._geometry import courtyard_world
from coopt_v2.adapters import load_board_v2, writeback_v2
from coopt_v2.eval import audit_board_v2
from coopt_v2.placer import CPSATPlacementEngineV2
from coopt_v2.planner.mating import EDGES, opening_edge
from coopt_v2.planner.placement import PlacementScorer, pose_map
from coopt_v2.protocol import (
    AnchorHintV2, BBox2D, BoardIRv2, ComponentV2, Contractv2, PlacementPlanV2,
    PlacementRequestV2, RoutingOutputV2, RoutingResultV2,
)
from cpco.engines.coopt_v2_bridge import contract_v1_to_v2, contract_v2_to_v1
from cpco.eprj3 import RecordStream
from cpco.eprj3.reader import load_board
from cpco.ir import AnchorHint
from cpco.llm.agent_loop import apply_upstream_patch, build_upstream_digest
from cpco.llm.constraints_compiler import apply_constraint_patch
from cpco.orchestrator.coopt import derive_default_contract, run_coopt_project


PROJECT = Path(__file__).parents[1] / "benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3"


@pytest.mark.parametrize("model", [AnchorHint, AnchorHintV2])
def test_anchor_validation(model):
    raw = dict(comp_ref="X1", x_mm=1, y_mm=2)
    hint = model(**raw)
    assert (hint.radius_mm, hint.priority, hint.angle_deg, hint.lock_rotation) == (4, "core", None, False)
    for invalid in (dict(radius_mm=-1), dict(angle_deg=45), dict(priority="unknown"), dict(x_mm=float("nan"))):
        with pytest.raises(ValueError):
            model(**(raw | invalid))


def test_patch_clamps_origin_validates_refs_and_round_trips():
    legacy = load_board(PROJECT)
    board = load_board_v2(PROJECT)
    part = board.components[0]
    raw = dict(comp_ref=part.id, x_mm=-7, y_mm=90, radius_mm=2, angle_deg=90,
               lock_rotation=True, priority="peripheral")
    patch = {"anchor_hints": [raw, dict(raw, comp_ref="missing")]}
    contract, report = apply_constraint_patch(legacy, patch)
    assert report["warnings"]
    resolved = contract_v1_to_v2(board, contract)
    assert contract_v2_to_v1(resolved).anchor_hints == contract.anchor_hints
    base = Contractv2()
    changed, changes, warnings = apply_upstream_patch(board, base, patch)
    assert changes == [f"anchor_hint:{part.id}"] and "missing" in " ".join(warnings)
    assert not base.anchor_hints
    hint, = changed.anchor_hints
    assert [hint] == resolved.anchor_hints
    assert hint.model_dump() == dict(raw, x_mm=0, y_mm=board.board_outline_bbox.max_y_mm)
    updated, changes, warnings = apply_upstream_patch(board, changed, {
        "anchor_hints": [dict(raw, comp_ref=part.designator, x_mm=4), dict(raw, radius_mm=-1)]
    })
    assert changes == [f"anchor_hint:{part.designator}"] and warnings
    assert len(updated.anchor_hints) == 1 and updated.anchor_hints[0].x_mm == 4


def test_anchor_forces_placement_on_large_legal_preview(monkeypatch):
    from coopt_v2.orchestrator import coopt_v2
    from coopt_v2.router import RustRoutingEngineV2

    class PlacementRequested(Exception):
        pass

    def capture(self, request):
        hint, = request.contract.anchor_hints
        assert hint.comp_ref == "U3"
        raise PlacementRequested

    monkeypatch.setattr(coopt_v2, "large_preview", lambda board, mode: True)
    monkeypatch.setattr(RustRoutingEngineV2, "route", lambda self, req: RoutingOutputV2(result=RoutingResultV2()))
    monkeypatch.setattr(CPSATPlacementEngineV2, "place", capture)
    with pytest.raises(PlacementRequested):
        run_coopt_project(
            PROJECT, agent_mode="api", repour_mode="off", emit_report_html=False, time_budget_s=1,
            llm_responder=lambda payload: {"anchor_hints": [{"comp_ref": "U3", "x_mm": 11, "y_mm": 13}]},
        )


def test_zero_radius_rotation_lock_and_coincident_hints():
    parts = [ComponentV2(id=str(i), designator=f"X{i}", x_mm=1 + i, y_mm=1) for i in range(2)]
    board = BoardIRv2(components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    hints = [
        AnchorHintV2(comp_ref="0", x_mm=6, y_mm=5, radius_mm=0, angle_deg=90, lock_rotation=True),
        AnchorHintV2(comp_ref="X1", x_mm=6, y_mm=5, radius_mm=1, priority="peripheral"),
    ]
    req = PlacementRequestV2(board=board, contract=Contractv2(anchor_hints=hints))
    plan = CPSATPlacementEngineV2().place(req)
    assert PlacementScorer(req).legal(plan)
    a, b = (pose_map(board, plan)[c.id] for c in parts)
    assert (a.x_mm, a.y_mm, a.angle_deg) == (6, 5, 90)
    assert 0 < hypot(b.x_mm - 6, b.y_mm - 5) <= 1


def test_disk_expansion_only_for_conflicting_hints():
    parts = [ComponentV2(id=str(i), designator=f"X{i}", x_mm=1+i, y_mm=1) for i in range(3)]
    board = BoardIRv2(components=parts, board_outline_bbox=BBox2D.from_bounds((0, 0, 10, 10)))
    hints = [AnchorHintV2(comp_ref=p.id, x_mm=x, y_mm=5, radius_mm=0)
             for p, x in zip(parts, [5, 5, 8])]
    req = PlacementRequestV2(board=board, contract=Contractv2(anchor_hints=hints), mode="fresh")
    plan = CPSATPlacementEngineV2().place(req)
    assert PlacementScorer(req).legal(plan)
    poses = pose_map(board, plan)
    assert (poses["2"].x_mm, poses["2"].y_mm) == (8, 5)
    # Both empty synthetic footprints have a 0.5 mm square courtyard.
    assert sum(hypot(poses[i].x_mm-5, poses[i].y_mm-5) for i in ("0", "1")) == pytest.approx(.5)


def scramble_pcb(destination):
    """Round-trip a grid import, removing all routing and cached pour geometry."""
    pcb = PROJECT.parent / "pcb/PCB1.epcb2"
    source = load_board_v2(pcb)
    grid = PlacementPlanV2.from_board(source)
    for i, pose in enumerate(grid.poses):
        pose.x_mm = 5 + (i % 9) * 5
        pose.y_mm = 5 + (i // 9) * 26 / 6
    writeback_v2(pcb, grid, RoutingResultV2(), destination, clear_unlocked_fills=True)
    # Four source vias survive the routing writer's retention policy.
    stream = RecordStream.load(destination)
    doc, = stream.sections("PCB")
    stream.records[:] = [r for r in stream.records if r.doc_index != doc.doc_index or r.kind != "VIA"]
    stream.save(destination)
    return source


@pytest.fixture(scope="module")
def scrambled(tmp_path_factory):
    pcb = tmp_path_factory.mktemp("grid") / "PCB1.epcb2"
    source = scramble_pcb(pcb)
    board = load_board_v2(pcb)
    assert len(board.components) == 61 and not board.tracks and not board.vias
    assert len(audit_board_v2(board).overlap_pairs) == 16
    derived = derive_default_contract(load_board(pcb))
    contract = contract_v1_to_v2(board, derived, derived=True)
    for constraints in (derived, contract):
        groups = [g for g in constraints.module_groups if len(g.members) > 1]
        assert groups and all(g.mode == "elastic" for g in groups)
    return source, board, contract


def test_scrambled_digest_and_clean_reference(scrambled):
    _, board, contract = scrambled
    digest = build_upstream_digest(board, contract)
    assert digest["overlaps"] == 16
    assert len(digest["components"]) == 61
    poses = pose_map(board, PlacementPlanV2.from_board(board))
    for row in digest["components"]:
        part = next(c for c in board.components if c.designator == row["ref"])
        x0, y0, x1, y1 = courtyard_world(part, poses[part.id]).bounds
        assert row["size_mm"] == [round(x1 - x0, 2), round(y1 - y0, 2)]
    clean = derive_default_contract(load_board(PROJECT))
    assert any(g.mode == "rigid" and len(g.members) > 1 for g in clean.module_groups)


def test_fresh_seed_survives_exhausted_solver_budget(scrambled):
    _, board, contract = scrambled
    request = PlacementRequestV2(board=board, contract=contract, mode="fresh", time_budget_s=.001)
    plan = CPSATPlacementEngineV2().place(request)
    assert PlacementScorer(request).legal(plan)
    assert len(plan.poses) == 61


def _rough_hints(source, count):
    # Turn the reference through 180 degrees to match the grid's top-edge port.
    rng = Random(42)
    parts = sorted(source.components, key=lambda c: -len(c.pads))
    hints = [
        AnchorHintV2(comp_ref=c.designator, x_mm=50 - c.x_mm + rng.uniform(-1, 1),
                     y_mm=36 - c.y_mm + rng.uniform(-1, 1), angle_deg=(round(c.angle_deg / 90) * 90 + 180) % 360,
                     priority="core" if i < 15 else "peripheral")
        for i, c in enumerate(parts[:count])
    ]
    if count == 61:
        hints[-1].x_mm, hints[-1].y_mm = hints[-2].x_mm, hints[-2].y_mm
    return hints


@pytest.mark.parametrize("count", [0, 15, 61], ids=["scratch", "core", "all"])
def test_scrambled_placement(scrambled, count):
    source, board, contract = scrambled
    contract = contract.model_copy(deep=True)
    contract.anchor_hints = _rough_hints(source, count)
    req = PlacementRequestV2(board=board, contract=contract, mode="optimize", time_budget_s=54,
                             previous_placement=PlacementPlanV2.from_board(board))
    start = perf_counter()
    plan = CPSATPlacementEngineV2().place(req)
    elapsed = perf_counter() - start
    assert len(plan.poses) == len({p.comp_id for p in plan.poses}) == 61
    audit = audit_board_v2(board, plan, contract=contract)
    assert not audit.overlap_pairs and not audit.out_of_board_comps
    assert not audit.board_edge_violations and not audit.copper_clearance_violations
    scorer = PlacementScorer(req)
    assert scorer.edge_gap >= board.native_rules.native_edge_mm
    assert scorer.pad_gap >= board.native_rules.native_contact_mm
    assert scorer.legal(plan)
    port = next(c for c in board.components if c.designator == "USB1")
    poses = {p.designator: p for p in plan.poses}
    usb = poses[port.designator]
    assert EDGES[opening_edge(port, usb.angle_deg, usb.layer)] == "TOP"
    passed = sum(d.geom_pass for d in audit.decoupling_reports)
    inside = sum(hypot(poses[h.comp_ref].x_mm - h.x_mm, poses[h.comp_ref].y_mm - h.y_mm)
                 <= h.radius_mm + 1e-6 for h in contract.anchor_hints)
    print(f"{elapsed:.3f}s, decoupling {passed}/{len(audit.decoupling_reports)}, in radius {inside}/{count}, {usb}")
    assert inside == count
    if count < 61:
        assert passed == len(audit.decoupling_reports) > 0
    assert elapsed < 25
