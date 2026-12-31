"""Schematic proximity on blank imports and Stage 1 ownership overrides."""

from math import dist
from pathlib import Path

import pytest

from coopt_v2.adapters import load_board_v2
from coopt_v2.adapters.resolve import resolve_contract_v2
from coopt_v2.advisor.client import estimate_tokens
from coopt_v2.protocol import BoardIRv2, ComponentV2, Contractv2, NativeRuleInventory, PadV2
from cpco.eprj3.reader import load_board, resolve_project_files
from cpco.llm.agent_loop import _UPSTREAM_SYSTEM, apply_upstream_semantic_patch, build_upstream_digest
from cpco.orchestrator.coopt import derive_default_contract


PROJECT = Path(__file__).resolve().parents[1] / "benchmarks/boards/BoardC_IMU_4L/BoardC_IMU_4L.eprj3"


def test_sheet_coordinates_and_standalone_defaults():
    parts = {p.designator: p for p in load_board(PROJECT).components}
    coords = {}
    for ref in ("C11", "C12", "U6", "U5"):
        p = parts[ref]
        assert p.sch_sheet and p.sch_sheet == parts["C12"].sch_sheet
        assert p.sch_x is not None and p.sch_y is not None
        coords[ref] = (p.sch_x, p.sch_y)
    assert dist(coords["C12"], coords["U6"]) < dist(coords["C12"], coords["U5"])
    pcb = load_board(resolve_project_files(PROJECT)["pcb_path"])
    assert all((p.sch_sheet, p.sch_x, p.sch_y) == ("", None, None) for p in pcb.components)


def test_blank_import_ignores_pcb_proximity():
    board = load_board_v2(PROJECT)
    board.tracks.clear()
    board.vias.clear()
    for i, p in enumerate(board.components):
        p.x_mm, p.y_mm = i * 10, -30
    parts = {p.designator: p for p in board.components}
    parts["C12"].x_mm = parts["U5"].x_mm
    contract, _ = resolve_contract_v2(board)
    pairs = {d.cap_ref: d for d in contract.decoupling}
    for ref in ("C11", "C12"):
        assert pairs[ref].target_ic == "U6"
        assert pairs[ref].max_dist_mm == 2.5
        assert next(g for g in contract.module_groups if ref in g.members).members.count("U6") == 1


@pytest.mark.parametrize("mode", ["placed", "other_sheet", "missing"])
def test_pcb_distance_when_placed_or_no_same_sheet_match(mode):
    board = load_board(PROJECT)
    board.components = [p for p in board.components if p.designator in ("C12", "U5", "U6")]
    parts = {p.designator: p for p in board.components}
    for ref, x in zip(("C12", "U5", "U6"), (5, 10, 30)):
        parts[ref].group_id = ""
        parts[ref].x_mm, parts[ref].y_mm = x, 10 if mode == "placed" else -30
    board.tracks.clear()
    if mode == "other_sheet":
        parts["U6"].sch_sheet = "different"
    elif mode == "missing":
        parts["C12"].sch_x = None
    pair, = derive_default_contract(board).decoupling
    assert pair.target_ic == "U5"
    if mode == "placed":
        assert pair.max_dist_mm > 2.5


def _agent_board():
    def part(ref, *nets):
        return ComponentV2(id=f"id-{ref}", designator=ref, pads=[
            PadV2(pad_number=str(i), pad_id=f"{ref}-{i}", net=net, width_mm=.3, height_mm=.3)
            for i, net in enumerate(nets, 1)
        ])
    return BoardIRv2(components=[
        part("C1", "VDD", "GND"), part("U1", "VDD", "GND"),
        part("U2", "GND", "VDD"), part("U3", "VCC", "GND"), part("R1", "VDD", "GND"),
    ])


def test_agent_decoupling_creation_digest_rebind_and_rejection():
    board = _agent_board()
    identity = board.pin_net_identity()
    base, _, warnings = apply_upstream_semantic_patch(
        board, Contractv2(), {"decoupling_targets": {"C1": "U1"}, "decoupling_max_dist_mm": {"C1": 2}})
    assert not warnings
    assert base.decoupling[0].max_dist_mm == 2
    digest = build_upstream_digest(board, base)
    assert digest["decoupling_pairs"] == [{"cap": "C1", "target": "U1", "net": "VDD"}]
    assert estimate_tokens(_UPSTREAM_SYSTEM) + estimate_tokens(digest) <= 4600
    updated, changes, warnings = apply_upstream_semantic_patch(
        board, base, {"decoupling_targets": {"C1": "U2"}})
    assert not warnings and changes == ["decoupling_target:C1->U2"]
    pair, = updated.decoupling
    assert (pair.target_ic, pair.target_pin) == ("U2", "2")
    ep = pair.target_endpoint
    assert (ep.comp_id, ep.pad_number, ep.pad_id, ep.net) == ("id-U2", "2", "U2-2", "VDD")
    assert ep in updated.endpoint_refs and base.decoupling[0].target_endpoint not in updated.endpoint_refs
    assert base.decoupling[0].target_ic == "U1"
    for invalid in ({"C1": "U3"}, {"C1": "unknown"}, {"unknown": "U1"}, {"R1": "U2"}, {"C1": []}):
        result, changes, warnings = apply_upstream_semantic_patch(board, updated, {"decoupling_targets": invalid})
        assert warnings and not changes and result.decoupling == updated.decoupling
    assert board.pin_net_identity() == identity


@pytest.mark.parametrize("floor, gap", [(.152, .15), (.15200122, .15), (.15, .149), (.152, .95 * .152)])
def test_clearance_clamps_to_exact_floor(floor, gap):
    board = _agent_board()
    board.native_rules = NativeRuleInventory(edit_version="4.1.126", native_contact_mm=floor)
    item = {"name": "logic", "nets": ["VDD"], "width_mm": .25, "clearance_mm": gap,
            "neck_down": {"min_width_mm": .18, "max_length_mm": 1}}
    contract, changes, warnings = apply_upstream_semantic_patch(board, Contractv2(), {"net_classes": [item]})
    rule, = contract.net_classes
    assert changes and any("Clamped clearance_mm" in note for note in warnings)
    assert rule.clearance_mm == rule.width_profile.neck_down.min_clearance_mm == floor
