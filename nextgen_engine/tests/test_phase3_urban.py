"""Pass 0 hints and the CP-SAT elastic routing envelope."""
from ortools.sat.python import cp_model

from coopt_v2.planner.urban import derive_urban_zone_hints
from coopt_v2.placer.halo import compute_routing_halos_mm
from coopt_v2.placer.objective import objective_terms
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, DiffPairV2Constraint, ModuleGroupV2, NetClassV2, PadV2,
    PlacementRequestV2, SpatialLockV2, ZoneHint,
)


def test_edge_flow_and_thermal_hints_keep_pack_overrides():
    board = BoardIRv2(components=[
        ComponentV2(id="j", designator="J1"),
        ComponentV2(id="esd", designator="D1"),
        ComponentV2(id="reg", designator="U1", device_title="TPS7A2033"),
        ComponentV2(id="sense", designator="U2", value="LSM6DSO"),
    ])
    contract = Contractv2(
        diff_pairs=[DiffPairV2Constraint(name="usb", positive_net="P", negative_net="N",
                                         flow_chain=["J1", "D1", "U2"])],
        spatial_locks=[SpatialLockV2(comp_ref="j", lock_type="board_edge", edge="RIGHT")],
        module_groups=[ModuleGroupV2(pack_id="sensor", members=["U2"])],
    )
    hints = derive_urban_zone_hints(board, contract)
    assert hints == derive_urban_zone_hints(board, contract)
    assert not contract.zone_hints
    assert any(h.targets == ["J1"] and h.preferred_zone == "EDGE_RIGHT" for h in hints)
    assert any(h.flow_axis == "-X" and h.targets == ["J1", "D1", "U2"] for h in hints)
    assert any(h.targets == ["U1"] and h.repel_from == ["U2"] and h.min_separation_mm > 0 for h in hints)

    contract.zone_hints = [ZoneHint(hint_id="mine", targets=["sensor", "j"], preferred_zone="CENTER")]
    merged = derive_urban_zone_hints(board, contract)
    assert merged[0] == contract.zone_hints[0]
    assert all(not set(h.targets).intersection(["J1", "U2"]) for h in merged[1:])


def test_dense_pin_halo_trades_wirelength_for_space_and_can_shrink_to_zero():
    board = BoardIRv2(components=[
        ComponentV2(id="u", designator="U1", pads=[PadV2(pad_number=str(i), net=f"S{i}") for i in range(12)],
                    courtyard_polygon_mm=[(-4, -4), (4, -4), (4, 4), (-4, 4)]),
        ComponentV2(id="c", designator="C1", pads=[PadV2(pad_number="1", net="S1"), PadV2(pad_number="2")]),
    ])
    contract = Contractv2(net_classes=[NetClassV2(name="bus", nets=["S1"], width_mm=0.6, clearance_mm=0.2)])
    halos = compute_routing_halos_mm(board, contract)
    assert halos["c"] == 0
    assert compute_routing_halos_mm(board, Contractv2())["u"] < halos["u"] <= 1.0

    def corridor(available):
        m = cp_model.CpModel()
        x = m.new_int_var(4250, 4250 + available, "x")
        terms = objective_terms(
            m, PlacementRequestV2(board=board, contract=contract),
            {"u": (0, 0), "c": (x, 0)}, dict.fromkeys(["u", "c"], (1, 0, 0, 0)),
            {"u": (-4000, -4000, 4000, 4000), "c": (x-250, -250, x+250, 250)}, 1000,
        )
        m.minimize(sum(terms))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        assert solver.solve(m) == cp_model.OPTIMAL
        return solver.value(x) - 4250

    assert corridor(2000) == round(halos["u"] * 1000)
    assert corridor(0) == 0


def test_halo_shrink_on_one_side_preserves_opposite_escape_corridor():
    board = BoardIRv2(components=[
        ComponentV2(id="u", designator="U1", pads=[PadV2(pad_number=str(i), net=f"S{i}") for i in range(12)],
                    courtyard_polygon_mm=[(-4, -4), (4, -4), (4, 4), (-4, 4)]),
        ComponentV2(id="fixed", designator="C1"),
        ComponentV2(id="mobile", designator="C2", pads=[PadV2(pad_number="1", net="S1"), PadV2(pad_number="2")]),
    ])
    contract = Contractv2()
    halos = compute_routing_halos_mm(board, contract)
    target = round(halos["u"] * 1000)
    assert target > 0
    assert halos["fixed"] == halos["mobile"] == 0

    # The fixed courtyard touches the left edge. S1 pulls the mobile part toward the right edge.
    model = cp_model.CpModel()
    gap = model.new_int_var(0, 2 * target, "gap")
    centers = {"u": (0, 0), "fixed": (-4250, 0), "mobile": (4250 + gap, 0)}
    bounds = {
        "u": (-4000, -4000, 4000, 4000),
        "fixed": (-4500, -250, -4000, 250),
        "mobile": (4000 + gap, -250, 4500 + gap, 250),
    }
    terms = objective_terms(model, PlacementRequestV2(board=board, contract=contract),
                            centers, dict.fromkeys(centers, (1, 0, 0, 0)), bounds, 1000)
    model.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    assert solver.solve(model) == cp_model.OPTIMAL
    assert solver.value(gap) == target


def test_zone_attraction_and_witness_repulsion_are_soft():
    from coopt_v2.protocol import BBox2D, ConflictWitness, Feedbackv2

    board = BoardIRv2(components=[ComponentV2(id="c", designator="C1")])
    target = BBox2D.from_bounds((4, 0, 4, 0))
    contract = Contractv2(zone_hints=[ZoneHint(hint_id="site", targets=["C1"], zone_bbox=target)])
    request = PlacementRequestV2(board=board, contract=contract)

    def solve():
        model = cp_model.CpModel()
        x = model.new_int_var(0, 4000, "x")
        costs = objective_terms(model, request, {"c": (x, 0)}, {"c": (1, 0, 0, 0)},
                                {"c": (x-250, -250, x+250, 250)}, 1000)
        model.minimize(sum(costs))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        assert solver.solve(model) == cp_model.OPTIMAL
        return solver.value(x)

    assert solve() == 4000
    request.feedback = Feedbackv2(witnesses=[ConflictWitness(
        witness_id="hot", kind="channel_overflow", evidence_level="HEURISTIC_CONGESTION",
        blocking_comp_ids=["c"], region_bbox=target, overflow_mm=0.5,
    )])
    assert solve() == 3250
