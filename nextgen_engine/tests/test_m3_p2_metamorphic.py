"""§15 invariants on a known feasible copper witness, independent of search order."""

from random import Random

import pytest
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point

from coopt_v2._geometry import footprint_to_world
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.place_benchmark import build_placement_request
from coopt_v2.protocol import (
    BoardIRv2, ComponentV2, Contractv2, DecouplingV2Constraint, DiffPairStageRef,
    DiffPairV2Constraint, GeometryRegion, ModuleGroupV2, NativeRuleInventory,
    NetV2, PadV2, RuleValue, TrackV2, TypedEndpointRef, ViaV2,
)


def _case(*, rename_parts=False, rename_nets=False, turns=0, mirror=False,
          shift=(0, 0), seed=None, defect=False):
    # Rotate in the component frame. Reflection also reverses local pad and
    # eccentric hole handedness, without swapping copper sides.
    def xy(x, y):
        if mirror:
            y = -y
        for _ in range(turns):
            x, y = -y, x
        return x + shift[0], y + shift[1]

    sign = -1 if mirror else 1
    pos, neg, rail, ret = nets = (
        ("N_OMEGA", "N_BETA", "N_GAMMA", "N_ALPHA") if rename_nets
        else ("lane_plus", "lane_minus", "power", "return")
    )
    parts = []

    def part(label, x, y, pins=(), *, tab=None):
        i = len(parts)
        ref = f"X_{[4, 2, 5, 1, 3][i]:02}" if rename_parts else label
        cx, cy = xy(x, y)
        pads = [PadV2(pad_id=f"{ref}_{j}", pad_number=str(j), rel_y_mm=dy * sign,
                      net=net, width_mm=0.4, height_mm=0.4)
                for j, (net, dy) in enumerate(pins, 1)]
        if tab is not None:
            pads.append(PadV2(pad_number="tab", pad_id=f"{ref}_tab", **tab))
        component = ComponentV2(id=f"id_{ref}", designator=ref, x_mm=cx, y_mm=cy,
                                angle_deg=90 * turns, pads=pads)
        parts.append(component)
        return component

    link = [(pos, -0.5), (neg, 0.5)]
    source = part("send", 2, 3, link)
    sink = part("receive", 10, 3, link)
    supply = [(rail, -0.5), (ret, 0.5)]
    cap = part("capacitor", 2, 8, supply)
    load = part("load", 4, 8, supply)
    part("bracket", 10, 9, tab=dict(
        width_mm=1.4, height_mm=2.4, is_through_hole=True,
        hole_shape="SLOT", hole_width_mm=1.6, hole_height_mm=0.6,
        hole_angle_deg=90 * sign, hole_offset_x_mm=0.1, hole_offset_y_mm=0.15 * sign,
    ))

    def stage(comp, direction):
        return DiffPairStageRef(comp_id=comp.id, designator=comp.designator, endpoint_refs=[
            TypedEndpointRef(comp_id=comp.id, designator=comp.designator, net=p.net,
                             pad_number=p.pad_number, pad_id=p.pad_id, role=f"diff_{pol}_{direction}")
            for p, pol in zip(comp.pads, ("pos", "neg"))
        ])

    contract = Contractv2(
        module_groups=[ModuleGroupV2(pack_id="supply", members=[cap.designator, load.designator])],
        diff_pairs=[DiffPairV2Constraint(
            name="link", positive_net=pos, negative_net=neg,
            flow_chain=[source.designator, sink.designator],
            stages=[stage(source, "out"), stage(sink, "in")],
        )],
        decoupling=[DecouplingV2Constraint(cap_ref=cap.designator, target_ic=load.designator,
                                            power_net=rail, max_dist_mm=2.1, max_routed_len_mm=2.2)],
    )

    def track(key, net, start, end, layer=1):
        x0, y0 = xy(*start)
        x1, y1 = xy(*end)
        return TrackV2(id=key, mutation_policy="preserve", net=net, layer_id=layer,
                       start_x_mm=x0, start_y_mm=y0, end_x_mm=x1, end_y_mm=y1, width_mm=0.15)

    def via(key, net, x, y):
        cx, cy = xy(x, y)
        return ViaV2(id=key, mutation_policy="preserve", net=net, x_mm=cx, y_mm=cy,
                     feature_role="routing_via" if net else "mechanical_hole",
                     diameter_mm=0.6 if net else 2.8, drill_mm=0.3 if net else 2.4)

    board = BoardIRv2(
        components=parts, nets=[NetV2(name=n) for n in nets],
        native_rules=NativeRuleInventory(
            safe_matrix_status="resolved",
            hole_to_hole_plated=RuleValue(status="enforced", value=0.19),
            via_min_drill_mm=RuleValue(status="enforced", value=0.25),
        ),
        geometry_regions=[
            GeometryRegion(region_id="edge", kind="board_outline", mutation_policy="preserve",
                           outer_ring_mm=[xy(0, 0), xy(18, 0), xy(18, 13), xy(0, 13)]),
            GeometryRegion(region_id="void", kind="keepout", mutation_policy="preserve",
                           outer_ring_mm=[xy(6, 6), xy(8, 6), xy(8, 8), xy(6, 8)]),
        ],
        tracks=[track("a", pos, (2, 2.5), (10, 2.5)), track("b", neg, (2, 3.5), (10, 3.5)),
                track("c", rail, (2, 7.5), (4, 7.5)), track("d", ret, (2, 8.5), (2, 10)),
                track("e", ret, (2, 10), (4, 10), 2), track("f", ret, (4, 10), (4, 8.5))],
        vias=[via("left", ret, 2, 10), via("right", ret, 4, 10), via("mount", "", 15, 8)],
    )
    if defect:
        board.vias.append(via("collision", ret, 2.1, 10))
        # A separate positive gap violates only the native plated-drill minimum.
        board.vias.append(via("too_close", ret, 4.4, 10))
        board.tracks.append(track("intrusion", ret, (5, 7), (9, 7)))
    if seed is not None:
        rng = Random(seed)
        for records in (board.components, board.nets, board.geometry_regions, board.tracks,
                        board.vias, *(c.pads for c in board.components)):
            rng.shuffle(records)
    return build_placement_request(board, contract_mode="generic", explicit_contract=contract)


def _features(request):
    board = request.board
    assert all(f.mutation_policy == "preserve"
               for f in (*board.geometry_regions, *board.tracks, *board.vias))
    rows = [((r.kind,), r.polygon) for r in board.geometry_regions]
    rows += [(("track", t.layer_id, t.width_mm), LineString([
        (t.start_x_mm, t.start_y_mm), (t.end_x_mm, t.end_y_mm)])) for t in board.tracks]
    rows += [((v.feature_role, v.drill_mm, v.diameter_mm), Point(v.x_mm, v.y_mm)) for v in board.vias]
    poses = {p.comp_id: p for p in request.previous_placement.poses}
    rows += [(("slot",), footprint_to_world(p.local_hole(), poses[c.id]))
             for c in board.components for p in c.pads if p.hole_shape == "SLOT"]
    return rows


def _audit(request):
    return audit_board_v2(request.board, request.previous_placement, contract=request.contract)


def _verify(matrix=(1, 0, 0, 1, 0, 0), **changes):
    reference = _case()
    candidate = _case(**changes)
    expected = _features(reference)
    actual = _features(candidate)
    assert len(expected) == len(actual) == 12
    for key, geometry in expected:
        transformed = affine_transform(geometry, matrix)
        assert sum(k == key and transformed.hausdorff_distance(g) < 1e-8 for k, g in actual) == 1

    original = _audit(reference)
    for request, good in ((reference, original), (candidate, _audit(candidate))):
        assert good.effective_rule_digest == original.effective_rule_digest != ""
        assert not good.preserved_feature_violations and good.pin_net_invariant
        assert good.certain_connected_endpoints == good.total_endpoints == 8
        assert good.lexicographic_key()[:2] == (0, 0)
        assert request.contract.module_groups[0].mode == "rigid"
        assert len(request.contract.endpoint_refs) == 6 and not request.contract.ambiguities
        pair, = good.diff_pair_reports
        budget, = good.decoupling_reports
        assert pair.flow_chain_pass and pair.via_pass and not pair.polarity_crossings
        assert budget.geom_pass and budget.routed_pass and not budget.length_uncertain

    for kwargs in ({}, changes):
        bad = _audit(_case(defect=True, **kwargs))
        assert bad.effective_rule_digest == original.effective_rule_digest
        assert bad.lexicographic_key()[0] > 0
        assert sorted(e["rule_id"] for e in bad.drill_clearance_violations) == [
            "drill_clearance", "physical_drill_overlap"]
        assert all(e["required_clearance_mm"] == 0.19 for e in bad.drill_clearance_violations)
        assert [e["region_id"] for e in bad.copper_keepout_violations] == ["void"]


def test_designator_component_and_pad_id_permutation():
    _verify(rename_parts=True)


def test_all_electrical_nets_renamed():
    _verify(rename_nets=True)


@pytest.mark.parametrize("matrix,changes", [
    ((1, 0, 0, 1, 41.3, -17.8), dict(shift=(41.3, -17.8))),
    ((0, -1, 1, 0, 0, 0), dict(turns=1)),
    ((-1, 0, 0, -1, 0, 0), dict(turns=2)),
    ((0, 1, -1, 0, 0, 0), dict(turns=3)),
    ((1, 0, 0, -1, 0, 0), dict(mirror=True)),
])
def test_rigid_transform(matrix, changes):
    _verify(matrix, **changes)


@pytest.mark.parametrize("seed", [3, 17, 53])
def test_record_permutation(seed):
    _verify(seed=seed)


def test_generic_never_dispatches_fixture_helper(monkeypatch):
    from coopt_v2.eval import place_benchmark

    def forbidden(*args):
        pytest.fail("fixture corrections reached the generic path")

    monkeypatch.setattr(place_benchmark, "_fixture_contract", forbidden)
    case = _case()
    original = case.contract.model_copy(deep=True)
    build_placement_request(case.board, contract_mode="generic", explicit_contract=case.contract)
    assert case.contract == original
    build_placement_request(case.board, contract_mode="generic")
    with pytest.raises(ValueError, match="contract mode"):
        build_placement_request(case.board, contract_mode="unspecified")
