"""Inspect the actual router output independently of the DRC score."""

from collections import Counter, defaultdict
from itertools import combinations
from math import atan2, degrees
from pathlib import Path

import pytest
from shapely import LineString

from coopt_v2.adapters import load_board_v2, resolve_contract_v2
from coopt_v2.adapters.resolve import _legacy_board
from coopt_v2.eval import audit_board_v2
from coopt_v2.eval.copper import CopperGraph, copper_primitives
from coopt_v2.eval._benchmark import clear_unlocked_routing
from coopt_v2.placer import CPSATPlacementEngineV2
from coopt_v2.protocol import PlacementPlanV2, PlacementRequestV2, RoutingRequestV2
from coopt_v2.router import RustRoutingEngineV2
from cpco.engines.coopt_v2_bridge import contract_v1_to_v2
from cpco.orchestrator.coopt import derive_default_contract


def _point(x, y):
    # Endpoints are serialized through the editor's mil coordinate lattice.
    return complex(round(x, 7), round(y, 7))


def _line(a, b):
    return LineString([(a.real, a.imag), (b.real, b.imag)])


def _angle(a, b):
    ratio = a / b
    return degrees(atan2(abs(ratio.imag), ratio.real))


def _contained(a, b, c, d):
    for p in (a, b):
        t = (p - c) / (d - c)
        if abs(t.imag) * abs(d - c) >= 1e-4 or not -1e-4 <= t.real <= 1.0001:
            return False
    return True


def _self_clearance(edges, clearance):
    """Follow each continuous lane, including closed loops, independent of output order."""
    adj = defaultdict(list)
    for i, (a, b, _) in enumerate(edges):
        adj[a].append(i)
        adj[b].append(i)
    seen = set()
    for start in sorted(adj, key=lambda p: len(adj[p]) == 2):
        for i in adj[start]:
            p, path = start, []
            while i not in seen:
                seen.add(i)
                a, b, width = edges[i]
                q = b if p == a else a
                if path and _angle(p - path[-1][0], q - p) < 1e-3:
                    p, _, previous_width = path.pop()
                    width = max(width, previous_width)
                path.append((p, q, width))
                p = q
                if len(adj[p]) != 2:
                    break
                x, y = adj[p]
                i = x if i == y else y
            for j, (a, b, w) in enumerate(path):
                for c, d, v in path[j + 2:]:
                    if _line(a, b).distance(_line(c, d)) < (w + v) / 2 + clearance - 1e-6:
                        yield a, b, c, d


def geometry(tracks, board, contract):
    classes = {net: rule.clearance_mm for rule in contract.net_classes for net in rule.nets}
    pair_clearance = {}
    for pair in contract.diff_pairs:
        nets = (pair.positive_net, pair.negative_net)
        gap = max(classes.get(net, board.default_clearance_mm) for net in nets)
        pair_clearance.update(dict.fromkeys(nets, gap))

    layers = defaultdict(list)
    counts = defaultdict(Counter)
    for t in tracks:
        a = _point(t.start_x_mm, t.start_y_mm)
        b = _point(t.end_x_mm, t.end_y_mm)
        counts[t.net]["segments"] += 1
        counts[t.net]["short"] += abs(b - a) < .35 - 1e-6
        if abs(b - a) < 1e-4:
            counts[t.net]["degenerate"] += 1
            continue
        layers[t.net, t.layer_id].append((a, b, t.width_mm))

    for (net, _), edges in layers.items():
        row = counts[net]
        adj = defaultdict(list)
        for a, b, w in edges:
            adj[a].append((b, w))
            adj[b].append((a, w))
        for p, neighbors in adj.items():
            if len(neighbors) != 2:
                continue
            (a, w), (b, v) = neighbors
            angle = _angle(a - p, b - p)
            row["acute"] += angle < 85
            row["right"] += 85 <= angle <= 95
            row["unmerged"] += angle > 179.999 and abs(w - v) < 1e-4
        for (a, b, w), (c, d, v) in combinations(edges, 2):
            if abs(w - v) < 1e-4 and (_contained(a, b, c, d) or _contained(c, d, a, b)):
                row["duplicate" if {a, b} == {c, d} else "contained"] += 1
        if net in pair_clearance:
            row["self_clearance"] += sum(1 for _ in _self_clearance(edges, pair_clearance[net]))
    return counts


@pytest.mark.parametrize("name,total", [("BoardA_USB_Power", 51), ("BoardB_MCU_Base", 52)])
def test_fixed_routing_craftsmanship(name, total):
    # Mirror the ladder's fixed-placement reference, without writeback or native repour.
    path = Path(__file__).resolve().parents[1] / "benchmarks/boards" / name
    source = load_board_v2(path / f"{name}.eprj3")
    contract, _ = resolve_contract_v2(source)
    legacy = derive_default_contract(_legacy_board(source))
    contract.spatial_locks = contract_v1_to_v2(source, legacy).spatial_locks
    if not source.tracks and audit_board_v2(source, contract=contract).overlap_pairs:
        placement = CPSATPlacementEngineV2().place(PlacementRequestV2(board=source, contract=contract))
    else:
        placement = PlacementPlanV2.from_board(source)
    board = clear_unlocked_routing(source)
    request = RoutingRequestV2(board=board, contract=contract, placement=placement, time_budget_s=5)
    result = RustRoutingEngineV2().route(request).result
    audit = audit_board_v2(board, placement, result, contract)
    assert audit.lexicographic_key()[0] == 0, audit
    assert audit.certain_connected_endpoints == audit.total_endpoints == total, audit
    # Independently reconstruct each layer without track end caps. Existing
    # alternate paths through lands are permitted, a sole cap bridge is not.
    groups = defaultdict(list)
    for part in copper_primitives(board, {p.comp_id: p for p in placement.poses}, result):
        for layer in part.layers:
            groups[part.net, layer].append(part)
    for parts in groups.values():
        axes = [p.centerline if p.centerline is not None else p.geometry for p in parts]
        graph = CopperGraph(parts, [(i, j) for i, j in combinations(range(len(parts)), 2)
                                    if axes[i].distance(axes[j]) <= 1e-4])
        for i, j in combinations(range(len(parts)), 2):
            if parts[i].kind == parts[j].kind == "TRACK" and parts[i].geometry.intersects(parts[j].geometry):
                assert graph.root(i) == graph.root(j), (parts[i].ref, parts[j].ref)
    counts = geometry(result.tracks, board, contract)
    errors = ("acute", "unmerged", "duplicate", "contained", "degenerate", "self_clearance")
    assert not {net: row for net, row in counts.items() if any(row[key] for key in errors)}


def test_footprint_obstacles_follow_placement_and_protect_all_layers():
    from coopt_v2.protocol import Contractv2, RoutingResultV2, TrackV2, ViaV2

    source = Path(__file__).resolve().parents[1] / "benchmarks/boards/BoardC_IMU_4L/pcb/PCB1.epcb2"
    board = clear_unlocked_routing(load_board_v2(source))
    obstacles = [r for r in board.geometry_regions if r.footprint and r.feature_role == "mechanical_obstacle"]
    assert len(obstacles) == 2
    left, right = sorted(obstacles, key=lambda r: r.polygon.centroid.x)
    assert left.polygon.centroid.coords[0] == pytest.approx((35.244547, 5.684510), abs=1e-4)
    assert right.polygon.centroid.coords[0] == pytest.approx((41.024571, 5.684510), abs=1e-4)
    assert all(left.applies_to([layer]) for layer in board.active_copper_layers)
    plan = PlacementPlanV2.from_board(board)
    pose = next(p for p in plan.poses if p.comp_id == left.footprint.comp_id)
    pose.x_mm, pose.y_mm, pose.angle_deg, pose.layer = 15, 18, 90, "BOTTOM"
    request = RoutingRequestV2(board=board, contract=Contractv2(), placement=plan)
    moved = next(r for r in request.board.geometry_regions if r.region_id == left.region_id)
    guarded = next(r for r in request.routing_geometry().geometry_regions if r.region_id == left.region_id)
    assert guarded.polygon.contains(moved.polygon)
    x, y = moved.polygon.centroid.coords[0]
    assert (x, y) == pytest.approx((15 - 48.619 * .0254, 18 + 113.78 * .0254), abs=1e-4)
    assert not moved.polygon.intersects(left.polygon)
    tracks = [TrackV2(id=f"cross{layer}", net="N", layer_id=layer, width_mm=.2,
                      start_x_mm=x-1, end_x_mm=x+1, start_y_mm=y, end_y_mm=y)
              for layer in board.active_copper_layers]
    via = ViaV2(id="annulus", net="N", x_mm=x+.75, y_mm=y, diameter_mm=.6, drill_mm=.3,
                layer_ids=board.active_copper_layers)
    routing = RoutingResultV2.from_board(board)
    routing.tracks = [*routing.tracks, *tracks]
    routing.vias = [*routing.vias, via]
    audit = audit_board_v2(board, plan, routing)
    assert not audit.preserved_feature_violations
    assert {v["object_ref"] for v in audit.copper_keepout_violations if v["region_id"] == left.region_id} == {
        via.id, *(t.id for t in tracks)}


def test_unassigned_active_region_mirrors_without_blocking_other_layers():
    from types import SimpleNamespace
    from coopt_v2.adapters.eprj3_v2 import _obstacles
    from coopt_v2.protocol import ComponentV2

    comp = ComponentV2(id="part", designator="X", layer="BOTTOM")
    record = SimpleNamespace(kind="REGION", id="shape", payload={"layerId": 1, "path": ["R", 0, 0, 50, 25]})
    (region,) = _obstacles(record, [1, 2], {12}, .15, comp)
    assert region.layer_ids == [2] and region.polygon.centroid.x == pytest.approx(-.635)
    assert set(region.prohibit_types) >= {"TRACK", "VIA"}
    record.payload.update(netName="assigned")
    assert not list(_obstacles(record, [1, 2], {12}, .15))
    record.payload.update(layerId=12, netName="")
    (through,) = _obstacles(record, [1, 2], {12}, .15)
    assert through.applies_to([1]) and through.applies_to([2])


def test_final_cleanup_repairs_local_result_without_rerouting():
    from coopt_v2.protocol import BoardIRv2, ComponentV2, Contractv2, PadV2, RoutingResultV2, TrackV2

    board = BoardIRv2(components=[
        ComponentV2(id=name, designator=name, x_mm=x, y_mm=2,
                    pads=[PadV2(pad_number="1", net="n", width_mm=.5, height_mm=.5)])
        for name, x in (("left", 1), ("right", 5))
    ])
    previous = RoutingResultV2(tracks=[
        TrackV2(id=name, net="n", start_x_mm=x, end_x_mm=y, start_y_mm=2, end_y_mm=2,
                width_mm=.2, layer_id=1, ownership="router_generated")
        for name, x, y in (("a", 1, 3), ("b", 3.18, 5))
    ])
    result = RustRoutingEngineV2().route(RoutingRequestV2(
        board=board, contract=Contractv2(), placement=PlacementPlanV2.from_board(board),
        previous_routing=previous, cleanup_only=True, time_budget_s=2)).result
    from shapely.ops import unary_union

    lines = [LineString([(t.start_x_mm, t.start_y_mm), (t.end_x_mm, t.end_y_mm)]) for t in result.tracks]
    assert unary_union(lines).equals(LineString([(1, 2), (5, 2)]))
    assert not result.vias
