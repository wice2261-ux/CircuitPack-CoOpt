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
    counts = geometry(result.tracks, board, contract)
    errors = ("acute", "unmerged", "duplicate", "contained", "degenerate", "self_clearance")
    assert not {net: row for net, row in counts.items() if any(row[key] for key in errors)}
