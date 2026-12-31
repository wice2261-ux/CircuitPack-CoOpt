"""Estimate escape space from the occupied perimeter and lane widths."""

from collections import Counter
from math import ceil

from ..protocol.rules import dedicated_plane_nets
from ..protocol import BoardIRv2, Contractv2


def compute_routing_halos_mm(board: BoardIRv2, contract: Contractv2) -> dict[str, float]:
    widths = {net: cls.width_mm for cls in contract.net_classes for net in cls.nets}
    for pair in contract.diff_pairs:
        for net in (pair.positive_net, pair.negative_net):
            widths[net] = max(widths.get(net, 0), 2 * pair.width_mm + pair.gap_mm)
    planes = dedicated_plane_nets(board, contract)
    planes.update(net for spec in board.layer_stack for net in spec.pour_nets)
    planes.update(pair.power_net for pair in contract.decoupling)
    planes.update(net.name for net in board.nets if (net.net_type or "").lower() in {"power", "ground"})
    comp_fanout = Counter(net for c in board.components for net in {p.net for p in c.pads if p.net})
    rail_threshold = max(5, ceil(0.5 * len(board.components)))
    planes.update(net for net, count in comp_fanout.items() if count >= rail_threshold)
    halos = {}
    area = sum((r-l)*(t-b) for c in board.components for l,b,r,t in [c.courtyard_bbox.bounds])
    roomy = False
    if board.board_outline_bbox:
        left, bottom, right, top = board.board_outline_bbox.bounds
        roomy = (right-left)*(top-bottom) >= 2 * area
    for c in board.components:
        nets = [p.net for p in c.pads if p.net and p.net not in planes]
        if len(c.pads) <= 2 or not nets:
            halos[c.id] = 0.0
            continue
        x0, y0, x1, y1 = c.courtyard_bbox.bounds
        perimeter = 2 * (x1 - x0 + y1 - y0)
        demand = sum(widths.get(n, board.default_track_width_mm) + board.default_clearance_mm for n in nets)
        halo = min(1.0, 0.025 * len(nets) + demand / perimeter)
        # The solver can still shrink the escape channel in tight neighbourhoods.
        if roomy and len(c.pads) >= 12:
            halo = 1.5 + .5 * halo
        halos[c.id] = round(halo, 3)
    return halos
