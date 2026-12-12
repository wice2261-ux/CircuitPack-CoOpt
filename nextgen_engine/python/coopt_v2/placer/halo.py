"""Estimate escape space from the occupied perimeter and lane widths."""

from ..protocol import BoardIRv2, Contractv2


def compute_routing_halos_mm(board: BoardIRv2, contract: Contractv2) -> dict[str, float]:
    widths = {net: cls.width_mm for cls in contract.net_classes for net in cls.nets}
    for pair in contract.diff_pairs:
        for net in (pair.positive_net, pair.negative_net):
            widths[net] = max(widths.get(net, 0), 2 * pair.width_mm + pair.gap_mm)
    planes = set(board.plane_layer_nets.values()) | {"GND", "VCC", "VDD", "VSS"}
    planes.update(pair.power_net for pair in contract.decoupling)
    halos = {}
    for c in board.components:
        nets = [p.net for p in c.pads if p.net and p.net not in planes]
        if len(c.pads) <= 2 or not nets:
            halos[c.id] = 0.0
            continue
        x0, y0, x1, y1 = c.courtyard_bbox.bounds
        perimeter = 2 * (x1 - x0 + y1 - y0)
        demand = sum(widths.get(n, board.default_track_width_mm) + board.default_clearance_mm for n in nets)
        # Saturate at 1 mm even for connectors with stacked or duplicated terminals.
        halos[c.id] = round(min(1.0, 0.025 * len(nets) + demand / perimeter), 3)
    return halos
