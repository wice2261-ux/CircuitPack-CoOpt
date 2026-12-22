"""Local straight escape estimates. A missed ray is never a capacity proof."""

from dataclasses import dataclass
from math import dist

from shapely import STRtree
from shapely.geometry import LineString

from ..eval.copper import copper_primitives
from ..protocol import RoutingResultV2
from ..protocol.rules import layer_allows_tracks
from .channel_graph import _restrictions, _rules
from .topology import Port, _port_map


@dataclass(frozen=True)
class EscapeThroat:
    port: Port
    layer: int
    delta: tuple[float, float]
    demand_mm: float
    supply_mm: float
    blockers: tuple[str, ...]


def escape_throats(request, poses, outline, cutouts, movable):
    """Reserve one exit for a pad with no adequate planar ray on any land.

    Supply is the diameter of the widest centred strip along a ray, capped
    at the required trace plus two clearances. Prefer exits toward a peer
    among equally blocked alternatives. Locked copper consumes supply too.
    """
    board, contract = request.board, request.contract
    ports = _port_map(board, poses, request.target_nets, request.target_endpoints)
    allowed = _restrictions(board, outline, cutouts, "TRACK")
    locked = RoutingResultV2(tracks=[t for t in board.tracks if t.locked],
                             vias=[v for v in board.vias if v.locked])
    copper = list(copper_primitives(board, poses, locked))
    index = STRtree([c.geometry for c in copper])

    def best_exit(port, peer, demand):
        x, y = port.xy
        reach = min(dist(port.xy, peer.xy), 4 * demand + max(port.pad.width_mm, port.pad.height_mm)/2)
        if reach <= 0:
            return None
        choices = []
        for layer in port.layers:
            if layer not in allowed or not layer_allows_tracks(board, contract, layer, port.pad.net):
                continue
            for dx, dy in ((reach, 0), (-reach, 0), (0, reach), (0, -reach)):
                end = (x + dx, y + dy)
                ray = LineString([port.xy, end])
                if not allowed[layer].covers(ray.buffer(demand/2)):
                    continue
                blockers = set()
                supply = demand
                for k in index.query(ray, predicate="dwithin", distance=demand/2):
                    item = copper[k]
                    if layer not in item.layers or item.net == port.pad.net:
                        continue
                    diameter = 2 * item.geometry.distance(ray)
                    if diameter >= demand - 1e-8:
                        continue
                    if not item.endpoint or item.endpoint[0] == port.comp_id:
                        break
                    blockers.add(item.endpoint[0])
                    supply = min(supply, diameter)
                else:
                    if not blockers:
                        return None
                    if blockers <= movable:
                        throat = EscapeThroat(port, layer, (dx, dy), demand, supply, tuple(sorted(blockers)))
                        choices.append(((len(blockers), -supply, dist(end, peer.xy)), throat))
        return min(choices, key=lambda c: c[0])[1] if choices else None

    for net, group in ports.items():
        if len(group) < 2:
            continue
        width, clearance = _rules(board, contract, net)
        for port in group:
            peers = (p for p in group if p.comp_id != port.comp_id)
            peer = min(peers, key=lambda p: dist(port.xy, p.xy), default=None)
            if peer and (throat := best_exit(port, peer, width + 2 * clearance)):
                yield throat
