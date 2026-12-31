"""Local bottleneck diagnosis and verified, minimum-displacement translations."""

from dataclasses import dataclass, field
from itertools import combinations, pairwise
from math import hypot

from shapely import STRtree, get_coordinates
from shapely.geometry import LineString, MultiPoint, Point
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points

from .._geometry import courtyard_world, footprint_to_world, pad_center_world, silkscreen_overlaps
from ..eval.copper import _track_points, _with_copper_layers
from ..planner.channel_graph import _rules
from ..planner.placement import (
    component_refs, elastic_members, fixed_components, pose_map, resolve_mobility_policies, translate,
)


Halfspace = tuple[float, float, float]  # nx, ny, lower bound, in displacement coordinates
_EPS = 1e-10


def solve_min_norm_2d(constraints, max_radius_mm):
    """Enumerate the active sets of size zero, one or two, then check the disk.

    Rows may be (nx, ny, b) or ((nx, ny), b). Normalize before testing
    feasibility so the tolerance is in millimetres regardless of row scaling.
    """
    if max_radius_mm < 0:
        return None
    rows = []
    for row in constraints:
        if len(row) == 2:
            (x, y), b = row
        else:
            x, y, b = row
        norm = hypot(x, y)
        if norm:
            rows.append((x / norm, y / norm, b / norm))
        elif b > 0:
            return None
    if all(b <= 0 for _, _, b in rows):
        return 0., 0.

    def candidates():
        for x, y, b in rows:
            yield x * b, y * b
        for (x, y, b), (u, v, c) in combinations(rows, 2):
            det = x * v - y * u
            if det:
                yield (b * v - c * y) / det, (x * c - u * b) / det

    best, radius = None, max_radius_mm + _EPS
    for dx, dy in candidates():
        distance = hypot(dx, dy)
        if distance < radius and all(x * dx + y * dy >= b - _EPS for x, y, b in rows):
            best, radius = (dx, dy), distance
    return best


@dataclass
class BottleneckDiagnosis:
    level: int
    kind: str
    target_comp_ids: tuple[str, ...] = ()
    keepout_intrusions: dict[str, tuple[str, ...]] = field(default_factory=dict)
    pad_keepout_intrusions: dict[str, tuple[str, ...]] = field(default_factory=dict)
    halfspaces: dict[str, list[Halfspace]] = field(default_factory=dict)
    suggested_step_mm: float = 0.
    radii: dict[str, float] = field(default_factory=dict)
    proximity: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    unlocks: frozenset[str] = frozenset()
    nets: frozenset[str] = frozenset()


def _exit(shape, polygon, margin):
    """Project the trailing support point past the closest oriented ring edge."""
    center = shape.centroid
    polygon = orient(polygon)
    edges = (LineString([a, b]) for ring in (polygon.exterior, *polygon.interiors)
             for a, b in pairwise(ring.coords) if a != b)
    edge = min(edges, key=center.distance)
    (x, y), (u, v) = edge.coords
    # Keep outward normals consistent even on mirrored footprints.
    nx, ny = (v - y) / edge.length, (x - u) / edge.length
    depth = max(nx * (x - px) + ny * (y - py) for px, py in get_coordinates(shape))
    return nx, ny, depth + margin


def _separate(shape, obstacle, gap):
    """Use the shortest separating vector or, for penetration, a support line."""
    a, b = nearest_points(shape, obstacle)
    distance = a.distance(b)
    if distance > _EPS:
        return (a.x - b.x) / distance, (a.y - b.y) / distance, gap - distance
    if obstacle.geom_type == "Polygon":
        return _exit(shape, obstacle, gap)
    center = shape.centroid
    _, point = nearest_points(center, obstacle)
    dx, dy = center.x - point.x, center.y - point.y
    if hypot(dx, dy) < _EPS:
        if obstacle.geom_type == "LineString":
            (x, y), (u, v) = obstacle.coords
            dx, dy = y - v, u - x
        else:
            edge, _ = nearest_points(shape.boundary, point)
            dx, dy = point.x - edge.x, point.y - edge.y
    scale = hypot(dx, dy) or 1.
    nx, ny = dx / scale, dy / scale
    depth = max(nx * (point.x - x) + ny * (point.y - y) for x, y in get_coordinates(shape))
    return nx, ny, gap + depth


def _proximity(contract, components, poses):
    def center(endpoint):
        if not endpoint or endpoint.comp_id not in components:
            return None
        pads = [p for p in components[endpoint.comp_id].pads
                if p.pad_number == endpoint.pad_number and p.net == endpoint.net
                and (not endpoint.pad_id or endpoint.pad_id == p.pad_id)]
        if len(pads) == 1:
            return pad_center_world(pads[0], poses[endpoint.comp_id])

    bounds = {}
    for pair in contract.decoupling:
        a, b = center(pair.cap_endpoint), center(pair.target_endpoint)
        if a is not None and b is not None and pair.cap_endpoint.comp_id != pair.target_endpoint.comp_id:
            bounds.setdefault(pair.cap_endpoint.comp_id, []).append((b.x - a.x, b.y - a.y, pair.max_dist_mm))
    return bounds


def _layers(board, comp, pose):
    layers = {comp.layer_id}
    for pad in comp.pads:
        layers.update(_with_copper_layers(pad, comp, pose, board.active_copper_layers))
    return layers


def _keepouts(board, comp, pose, shape):
    """Return the actual violating feature for each applicable keepout."""
    for region in board.geometry_regions:
        if region.kind != "keepout":
            continue
        flags = set(map(str.upper, region.prohibit_types))
        polygon = region.polygon
        if (not flags or "COMPONENT" in flags) and region.applies_to([1 if pose.layer == "TOP" else 2]):
            if polygon.intersects(shape):
                yield region, shape
        if not flags or flags.intersection({"COPPER", "PAD"}):
            for pad in comp.pads:
                if region.applies_to(_with_copper_layers(pad, comp, pose, board.active_copper_layers)):
                    copper = footprint_to_world(pad.local_copper(), pose)
                    if polygon.intersects(copper):
                        yield region, copper


def force_constraints(board, contract, plan, witness, routing):
    """Estimate pressure across local sections. These are trial directions only."""
    from ..planner.topology import _port_map
    from ..protocol.rules import routable_layers

    if witness.kind not in {"channel_overflow", "pad_escape_blocked", "unconnected_endpoint", "copper_clearance"}:
        return {}
    poses = pose_map(board, plan)
    victims = set(witness.object_refs) & set(routing.feedback.unrouted_nets)
    if not victims:
        victims = set(witness.object_refs)
    ports = _port_map(board, poses, victims | set(routing.feedback.unrouted_nets), ())
    corridors = {net: MultiPoint([p.xy for p in group]).convex_hull
                 for net, group in ports.items() if len(group) >= 2}
    fixed = fixed_components(board, contract)
    rows = {}

    def add(key, dx, dy, deficit, nets):
        norm = hypot(dx, dy)
        if key in fixed or norm <= _EPS or deficit <= _EPS:
            return
        # Leave a fraction of a pitch for snapping onto the routing lattice.
        margin = min(sum(_rules(board, contract, n)) for n in nets) / 5
        constraints, affected = rows.setdefault(key, ([], set()))
        constraints.append((dx / norm, dy / norm, deficit + margin))
        affected.update(nets)

    for push in routing.feedback.force_pushes:
        if victims.intersection(push.nets) and (not witness.layer_ids or push.layer_id in witness.layer_ids):
            add(push.comp_id, push.dx_mm, push.dy_mm, push.deficit_mm, push.nets)

    for victim, hull in corridors.items():
        if victim not in victims:
            continue
        width, clearance = _rules(board, contract, victim)
        # Use the terminal hull so endpoint-only evidence also reaches interior blockers.
        corridor = hull.buffer(width / 2 + clearance)
        for layer in routable_layers(board, contract, victim):
            if witness.layer_ids and layer not in witness.layer_ids:
                continue
            walls = [(c.id, footprint_to_world(p.local_copper(), poses[c.id]))
                     for c in board.components for p in c.pads if p.net != victim
                     and layer in _with_copper_layers(p, c, poses[c.id], board.active_copper_layers)]
            walls.extend((None, r.polygon) for r in board.geometry_regions
                         if r.kind == "keepout" and r.applies_to([layer])
                         and (not r.prohibit_types or "TRACK" in set(map(str.upper, r.prohibit_types))))
            index = STRtree([shape for _, shape in walls])
            tracks = [(t, LineString(_track_points(t))) for t in routing.result.tracks
                      if t.layer_id == layer and t.net != victim]
            paths = STRtree([path for _, path in tracks])
            reach = width + 2 * clearance + sum(
                {t.net: t.width_mm + clearance for t, path in tracks if corridor.intersects(path)}.values())
            for key, wall in walls:
                if key is None or key in fixed or not corridor.intersects(wall):
                    continue
                for i in index.query(wall, predicate="dwithin", distance=max(reach, 3 * (width + clearance))):
                    other, opposite = walls[i]
                    if other == key:
                        continue
                    a, b = nearest_points(wall, opposite)
                    gap = a.distance(b)
                    if gap <= _EPS:
                        continue
                    section = LineString([a, b])
                    if any(walls[j][0] not in (key, other) for j in index.query(section, predicate="intersects")):
                        continue
                    lanes = {tracks[j][0].net: tracks[j][0].width_mm
                             for j in paths.query(section, predicate="intersects")}
                    for net, path in corridors.items():
                        if (net != victim and layer in routable_layers(board, contract, net)
                                and (path.crosses(section) or path.intersects(wall) or path.intersects(opposite))):
                            lanes.setdefault(net, _rules(board, contract, net)[0])
                    if not lanes and not section.intersects(corridor):
                        continue
                    spacing = max([clearance] + [_rules(board, contract, n)[1] for n in lanes])
                    demand = width + sum(lanes.values()) + (len(lanes) + 2) * spacing
                    add(key, a.x - b.x, a.y - b.y, demand - gap, {victim, *lanes})
    return rows


def diagnose_bottleneck(board, contract, plan, witness, audit, *, rounds=0, benders_cut=False, eligible=None, forces=None):
    """Collect displacement inequalities for each independently movable blocker."""
    refs = component_refs(board)
    blockers = {refs[k] for k in witness.blocking_comp_ids if k in refs}
    objects = set(witness.object_refs)
    if not forces and (rounds >= 2 or benders_cut or witness.evidence_level == "CAPACITY_CUT_PROOF"
            or witness.kind == "diff_pair_polarity_cross"
            or any(p.polarity_crossings and objects.intersection((p.pair_name, p.positive_net, p.negative_net))
                   for p in audit.diff_pair_reports)):
        involved = blockers | {refs[k] for k in objects if k in refs}
        return BottleneckDiagnosis(3, "structural_repack", tuple(sorted(involved)))

    policies = resolve_mobility_policies(board, contract)
    fixed = fixed_components(board, contract)
    rigid = {k for k, p in policies.items() if p.mode == "rigid_member"}
    elastic, limits = set(), {}
    for group in contract.module_groups:
        if group.mode != "rigid":
            continue
        rigid.update(refs[r] for r in group.members if r in refs)
        if eligible is not None:
            members = {refs[r] for r in group.members if refs.get(r) in eligible}
            if not members:
                continue
            members.intersection_update(elastic_members(board, contract, group))
        else:
            members = elastic_members(board, contract, group)
        elastic.update(members)
        for k in members:
            limits[k] = min(limits.get(k, float("inf")), group.edge_fallback_tolerance_mm)
    rigid.difference_update(k for k, p in policies.items() if p.mode == "free")
    poses = pose_map(board, plan)
    components = {c.id: c for c in board.components}
    shapes = {k: courtyard_world(c, poses[k]) for k, c in components.items()}
    nets = frozenset(p.net for c in board.components for p in c.pads if p.net and p.net in objects)
    width, clearance = max((_rules(board, contract, net) for net in sorted(nets)),
                           key=sum, default=(board.default_track_width_mm, board.default_clearance_mm))
    if len(witness.layer_ids) > 1:
        width = max(width, *(r.via_diameter_mm for r in contract.net_classes if nets.intersection(r.nets)),
                    board.default_via_diameter_mm)
    x, y, u, v = witness.region_bbox.bounds
    center = Point((x + u) / 2, (y + v) / 2)
    obstacle = center
    gap = clearance + width / 2
    if witness.kind == "channel_overflow" and (x == u) != (y == v):
        obstacle = LineString([(x, y), (u, v)])
    elif witness.kind in {"pad_escape_blocked", "unconnected_endpoint", "copper_clearance"}:
        for k, comp in components.items():
            if not shapes[k].covers(center):
                continue
            for pad in comp.pads:
                if nets and pad.net not in nets:
                    continue
                copper = footprint_to_world(pad.local_copper(), poses[k])
                if copper.covers(center):
                    obstacle, gap = copper, 2 * clearance + width
                    break

    proximity = _proximity(contract, components, poses)
    diagnosis = BottleneckDiagnosis(2, "elastic_micro_perturb", nets=nets, unlocks=frozenset(elastic))
    if forces:
        diagnosis.kind = "force_push_2d"
    structural = set()
    for k in sorted(components.keys() - fixed):
        if forces and k not in forces:
            continue
        shape, comp, pose = shapes[k], components[k], poses[k]
        policy = policies.get(k)
        limit = policy.max_drift_mm if policy else None
        radius = limits.get(k, 2.) if limit is None else limit
        implicated = k in blockers or k in objects or comp.designator in objects
        if not radius or (not forces and not implicated and shape.distance(obstacle) > radius + gap):
            continue
        layers = _layers(board, comp, pose)
        rows = []
        intrusions = []
        pad_intrusions = []
        if forces:
            rows.extend(forces[k][0])
            diagnosis.nets = diagnosis.nets.union(forces[k][1])
        for region, feature in _keepouts(board, comp, pose, shape):
            rows.append(_exit(feature, region.polygon, max(clearance, 1e-6)))
            if feature is shape:
                intrusions.append(region.region_id)
            else:
                pad_intrusions.append(region.region_id)
        # For an explicitly obstructed routing corridor, also try clearing
        # the corner shared by a track exclusion and the named blocker.
        # This optional trial never restricts mechanical placement legality.
        if not forces and witness.kind == "channel_overflow" and k in blockers:
            for region in board.geometry_regions:
                if (region.kind == "keepout" and region.applies_to(witness.layer_ids or layers)
                        and "TRACK" in set(map(str.upper, region.prohibit_types))
                        and region.region_id not in intrusions and region.polygon.intersects(obstacle)
                        and region.polygon.intersects(shape)):
                    rows.append(_exit(shape, region.polygon, clearance))
                    intrusions.append(region.region_id)
        if (not forces and witness.kind in {"pad_escape_blocked", "channel_overflow", "unconnected_endpoint",
                             "copper_clearance", "diff_pair_sweep_blocked"}
                and (not witness.layer_ids or layers.intersection(witness.layer_ids))
                and not any(p.net in nets for p in comp.pads)
                and shape.distance(obstacle) < gap - _EPS):
            rows.append(_separate(shape, obstacle, gap))
        disks = list(proximity.get(k, ()))
        for dx, dy, maximum in disks:
            length = hypot(dx, dy)
            if length:
                rows.append((dx / length, dy / length, length - maximum))
        if not any(b > _EPS for _, _, b in rows):
            continue
        if k in rigid and k not in elastic:
            structural.add(k)
            continue
        for other, neighbor in shapes.items():
            if k != other and poses[other].layer == pose.layer and shape.distance(neighbor) <= radius:
                rows.append(_separate(shape, neighbor, 0.))
        if policy and policy.allowed_translation_region:
            left, bottom, right, top = policy.allowed_translation_region.bounds
            rows.extend([(1., 0., left - pose.x_mm), (-1., 0., pose.x_mm - right),
                         (0., 1., bottom - pose.y_mm), (0., -1., pose.y_mm - top)])
        if limit is not None:
            disks.append((comp.x_mm - pose.x_mm, comp.y_mm - pose.y_mm, limit))
        if intrusions:
            diagnosis.keepout_intrusions[k] = tuple(intrusions)
        if pad_intrusions:
            diagnosis.pad_keepout_intrusions[k] = tuple(pad_intrusions)
        diagnosis.halfspaces[k] = rows
        diagnosis.radii[k] = radius
        diagnosis.proximity[k] = disks
        diagnosis.suggested_step_mm = max(diagnosis.suggested_step_mm, max(b for _, _, b in rows))
    if diagnosis.halfspaces:
        diagnosis.target_comp_ids = tuple(sorted(diagnosis.halfspaces, key=lambda k: (k not in blockers, k)))
        return diagnosis
    if structural:
        return BottleneckDiagnosis(3, "structural_repack", tuple(sorted(structural)))
    return BottleneckDiagnosis(1, "routing_only")


def _bounded_step(rows, radius, disks):
    """Tighten tangent cuts until every circular bound passes exact verification."""
    rows = list(rows)
    for _ in range(8):
        step = solve_min_norm_2d(rows, radius)
        if step is None:
            return None
        for x, y, limit in disks:
            dx, dy = x - step[0], y - step[1]
            length = hypot(dx, dy)
            if length > limit + 1e-9:
                nx, ny = dx / length, dy / length
                rows.append((nx, ny, nx * x + ny * y - limit))
                break
        else:
            return step
    return None


def micro_perturb_trials(scorer, plan, diagnosis, *, unlocks=(), source_audit=None):
    """Yield only geometrically verified one-component translations."""
    from ..orchestrator.coopt_v2 import Trial

    if diagnosis.level != 2:
        return
    components = {c.id: c for c in scorer.board.components}
    previous_overlaps = silkscreen_overlaps(components, pose_map(scorer.board, plan))
    for k in diagnosis.target_comp_ids:
        step = _bounded_step(diagnosis.halfspaces[k], diagnosis.radii[k], diagnosis.proximity[k])
        if step is None or hypot(*step) < _EPS:
            continue
        moved = translate(plan, {k}, *step)
        allowed = frozenset(unlocks) | (diagnosis.unlocks & {k})
        if not scorer.legal(moved, allowed, source_audit=source_audit):
            continue
        comp = components[k]
        poses = pose_map(scorer.board, moved)
        if silkscreen_overlaps(components, poses, {k}) - previous_overlaps:
            continue
        pose = poses[k]
        shape = courtyard_world(comp, pose)
        if any(_keepouts(scorer.board, comp, pose, shape)):
            continue
        action = "force_push_2d" if diagnosis.kind == "force_push_2d" else "micro_perturb_2d"
        yield Trial(action, moved, {p.net for p in comp.pads if p.net} | diagnosis.nets, allowed)
