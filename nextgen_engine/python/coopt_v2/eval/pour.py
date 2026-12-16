"""Independent conservative copper preview for dedicated plane layers."""

from collections import defaultdict

from shapely import get_parts
from shapely.geometry import Point, box
from shapely.ops import unary_union

from ..protocol import ComponentPoseV2, Contractv2, GeometryRegion, RoutingResultV2
from ..protocol.rules import effective_layer_policy, resolve_effective_rules
from ._manufacturing import _physical_span
from .copper import copper_primitives


def _intents(board):
    return [r for r in board.geometry_regions
            if r.kind == "copper_zone" and r.feature_role == "pour_intent" and r.net.strip()]


def eligible_plane_pours(board) -> list[GeometryRegion]:
    """Expand multi-layer intents only onto eligible active layers."""
    if not board.layer_operation_policies:
        return []
    result = []
    inner = {s.layer_id for s in board.layer_stack if s.side == "INNER"}
    intents = _intents(board)
    contract = Contractv2()
    for layer in board.active_copper_layers:
        local = [r for r in intents if layer in r.layer_ids]
        single = len({r.net for r in local}) == 1
        for region in local:
            policy = effective_layer_policy(board, contract, layer, region.net)
            if not policy or policy.drill_through == "forbid" or policy.attach_to_copper == "forbid":
                continue
            if policy.route_track == "forbid" or (
                layer in inner and single and policy.route_track == "prefer_avoid"
            ):
                result.append(region.model_copy(update={"layer_ids": [layer]}))
    return result


def realize_pours_conservative(board, placement, routing, contract) -> list[GeometryRegion]:
    contract = contract or Contractv2()
    policies = [*board.layer_operation_policies, *contract.layer_policies]
    policy_board = board.model_copy(update={"layer_operation_policies": policies})
    groups = defaultdict(list)
    for region in eligible_plane_pours(policy_board):
        groups[region.layer_ids[0], region.net].append(region)
    if not groups:
        return []
    rules = resolve_effective_rules(board, contract)
    holes = rules.hole_to_copper_clearance_mm or 0
    outlines = [r.polygon for r in board.geometry_regions if r.kind == "board_outline"]
    if not outlines and board.board_outline_bbox:
        outlines = [box(*board.board_outline_bbox.bounds)]
    if not outlines:
        return []
    outline = unary_union(outlines).buffer(-rules.copper_to_edge_mm)
    cutouts = unary_union([r.polygon for r in board.geometry_regions if r.kind == "cutout"])
    routing = routing or RoutingResultV2.from_board(board)
    poses = {c.id: ComponentPoseV2.from_component(c) for c in board.components}
    if placement:
        poses.update((p.comp_id, p) for p in placement.poses)
    copper = list(copper_primitives(board, poses, routing, preview_fills=[]))
    widths, clearances = {}, {}
    for rule in contract.net_classes:
        for name in rule.nets:
            width = rule.width_profile.nominal_width_mm if rule.width_profile else rule.width_mm
            widths[name] = max(widths.get(name, 0), width)
            clearances[name] = max(clearances.get(name, 0), rule.clearance_mm)

    def clearance(name):
        return clearances.get(name, board.default_clearance_mm)

    result = []
    for (layer, net), parents in groups.items():
        half = max(widths.get(net, board.default_track_width_mm) / 2, 0.075)
        material = unary_union([r.polygon for r in parents]).intersection(outline)
        exclusions = [cutouts.buffer(max(half, rules.copper_to_edge_mm))]
        for r in board.geometry_regions:
            if not r.applies_to([layer]):
                continue
            if r.kind == "keepout" and (
                not r.prohibit_types or {"COPPER", "POUR"}.intersection(map(str.upper, r.prohibit_types))
            ):
                exclusions.append(r.polygon.buffer(half))
            elif r.kind == "copper_zone" and r.feature_role == "pour_intent" and r.net != net:
                exclusions.append(r.polygon.buffer(max(clearance(net), clearance(r.net)) + half))
        for item in copper:
            if item.kind == "VIA":
                continue
            if item.net != net and layer in item.layers:
                margin = max(clearance(net), clearance(item.net)) + half
                exclusions.append(item.geometry.buffer(margin + item.uncertainty_mm))
            if item.cavity is not None and (item.nonplated or item.net != net):
                exclusions.append(item.cavity.buffer(holes + half + item.uncertainty_mm))
        for via in routing.vias:
            if via.net == net and via.feature_role != "mounting_hole":
                continue
            if layer in _physical_span(via, board.active_copper_layers):
                radius = max(via.diameter_mm / 2 + max(clearance(net), clearance(via.net)),
                             via.drill_mm / 2 + holes)
                exclusions.append(Point(via.x_mm, via.y_mm).buffer(radius + half, quad_segs=32))
        material = material.difference(unary_union(exclusions))
        # Keep eroded cores separate. Dilation of their union could reconnect
        # the two sides of a sub-width neck.
        for core in get_parts(material.buffer(-half)):
            for poly in get_parts(core.buffer(half).intersection(material)):
                if poly.geom_type != "Polygon" or poly.is_empty:
                    continue
                result.append(GeometryRegion(
                    region_id=f"preview:{layer}:{parents[0].region_id}:{len(result)}",
                    pour_parent_id=parents[0].region_id, layer_ids=[layer], net=net, kind="copper_zone",
                    feature_role="derived_fill", fill_validity="rebuilt", is_filled=True,
                    ownership="conservative_preview", mutation_policy="derived_rebuildable",
                    exact=False, approximation_tol_mm=0.002, outer_ring_mm=list(poly.exterior.coords),
                    holes_mm=[list(ring.coords) for ring in poly.interiors],
                ))
    return result
