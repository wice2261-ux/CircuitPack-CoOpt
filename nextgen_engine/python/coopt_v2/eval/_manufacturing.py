"""Physical checks independent of the router's spatial index and connectivity model."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from json import dumps

from shapely import STRtree
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry

from .._geometry import footprint_to_world
from ..protocol.rules import feature_fingerprint
from .copper import GEOMETRY_EPS_MM


def digest(value):
    """Ignore sub-nanometer noise introduced by the editor's mm/mil conversions."""
    def normalize(obj):
        if isinstance(obj, float):
            return round(obj, 7) or 0.0
        if isinstance(obj, (list, tuple)):
            return [normalize(v) for v in obj]
        if isinstance(obj, dict):
            return {str(k): normalize(v) for k, v in obj.items()}
        return obj

    return sha256(dumps(normalize(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _feature_rows(regions, tracks, vias):
    for item in regions:
        yield item.region_id, item
    for item in (*tracks, *vias):
        yield item.id, item


def check_preserved(board, baseline, routing, report):
    snapshot = baseline.source_snapshot
    expected = dict(snapshot.preserved_feature_fingerprints) if snapshot else {}
    for key, item in _feature_rows(baseline.geometry_regions, baseline.tracks, baseline.vias):
        if item.mutation_policy == "preserve":
            expected.setdefault(key, feature_fingerprint(item))
    actual = defaultdict(list)
    for key, item in _feature_rows(board.geometry_regions, routing.tracks, routing.vias):
        if key in expected or item.mutation_policy == "preserve":
            actual[key].append(feature_fingerprint(item))
    for key, fingerprint in sorted(expected.items()):
        found = actual.get(key, [])
        if found != [fingerprint]:
            reason = "missing" if not found else "duplicate" if len(found) > 1 else "changed"
            report.preserved_feature_violations.append(dict(object_ref=key, reason=reason))
    native = snapshot.native_rules if snapshot and snapshot.native_rules else baseline.native_rules
    if native is not None and native != board.native_rules:
        report.preserved_feature_violations.append(dict(object_ref="native_rules", reason="changed"))
    report.preserved_features_digest = digest([actual, board.native_rules.model_dump() if board.native_rules else None])


@dataclass(frozen=True)
class Drill:
    ref: str
    kind: str
    net: str
    core: BaseGeometry
    radius: float
    layers: frozenset[int]
    plated: bool
    structure: str = ""

    def inventory(self):
        geometry = self.core.__geo_interface__ if self.core.geom_type == "Polygon" else sorted(self.core.coords)
        return digest([self.ref, self.kind, self.net, geometry, self.radius, sorted(self.layers),
                       self.plated, self.structure])


@dataclass(frozen=True)
class ViaPadInteraction:
    copper_relation: str
    drill_relation: str
    mask_relation: str
    authorization: str


def _physical_span(via, active):
    span = via.physical_drill_span or via.layer_ids or active
    return active if via.span_kind == "unknown_span" or 12 in span else span


def check_layer_operations(baseline, contract, routing, copper, report):
    """Keep the source permissions stable even if new tracks change re-import evidence."""
    policies = defaultdict(list)
    for policy in (*baseline.layer_operation_policies, *contract.layer_policies):
        region = box(*policy.region_bbox.bounds) if policy.region_bbox else None
        policies[policy.layer_id].append((policy, region))
    if not any(op in ("forbid", "requires_validation") for group in policies.values() for policy, _ in group
               for op in (policy.route_track, policy.place_via_land, policy.drill_through)):
        return

    def check(key, net, layer, operation, shape):
        for policy, region in reversed(policies[layer]):
            if policy.net_filter and net not in policy.net_filter:
                continue
            denied = getattr(policy, operation) in ("forbid", "requires_validation")
            if region is not None:
                # A scoped allow only overrides the base policy inside its boundary.
                if not (region.intersects(shape) if denied else region.covers(shape)):
                    continue
            if denied:
                report.copper_keepout_violations.append(dict(
                    object_ref=key, layer_id=layer, region_id="layer_operation_policy", operation=operation,
                ))
            break

    for item in copper:
        if item.kind in ("TRACK", "VIA"):
            for layer in item.layers:
                check(item.ref, item.net, layer, "route_track" if item.kind == "TRACK" else "place_via_land",
                      item.geometry)
    for via in routing.vias:
        span = _physical_span(via, baseline.active_copper_layers)
        drill = Point(via.x_mm, via.y_mm).buffer(via.drill_mm / 2)
        for layer in span:
            check(via.id, via.net, layer, "drill_through", drill)


def _check_pairs(drills, rules, errors):
    if not drills:
        return
    same = rules.same_net_drill_clearance_mm or 0
    other = rules.diff_net_drill_clearance_mm or 0
    plated = rules.hole_to_hole_plated_mm or 0
    axes = [d.core for d in drills]
    limit = 2 * max(d.radius for d in drills) + max(same, other, plated)
    left, right = STRtree(axes).query(axes, predicate="dwithin", distance=limit)
    for i, j in zip(left, right):
        if i >= j:
            continue
        a, b = drills[i], drills[j]
        shared = a.layers & b.layers
        if not shared or (a.structure and a.structure == b.structure and
                          a.structure in rules.approved_via_structures):
            continue
        minimum = same if a.net and a.net == b.net else other
        if a.plated and b.plated:
            minimum = max(minimum, plated)
        # Signed distance on the two axes is exact for round holes and slots,
        # including intersections too shallow for polygonized circles to see.
        gap = a.core.distance(b.core) - a.radius - b.radius
        overlap = gap < -1e-12 or (not a.radius and not b.radius and a.core.relate_pattern(b.core, "T********"))
        if overlap or gap + GEOMETRY_EPS_MM < minimum:
            errors.append(dict(rule_id="physical_drill_overlap" if overlap else "drill_clearance",
                               objects=sorted([a.ref, b.ref]), layer_ids=sorted(shared), clearance_mm=gap,
                               required_clearance_mm=minimum))


def _interaction(via, pad, copper, expansion, rules):
    center = Point(via.x_mm, via.y_mm)
    gap = center.distance(copper)
    land = via.diameter_mm / 2
    radius = via.drill_mm / 2
    relation = "overlap" if gap < land else "touch" if gap == land else "disjoint"
    if copper.covers(center) and center.distance(copper.boundary) >= radius:
        drill = "inside"
    elif gap <= radius:
        drill = "intersect"
    else:
        drill = "outside"
    authorization = "none"
    if rules.via_in_pad_policy != "forbid" and pad.allow_via_in_pad is not False:
        if pad.allow_via_in_pad:
            authorization = "explicit_pad"
        elif rules.via_in_pad_policy == "allow" or (
            via.approved_structure_id in rules.approved_via_structures and via.approved_structure_id
            and "vippo" in (via.process_step.lower(), via.approved_structure_id.lower())
        ):
            authorization = "qualified_process"
    mask = "unknown"
    bridge = None
    if expansion is not None and pad.solder_mask_expansion_mm is not None:
        opening = copper.buffer(pad.solder_mask_expansion_mm)
        if land + expansion <= 0 or opening.is_empty:
            mask = "covered"
        else:
            bridge = max(0.0, center.distance(opening) - (land + expansion))
            mask = "bridge_insufficient" if bridge + GEOMETRY_EPS_MM < (rules.min_solder_mask_bridge_mm or 0) else "exposed"
    return ViaPadInteraction(relation, drill, mask, authorization), bridge


def _check_via_pads(board, routing, smd, rules, report):
    if not smd:
        return
    tree = STRtree([item.geometry for item, _ in smd])
    margin = max(0, max(pad.solder_mask_expansion_mm or 0 for _, pad in smd))
    outer = {layer.layer_id: layer.side for layer in board.layer_stack if layer.side != "INNER"}
    if not outer:
        outer = {1: "OUTER_TOP", 2: "OUTER_BOTTOM"}
    for via in routing.vias:
        if not via.drill_mm:
            continue
        span = _physical_span(via, board.active_copper_layers)
        top, bottom = via.top_solder_expansion_mm, via.bottom_solder_expansion_mm
        if top is None:
            top = rules.top_solder_expansion_mm
        if bottom is None:
            bottom = rules.bottom_solder_expansion_mm
        extra = max(0, top or 0, bottom or 0)
        radius = max(via.drill_mm, via.diameter_mm) / 2 + margin + extra + (rules.min_solder_mask_bridge_mm or 0)
        indices = tree.query(Point(via.x_mm, via.y_mm), predicate="dwithin", distance=radius)
        for idx in sorted(indices):
            item, pad = smd[idx]
            for layer in sorted(set(item.layers).intersection(span)):
                expansion = None
                if layer in outer:
                    expansion = top if outer[layer] == "OUTER_TOP" else bottom
                interaction, bridge = _interaction(via, pad, item.geometry, expansion, rules)
                rule = None
                if interaction.drill_relation != "outside" and interaction.authorization == "none":
                    rule = "via_in_pad"
                elif interaction.drill_relation == "outside" and interaction.mask_relation == "bridge_insufficient":
                    rule = "solder_mask_bridge"
                elif interaction.mask_relation == "unknown" and interaction.copper_relation != "disjoint":
                    report.unverified_manufacturing_checks.append(f"solder_mask_bridge:{via.id}:{item.ref}:{layer}")
                if rule:
                    report.via_in_pad_violations.append(dict(
                        rule_id=rule, via_id=via.id, pad_ref=item.ref, layer_id=layer,
                        mask_bridge_mm=bridge, **asdict(interaction),
                    ))


def _check_via_dimensions(via, span, rules, report):
    if via.span_kind == "unknown_span":
        report.unverified_manufacturing_checks.append(f"unknown_span:{via.id}")
    elif rules.authorized_via_spans is not None and list(span) not in rules.authorized_via_spans:
        report.drill_clearance_violations.append(dict(rule_id="unauthorized_span", object_ref=via.id, layer_ids=span))
    if not via.net:
        return  # Mechanical holes are not governed by routing-via dimensions.
    for dim, value in (("diameter", via.diameter_mm), ("drill", via.drill_mm)):
        lo = getattr(rules, f"via_min_{dim}_mm")
        hi = getattr(rules, f"via_max_{dim}_mm")
        if (lo is not None and value + GEOMETRY_EPS_MM < lo) or (hi is not None and value - GEOMETRY_EPS_MM > hi):
            report.drill_clearance_violations.append(dict(rule_id=f"via_{dim}", object_ref=via.id, actual_mm=value,
                                                         min_mm=lo, max_mm=hi))
    ring = (via.diameter_mm - via.drill_mm) / 2
    if ring + GEOMETRY_EPS_MM < (rules.min_annular_ring_mm or 0):
        report.drill_clearance_violations.append(dict(rule_id="annular_ring", object_ref=via.id, actual_mm=ring,
                                                     required_mm=rules.min_annular_ring_mm))


def check_manufacturing(board, poses, routing, copper, outline, cutouts, rules, report):
    report.effective_rule_digest = rules.effective_rule_digest
    report.manufacturing_status = rules.manufacturing_status
    report.unverified_manufacturing_checks = list(rules.unverified_rules)
    errors = report.drill_clearance_violations
    errors.extend(dict(rule_id="rule_conflict", reason=reason) for reason in rules.rule_conflicts)
    drills, smd = [], []
    pads = {c.id: c.pads for c in board.components}
    active = board.active_copper_layers
    seen = set()
    for item in copper:
        if item.kind != "PAD":
            continue
        key = item.endpoint[0], item.pad_index
        pad = pads[key[0]][key[1]]
        if not pad.hole_mm and not pad.hole_width_mm and pad.hole_shape == "NONE":
            if not pad.is_through_hole and item.layers:
                smd.append((item, pad))
            continue
        if key in seen:
            continue  # Unplated pads have one independent copper primitive per layer.
        seen.add(key)
        core, radius = pad.local_hole_core()
        if core.is_empty:
            report.unverified_manufacturing_checks.append(f"hole_geometry:{item.ref}")
            continue
        axis = footprint_to_world(core, poses[item.endpoint[0]])
        drills.append(Drill(item.ref, "PAD", pad.net, axis, radius, frozenset(active), pad.plated))
        if pad.plated and rules.min_annular_ring_mm is not None and (
            not item.geometry.covers(axis)
            or axis.distance(item.geometry.boundary) - radius + GEOMETRY_EPS_MM < rules.min_annular_ring_mm
        ):
            errors.append(dict(rule_id="annular_ring", object_ref=item.ref, required_mm=rules.min_annular_ring_mm))
    inventory = []
    for via in routing.vias:
        span = _physical_span(via, active)
        _check_via_dimensions(via, span, rules, report)
        inventory.append(digest([via.id, via.span_kind, via.process_step, via.conductive_span or via.layer_ids or active,
                                 sorted(via.unused_inner_layers), via.diameter_mm, via.top_solder_expansion_mm,
                                 via.bottom_solder_expansion_mm]))
        if via.drill_mm:
            drills.append(Drill(via.id, "VIA", via.net, Point(via.x_mm, via.y_mm), via.drill_mm / 2,
                                frozenset(span), via.feature_role != "mounting_hole", via.approved_structure_id))
    report.drill_inventory_digest = digest(sorted(inventory + [d.inventory() for d in drills]))
    _check_pairs(drills, rules, errors)
    _check_via_pads(board, routing, smd, rules, report)
    # Query the unbuffered track and via axes with analytic radii. The polygon
    # approximation of a round join can hide a shallow drill/copper collision.
    radii = {track.id: track.width_mm / 2 for track in routing.tracks}
    radii.update({via.id: via.diameter_mm / 2 for via in routing.vias})
    reach = max(radii.values(), default=0)
    cores = [(obj.centerline if obj.centerline is not None else obj.center)
             if obj.kind in ("TRACK", "VIA") else obj.geometry for obj in copper]
    tree = STRtree(cores)
    minimum = rules.hole_to_copper_clearance_mm or 0
    boundary = outline.boundary if outline is not None else None
    for hole in drills:
        margin = hole.radius + rules.drill_to_edge_mm - GEOMETRY_EPS_MM
        if (outline is not None and (not outline.covers(hole.core) or hole.core.distance(boundary) < margin)
                or not cutouts.is_empty and (hole.core.distance(cutouts) < margin or hole.core.intersects(cutouts))):
            errors.append(dict(rule_id="drill_to_edge", object_ref=hole.ref, required_mm=rules.drill_to_edge_mm))
        for idx in sorted(tree.query(hole.core, predicate="dwithin", distance=hole.radius + minimum + reach)):
            obj = copper[idx]
            if (obj.kind == hole.kind and obj.ref == hole.ref) or (hole.plated and obj.net and obj.net == hole.net):
                continue
            shared = hole.layers.intersection(obj.layers)
            if not shared:
                continue
            radius = radii[obj.ref] if obj.kind in ("TRACK", "VIA") else 0
            gap = hole.core.distance(cores[idx]) - hole.radius - radius
            if gap + GEOMETRY_EPS_MM < minimum or (not hole.radius and hole.core.relate_pattern(obj.geometry, "T********")):
                errors.append(dict(rule_id="hole_to_copper", objects=[hole.ref, obj.ref], layer_ids=sorted(shared),
                                   clearance_mm=gap, required_clearance_mm=minimum))
    report.unverified_manufacturing_checks = sorted(set(report.unverified_manufacturing_checks))
    if report.unverified_manufacturing_checks:
        report.manufacturing_status = "unresolved"
