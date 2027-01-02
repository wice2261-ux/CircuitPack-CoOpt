"""Component-relative restrictions shared by placement projection and native writeback."""

from collections import defaultdict

from shapely import affinity, unary_union
from shapely.geometry import Point, box

from cpco.ir import mm_to_mil
from ._geometry import courtyard_world
from .protocol.board import FootprintOutline, GeometryRegion

PREFIX = "cpco_ko_"


def bind_keepouts(regions, components, records):
    """Bind only unambiguous board regions. Preserve mechanical and footprint records."""
    native = {r.id for r in records if r.kind == "REGION"}
    # Disconnected contours in a single record cannot be moved independently.
    multipart = {r.region_id.rpartition(":")[0] for r in regions
                 if r.region_id.endswith(":1") and r.region_id not in native}
    owners = {PREFIX + c.id: c for c in components}
    for region in regions:
        if (region.feature_role != "keepout" or region.footprint or region.locked
                or region.region_id not in native or region.region_id in multipart):
            continue
        shape = region.polygon
        if region.region_id.startswith(PREFIX):
            region.mutation_policy = "component_bound"
            comp = owners.get(region.region_id) or owners.get(region.region_id.split(":", 1)[0])
            if not comp:
                continue
        else:
            # A component exclusion is a static placement obstacle.
            if not region.prohibit_types or "COMPONENT" in region.prohibit_types:
                continue
            enclosed = [c for c in components if shape.covers(Point(c.x_mm, c.y_mm))]
            if len(enclosed) != 1 or enclosed[0].locked:
                continue
            comp = enclosed[0]
            body = courtyard_world(comp, comp)
            if shape.area > 6 * body.area or shape.intersection(body).area < .5 * body.area:
                continue
        local = affinity.rotate(affinity.translate(shape, -comp.x_mm, -comp.y_mm),
                                -comp.angle_deg, origin=(0, 0))
        layers = region.layer_ids
        if comp.layer == "BOTTOM":
            local = affinity.scale(local, xfact=-1, origin=(0, 0))
            layers = [3 - n if n in (1, 2) else n for n in layers]
        region.bound_comp_id = comp.id
        region.mutation_policy = "component_bound"
        region.footprint = FootprintOutline(comp_id=comp.id, outer=list(local.exterior.coords),
                                            holes=[list(h.coords) for h in local.interiors], layers=layers)


def managed(region):
    return region.mutation_policy == "component_bound" and region.region_id.startswith(PREFIX)


def generate_keepouts(board, regions, poses, specs):
    """Build exclusions per owner, layer and prohibition from the final world courtyard."""
    refs = {c.designator: c for c in board.components}
    refs.update((c.id, c) for c in board.components)
    existing = defaultdict(list)
    for region in regions:
        if region.kind == "keepout" and region.bound_comp_id:
            existing[region.bound_comp_id].append(region)
    used = {r.region_id for r in regions}
    for spec in specs:
        comp = refs.get(spec.comp_ref)
        if comp is None:
            raise ValueError(f"Unknown component keepout owner {spec.comp_ref!r}")
        for ref in spec.except_refs:
            if ref not in refs:
                raise ValueError(f"Unknown component keepout exception {ref!r}")
        exempt = list(dict.fromkeys(refs[ref].id for ref in spec.except_refs))
        body = courtyard_world(comp, poses[comp.id])
        x, y, u, v = body.bounds
        m = spec.margin_mm
        requested_box = box(x - m, y - m, u + m, v + m)
        interior = requested_box.buffer(-1e-6)
        flags = set(map(str.upper, spec.prohibit_types))
        for layer in dict.fromkeys(spec.layer_ids):
            requested = board.active_copper_layers if layer == 12 else [layer]
            covered = set()
            for n in requested:
                shapes = [r.polygon for r in existing[comp.id]
                          if r.applies_to([n]) and flags.issubset(map(str.upper, r.prohibit_types))
                          and set(r.except_comp_ids) == set(exempt)]
                if shapes and unary_union(shapes).covers(interior):
                    covered.add(n)
            remaining = [n for n in requested if n not in covered] if covered else [layer]
            for n in remaining:
                key = PREFIX + comp.id
                if key in used:
                    key += f":{n}"
                if key in used:
                    base = key + ":" + "-".join(sorted(p.lower() for p in spec.prohibit_types))
                    key = base
                    suffix = 1
                    while key in used:
                        key = f"{base}:{suffix}"
                        suffix += 1
                used.add(key)
                region = GeometryRegion(
                    region_id=key, kind="keepout", feature_role="keepout", layer_ids=[n],
                    bound_comp_id=comp.id, mutation_policy="component_bound",
                    except_comp_ids=exempt,
                    prohibit_types=spec.prohibit_types,
                    outer_ring_mm=list(requested_box.exterior.coords),
                )
                existing[comp.id].append(region)
                yield region


def _native_path(region):
    # Serialize the projected rings, retaining holes and non-axis-aligned vertices.
    shape = region.polygon
    if shape.equals(shape.envelope):
        x, y, u, v = shape.bounds
        return [["R", mm_to_mil(x), mm_to_mil(v), mm_to_mil(u-x), mm_to_mil(v-y), 0, 0]]
    paths = []
    for ring in (shape.exterior, *shape.interiors):
        coords = [mm_to_mil(value) for point in ring.coords for value in point]
        paths.append([*coords[:2], "L", *coords[2:]])
    return paths


def write_keepouts(stream, index, records, board, placement, contract, moved):
    placed = board.with_placed_regions(placement, contract)
    by_id = {r.id: r for r in records if r.kind == "REGION"}
    replace = {key for key, r in by_id.items() if contract is not None and key.startswith(PREFIX)
               and not r.payload.get("locked")}
    new = []
    ticket = max((r.header.get("ticket", 0) for r in records
                  if r.kind != "REGION" or r.id not in replace), default=0)
    for r in placed.geometry_regions:
        if managed(r) and contract is not None:
            ticket += 1
            new.append((dict(type="REGION", id=r.region_id, ticket=ticket),
                        dict(partitionId="", groupId=0, layerId=r.layer_ids[0], width=.2,
                             prohibitType=r.prohibit_types, regionType="PROHIBIT", name="PROHIBIT",
                             locked=False, path=_native_path(r))))
        elif r.bound_comp_id and r.bound_comp_id in moved:
            by_id[r.region_id].update_payload(path=_native_path(r), **(
                {"layerId": r.layer_ids[0]} if r.layer_ids else {}))
    if {h["id"]: data for h, data in new} == {key: by_id[key].payload for key in replace}:
        return False
    if replace:
        stream.records[:] = [r for r in stream.records if not (
            r.doc_index == index and r.kind == "REGION" and r.id in replace)]
    stream.insert_records(index, new)
    return bool(replace or new)
