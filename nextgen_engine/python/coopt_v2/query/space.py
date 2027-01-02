"""Inspection and conservative, planar placement-space queries."""

from itertools import combinations
from math import ceil, floor, isfinite

import numpy as np
import shapely as shp
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from cpco.pack.clustering import is_ground_net, is_power_net

from .._geometry import courtyard_world, footprint_to_world, packing_footprint_world, pad_center_world
from ..intent_geometry import slots
from ..placer.halo import compute_routing_halos_mm
from ..plugins import default_registry, extract_confirmed_stackup
from ..protocol.board import GeometryRegion
from ..protocol.intents import SymmetryArray
from ..protocol.rules import dedicated_plane_nets, resolve_effective_rules
from .models import BOARD_SECTIONS, COMPONENT_SECTIONS, TOOL_SCHEMAS


def _capabilities():
    items = {}
    for tool in TOOL_SCHEMAS:
        properties = tool["inputSchema"]["properties"]
        entry = {"status": "SUPPORTED", "phase": "P0-B"}
        if "mode" in properties:
            entry["modes"] = list(properties["mode"]["enum"])
        items[tool["name"]] = entry
    items["inspect_board"]["sections"] = list(BOARD_SECTIONS)
    items["query_components"]["sections"] = list(COMPONENT_SECTIONS)
    for name in ("analyze_space", "evaluate_placement", "validate_intent_draft", "inspect_diagnostics"):
        items[name]["phase"] = "P0-C"
    for name in ("analyze_domain", "plan_eco"):
        if name in items:
            items[name]["phase"] = "P1"
    for name in ("fit_group", "fit_array", "SpatialRelation", "SymmetryArray", "RegionConstraint"):
        items[name] = {"status": "SUPPORTED", "phase": "P0-C"}
    for name in (
        "EcoRequest", "CurrentLoop", "ElectricalPath", "PowerBranch", "ReturnReference",
        "CopperPourIntent", "ViaPattern", "ShieldBoundary", "GroundDomain",
        "ThermalRelation", "HeightRegion", "SidePolicy", "diff_pair_skew_audit",
    ):
        items[name] = {"status": "SUPPORTED", "phase": "P1"}
    for name in (
        "controlled_impedance", "thermal_physics", "STEP", "pdn_ir_drop",
        "rf_physics", "irregular_common_centroid", "test_access_dft", "component_kb",
    ):
        items[name] = {"status": "SUPPORTED", "phase": "P2", "plugin_backed": True}
    items["plugins"] = default_registry().list_plugins()
    return items


def _holes(board, components):
    for via in sorted(board.vias, key=lambda v: v.id):
        if via.feature_role == "mounting_hole" or (
            not via.net and via.drill_mm > 0 and (via.via_type.upper() == "NPTH" or via.drill_mm >= 1)
        ):
            yield via.model_dump(mode="json"), Point(via.x_mm, via.y_mm).buffer(via.diameter_mm / 2)
    for c in sorted(components, key=lambda c: (c.designator, c.id)):
        for pad in c.pads:
            if pad.plated or pad.net:
                continue
            hole = footprint_to_world(pad.local_hole(), c)
            if not hole.is_empty:
                yield dict(id=pad.pad_id, designator=c.designator, feature_role="mounting_hole",
                           x_mm=hole.centroid.x, y_mm=hole.centroid.y, drill_mm=pad.hole_mm), hole


def _regions(session):
    board = session.board.with_placed_regions(session.placement, session.contract)
    regions = list(board.geometry_regions)
    # Embedded outline holes are also queryable cutouts. Preserve islands from
    # any other overlapping outlines when projecting the voids.
    outlines = [r for r in regions if r.kind == "board_outline"]
    if any(r.holes_mm for r in outlines):
        material = unary_union([r.polygon for r in outlines])
        for r in outlines:
            for index, ring in enumerate(r.holes_mm):
                for part, shape in enumerate(shp.get_parts(Polygon(ring).difference(material))):
                    if shape.area:
                        regions.append(GeometryRegion(
                            region_id=f"{r.region_id}:hole:{index}:{part}", kind="cutout",
                            outer_ring_mm=list(shape.exterior.coords),
                            holes_mm=[list(h.coords) for h in shape.interiors], exact=r.exact,
                        ))
    return sorted(regions, key=lambda r: r.region_id)


def _outline(regions, bbox=None):
    outlines = [r.polygon for r in regions if r.kind == "board_outline"]
    gross = unary_union([Polygon(p.exterior) for p in outlines])
    material = unary_union(outlines)
    cutouts = [r.polygon for r in regions if r.kind == "cutout"]
    if cutouts:
        material = material.difference(unary_union(cutouts))
    if bbox is not None:
        gross, material = gross.intersection(bbox), material.intersection(bbox)
    return gross, material


def _pour(r):
    fields = {"region_id", "net", "layer_ids", "is_filled", "fill_validity", "locked", "bbox"}
    return dict(r.model_dump(mode="json", include=fields), area_mm2=r.polygon.area)


def _bbox(value):
    if isinstance(value, dict):
        coords = [value.get(k, value.get(k + "_mm")) for k in ("min_x", "min_y", "max_x", "max_y")]
    else:
        coords = value
    if not isinstance(coords, (tuple, list)) or len(coords) != 4 or not all(
        type(v) in (float, int) and isfinite(v) for v in coords
    ) or coords[0] >= coords[2] or coords[1] >= coords[3]:
        raise ValueError("bbox requires four finite coordinates with min < max")
    return box(*coords)


def _rectangles(free, step, *, axes=None):
    """Enumerate maximal full-cell rectangles using a monotone histogram stack."""
    if free.is_empty or not free.area:
        return []
    if axes is None:
        x, y, right, top = free.bounds
        w, h = (right - x) / step, (top - y) / step
        if w < 1 or h < 1:
            return []
        if w * h > 2_000_000:
            raise ValueError("Grid exceeds 2000000 cells. Increase grid_step_mm or narrow bbox.")
        xs = x + np.arange(floor(w) + 1) * step
        ys = y + np.arange(floor(h) + 1) * step
    else:
        xs, ys = axes
    width, height = len(xs) - 1, len(ys) - 1
    shp.prepare(free)

    def cells(row):
        if row == height:
            return np.zeros(width, dtype=bool)
        return shp.covers(free, shp.box(xs[:-1], ys[row], xs[1:], ys[row+1]))

    result = []
    heights = np.zeros(width + 1, dtype=int)
    current = cells(0)
    for row in range(1, height + 1):
        heights[:-1] = (heights[:-1] + 1) * current
        current = cells(row)
        blocked = np.r_[0, np.cumsum(~current)]
        stack = []
        for end, value in enumerate(heights.tolist()):
            left = end
            while stack and stack[-1][1] > value:
                left, count = stack.pop()
                # A clear next row would extend this rectangle upwards.
                if blocked[end] != blocked[left]:
                    bounds = [xs[left], ys[row - count], xs[end], ys[row]]
                    w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
                    result.append(dict(bbox=bounds, width_mm=w, height_mm=h, area_mm2=w*h))
            if value and (not stack or stack[-1][1] < value):
                stack.append((left, value))
    return sorted(result, key=lambda r: (-r["area_mm2"], r["bbox"]))


def _fit_rectangles(free, step):
    # Vertex lines preserve every maximal rectangle of a rectilinear polygon,
    # including narrow fractional gaps the ordinary free_space grid can miss.
    coords = shp.get_coordinates(free)
    axes = tuple(np.unique(axis) for axis in coords.T)
    if len(axes[0]) * len(axes[1]) > 2_000_000:
        return _rectangles(free, step), [f"Complex outline uses conservative full cells, grid_step_mm={step}"]
    sloped = any(np.any(np.all(np.diff(shp.get_coordinates(ring), axis=0) != 0, axis=1))
                 for ring in shp.get_rings(shp.get_parts(free)))
    if sloped:
        # A triangle can have no complete vertex-grid cell at all.
        return _rectangles(free, step), [f"Sloped edges use conservative full cells, grid_step_mm={step}"]
    return _rectangles(free, step, axes=axes), []


def _fit_members(components, contract, comp_refs, module_id):
    if not comp_refs and module_id:
        group = next((g for g in contract.module_groups if g.pack_id == module_id), None)
        comp_refs = group.members if group else [c.id for c in components if c.group_id == module_id]
    if not comp_refs:
        raise ValueError("Provide comp_refs or a module_id with members")
    members = []
    for ref in comp_refs:
        matches = [c for c in components if ref in (c.id, c.designator)]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous component: {ref}")
        members.append(matches[0])
    if len({c.id for c in members}) != len(members):
        raise ValueError("Members must be distinct")
    return members


def _group_regions(rectangles, members, gap, data):
    x, y, r, t = unary_union([packing_footprint_world(c, c) for c in members]).bounds
    w, h = r-x+2*gap, t-y+2*gap
    data.update(required_size_mm=dict(width=w, height=h),
                area_margin_ratio=data["free_area_mm2"] / (w*h) - 1 if w*h else None)
    for rect in rectangles:
        x, y, r, t = rect["bbox"]
        for angle, width, height in ((0, w, h), (90, h, w)):
            dx, dy = r-x-width, t-y-height
            if min(dx, dy) >= -1e-9:
                yield dict(**rect, rotation_deg=angle, center_mm=[(x+r)/2, (y+t)/2],
                           margin_x_mm=max(dx, 0), margin_y_mm=max(dy, 0))


def _array_sites(rectangles, members, gap, data, rows, cols, px, py, pattern):
    n = len(members)
    if n < 2:
        raise ValueError("fit_array requires at least two members")
    rows = rows or ceil(n / (cols or n))
    cols = cols or ceil(n / rows)
    if rows * cols < n:
        raise ValueError("Insufficient array capacity")
    array = SymmetryArray(members=[c.id for c in members], rows=rows, cols=cols,
                          pattern=pattern or ("linear" if rows == 1 else "grid"))
    xs, ys = zip(*slots(array))
    nx, ny = round(max(xs)-min(xs)), round(max(ys)-min(ys))
    # Use the common local envelope so eccentric origins are safe too.
    local = [packing_footprint_world(c, c.model_copy(update=dict(x_mm=0, y_mm=0, angle_deg=0)))
             for c in members]
    left, bottom, right, top = unary_union(local).bounds
    w, h = right-left, top-bottom
    data.update(rows=ny+1, cols=nx+1, pattern=array.pattern,
                min_feasible_pitch_mm=dict(x=w+gap, y=h+gap), requested_pitch_mm=dict(x=px, y=py))
    px, py = px or w+gap, py or h+gap
    if (nx and px < w+gap-1e-9) or (ny and py < h+gap-1e-9):
        return
    bounds = (left+min(xs)*px-gap, bottom+min(ys)*py-gap, right+max(xs)*px+gap, top+max(ys)*py+gap)
    for rect in rectangles:
        x, y, r, t = rect["bbox"]
        for angle in (0, 90):
            l, b, u, v = bounds
            available_x, available_y = r-x, t-y
            if angle:
                l, b, u, v = -v, l, -b, u
                available_x, available_y = available_y, available_x
            x0, y0, x1, y1 = x-l, y-b, r-u, t-v
            if x0 <= x1+1e-9 and y0 <= y1+1e-9:
                yield dict(center_range_bbox=[x0, y0, max(x0, x1), max(y0, y1)],
                           recommended_center_mm=[(x0+x1)/2, (y0+y1)/2], rotation_deg=angle,
                           max_feasible_pitch_x_mm=(available_x-w-2*gap)/nx if nx else None,
                           max_feasible_pitch_y_mm=(available_y-h-2*gap)/ny if ny else None,
                           envelope_size_mm=dict(width=u-l, height=v-b))


def _edge_slots(outline, obstacles, distance):
    x0, y0, x1, y1 = outline.bounds
    for name, axis, fixed in (("TOP", 0, y1), ("BOTTOM", 0, y0), ("LEFT", 1, x0), ("RIGHT", 1, x1)):
        lo, hi = outline.bounds[axis::2]
        line = LineString([(lo, fixed), (hi, fixed)] if axis == 0 else [(fixed, lo), (fixed, hi)])
        spans = []
        # Any gap in the outer contour is unavailable, including concave recesses.
        for piece in shp.get_parts(line.difference(outline)):
            if piece.length:
                spans.append(piece.bounds[axis::2])
        for shape, edge in obstacles:
            if edge == name or shape.distance(line) <= distance:
                a, b = shape.bounds[axis::2]
                if a < hi and b > lo:
                    spans.append((max(lo, a), min(hi, b)))
        occupied, free = [], []
        pos = lo
        for a, b in sorted(spans):
            if a > pos:
                free.append((pos, a))
            if occupied and a <= pos:
                occupied[-1] = occupied[-1][0], max(pos, b)
            else:
                occupied.append((a, b))
            pos = max(pos, b)
        if pos < hi:
            free.append((pos, hi))

        def intervals(parts):
            return [dict(start_mm=a, end_mm=b, length_mm=b-a) for a, b in parts]

        yield dict(edge=name, length_mm=hi-lo, occupied_intervals=intervals(occupied),
                   free_intervals=intervals(sorted(free, key=lambda p: p[0]-p[1])))


class SpaceMixin:
    def inspect_board(self, sections=None):
        board, contract = self.session.board, self.session.contract
        if sections is None:
            sections = ["overview", "rules", "capabilities"]
        data, unknowns = {}, []
        regions = _regions(self.session) if {"overview", "mechanical", "pours"}.intersection(sections) else []
        if {"overview", "mechanical"}.intersection(sections):
            holes = [item for item, _ in _holes(board, self.components)]
        if "overview" in sections:
            gross, usable = _outline(regions)
            if gross.is_empty:
                unknowns.append("missing_board_outline")
            data["overview"] = dict(
                board.model_dump(mode="json", include={"project_name", "project_path", "board_outline_bbox",
                                                        "active_copper_layers", "sheet_titles", "schematic_text_notes"}),
                gross_area_mm2=gross.area, cutout_area_mm2=gross.difference(usable).area,
                net_usable_area_mm2=usable.area,
                copper_layer_count=board.copper_layer_count, component_count=len(board.components),
                net_count=len(board.nets), track_count=len(board.tracks), via_count=len(board.vias),
                mounting_hole_count=len(holes), diff_pair_count=len(board.diff_pairs),
            )
        if "stackup" in sections:
            stack = board.model_dump(mode="json", include={"active_copper_layers", "layer_stack", "layer_phys_raw"})
            confirmed, stackup_missing = extract_confirmed_stackup(board, contract.confirmed_stackup)
            missing = [] if board.layer_phys_raw else ["missing_layer_phys_raw"]
            for layer in stack["layer_phys_raw"]:
                if layer["layer_role"] == "dielectric" and not layer["permittivity_raw"]:
                    missing.append(f"layer:{layer['layer_id']}:permittivity_unknown")
                missing.extend(f"layer:{layer['layer_id']}:{u}" for u in layer["unknowns"])
            if confirmed is not None:
                missing = []
            elif not missing:
                missing = list(stackup_missing)
            stackup_data = dict(stack, impedance_calculation_supported=(confirmed is not None), unknowns=missing)
            if confirmed is not None:
                stackup_data["confirmed_stackup"] = confirmed.model_dump(mode="json")
            data["stackup"] = stackup_data
            unknowns.extend(missing)
        if "rules" in sections:
            rules = resolve_effective_rules(board, contract)
            policies = [*board.layer_operation_policies, *contract.layer_policies]
            data["rules"] = dict(rules.model_dump(mode="json"),
                                 layer_operation_policies=[p.model_dump(mode="json") for p in policies])
            unknowns.extend(rules.unverified_rules)
        if "mechanical" in sections:
            fixed = {s.comp_ref for s in contract.spatial_locks if s.lock_type == "fixed"}
            edge = {s.comp_ref for s in contract.spatial_locks if s.lock_type == "board_edge"}
            data["mechanical"] = dict(
                board_outlines=[r.model_dump(mode="json") for r in regions if r.kind == "board_outline"],
                cutouts=[r.model_dump(mode="json") for r in regions if r.kind == "cutout"],
                mounting_holes=holes,
                mechanical_obstacles=[r.model_dump(mode="json") for r in regions if r.feature_role == "mechanical_obstacle"],
                locked_components=sorted(c.designator for c in self.components if c.locked or {c.id, c.designator} & fixed),
                edge_components=sorted(c.designator for c in self.components if {c.id, c.designator} & edge),
            )
        if "pours" in sections:
            data["pours"] = [_pour(r) for r in regions if r.kind == "copper_zone"]
        if "capabilities" in sections:
            data["capabilities"] = _capabilities()
        if not data or set(sections) - data.keys():
            raise ValueError("Invalid board sections")
        return self.result(data, unknowns=unknowns)

    def _escape(self, comp_refs, cursor, limit):
        board, contract = self.session.board, self.session.contract
        halos = compute_routing_halos_mm(board, contract)
        rails = dedicated_plane_nets(board, contract)
        rails.update(item.power_net for item in contract.decoupling)
        rails.update(n.name for n in board.nets if (n.net_type or "").lower() in {"power", "ground"})
        components = sorted(self.components, key=lambda c: (c.designator, c.id))
        shapes = {c.id: courtyard_world(c, c) for c in components}
        requested = set(comp_refs or [])
        unknowns = [f"unresolved_ref:{r}" for r in sorted(
            requested - {ref for c in components for ref in (c.id, c.designator)})]
        rows = []
        for c in components:
            if len(c.pads) < 2 or (comp_refs is not None and not {c.id, c.designator} & requested):
                continue
            points = [pad_center_world(p, c) for p in c.pads]
            shape = shapes[c.id]
            gaps = (shape.distance(other) for ref, other in shapes.items() if ref != c.id)
            signals = {p.net for p in c.pads if p.net and p.net not in rails
                       and not is_ground_net(p.net) and not is_power_net(p.net)}
            rows.append(dict(
                comp_id=c.id, designator=c.designator, pad_count=len(c.pads),
                min_pitch_mm=min(a.distance(b) for a, b in combinations(points, 2)),
                routing_halo_mm=halos[c.id], courtyard_perimeter_mm=shape.length,
                signal_net_count=len(signals), min_neighbor_gap_mm=min(gaps, default=None),
            ))
        return self.page(rows, cursor, limit, "components", unknowns=unknowns,
                         evidence_level="HEURISTIC_ESTIMATE", assumptions=["routing_halo_is_estimate"])

    def analyze_space(self, mode, bbox=None, comp_refs=None, grid_step_mm=1.0, cursor=None, limit=20,
                      module_id=None, clearance_mm=0.0, rows=None, cols=None, pitch_x_mm=None,
                      pitch_y_mm=None, pattern=None):
        if mode == "area_escape":
            return self._escape(comp_refs, cursor, limit)
        fitting = mode in {"fit_group", "fit_array"}
        if not fitting and mode not in {"edge_slots", "region", "free_space"}:
            raise ValueError("Invalid space mode")
        clip = _bbox(bbox) if mode == "region" or (mode != "edge_slots" and bbox is not None) else None
        board, contract = self.session.board, self.session.contract
        regions = _regions(self.session)
        if not any(r.kind == "board_outline" for r in regions):
            if not fitting or board.board_outline_bbox is None:
                raise ValueError("missing_board_outline")
            regions.append(GeometryRegion(region_id="outline_bbox", kind="board_outline",
                                          outer_ring_mm=list(box(*board.board_outline_bbox.bounds).exterior.coords)))
        gross, usable = _outline(regions, clip)
        components = sorted(self.components, key=lambda c: (c.designator, c.id))
        if fitting:
            members = _fit_members(components, contract, comp_refs, module_id)
            moving = {c.id for c in members}
            components = [c for c in components if c.id not in moving]
        holes = list(_holes(board, components))
        bodies = [(c, packing_footprint_world(c, c)) for c in components]
        exclusions = [r for r in regions if r.kind == "keepout" or r.feature_role == "mechanical_obstacle"]
        if mode != "region" and (not isfinite(grid_step_mm) or grid_step_mm <= 0):
            raise ValueError("grid_step_mm must be finite and positive")
        if mode == "edge_slots":
            locks = {s.comp_ref: s.edge or "ANY" for s in contract.spatial_locks if s.lock_type == "board_edge"}
            obstacles = []
            for c, shape in bodies:
                edge = locks.get(c.id, locks.get(c.designator))
                if edge == "ANY":
                    distances = [abs(a-b) for a, b in zip(shape.bounds, gross.bounds)]
                    edge = ("LEFT", "BOTTOM", "RIGHT", "TOP")[distances.index(min(distances))]
                obstacles.append((shape, edge))
            obstacles.extend((shape, None) for _, shape in holes)
            obstacles.extend((r.polygon, None) for r in exclusions)
            obstacles.extend((part, None) for part in shp.get_parts(gross.difference(usable)))
            return self.page(list(_edge_slots(gross, obstacles, grid_step_mm)), cursor, limit, "edges",
                             evidence_level="HEURISTIC_ESTIMATE",
                             assumptions=[f"near_edge_mm={grid_step_mm}", "absolute_bbox_edge_projections"])

        blockers = [shape for _, shape in bodies + holes]
        if fitting:
            exclusions = [r for r in exclusions if r.bound_comp_id not in moving
                          and moving.difference(r.except_comp_ids)]
            refs = {ref for c in members for ref in (c.id, c.designator)}
            for lock in contract.spatial_locks:
                if lock.lock_type == "forbid_zone" and lock.zone_bbox and lock.comp_ref in refs:
                    blockers.append(box(*lock.zone_bbox.bounds))
            for region in contract.region_constraints:
                if region.scope != "board" or "COMPONENT" not in region.prohibit_types:
                    continue
                if not any((not region.target_refs or {c.id, c.designator}.intersection(region.target_refs))
                           and not {c.id, c.designator}.intersection(region.except_refs) for c in members):
                    continue
                shape = Polygon(region.polygon_mm) if region.polygon_mm else box(*region.bbox.bounds)
                if region.mode == "keepout":
                    blockers.append(shape)
                else:
                    usable = usable.intersection(shape)
        occupied = unary_union(blockers + [r.polygon for r in exclusions])
        free = usable.difference(occupied)
        area = max(0.0, usable.area - free.area)
        data = dict(gross_area_mm2=gross.area, cutout_area_mm2=gross.difference(usable).area,
                    net_usable_area_mm2=usable.area, occupied_area_mm2=area, free_area_mm2=free.area,
                    utilization_ratio=area / usable.area if usable.area else None)
        assumption = "Planar union across layers of courtyards, silk boxes, holes and keepouts. Pours excluded."
        if fitting:
            assumptions = [assumption, "Envelope fit only. Mobility, mating and routing are unchecked."]
            rectangles, estimates = _fit_rectangles(free, grid_step_mm)
            if mode == "fit_group":
                key = "candidate_regions"
                candidates = list(_group_regions(rectangles, members, clearance_mm, data))
                assumptions.append("Rigid envelope of current poses. Internal overlaps are unchecked.")
            else:
                key = "candidate_sites"
                candidates = list(_array_sites(rectangles, members, clearance_mm, data, rows, cols,
                                               pitch_x_mm, pitch_y_mm, pattern))
                assumptions.append("Rotation applies to the whole uniform array. Pitch axes are local.")
            data.update(fits=bool(candidates), comp_refs=[c.designator for c in members])
            return self.page(candidates, cursor, limit, key, data, assumptions=assumptions + estimates,
                             evidence_level="HEURISTIC_ESTIMATE" if estimates else "EXACT_GEOMETRY")
        if mode == "free_space":
            return self.page(_rectangles(free, grid_step_mm), cursor, limit, "rectangles", data,
                             evidence_level="HEURISTIC_ESTIMATE",
                             assumptions=[f"grid_step_mm={grid_step_mm}", assumption])
        data.update(
            region_area_mm2=clip.area,
            components=[dict(comp_id=c.id, designator=c.designator, layer=c.layer, bbox=list(shape.bounds))
                        for c, shape in bodies if clip.intersects(shape)],
            keepouts=[r.model_dump(mode="json") for r in exclusions if clip.intersects(r.polygon)],
            cutouts=[r.model_dump(mode="json") for r in regions if r.kind == "cutout" and clip.intersects(r.polygon)],
            mounting_holes=[item for item, shape in holes if clip.intersects(shape)],
            pours=[_pour(r) for r in regions if r.kind == "copper_zone" and clip.intersects(r.polygon)],
        )
        return self.group_page(data, ("components", "keepouts", "cutouts", "mounting_holes", "pours"),
                               cursor, limit, assumptions=[assumption])
