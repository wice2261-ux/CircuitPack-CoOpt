"""EasyEDA project extraction and pin-invariant, record-preserving writeback."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import cos, isclose, isfinite, sin, tau
from pathlib import Path

from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import polygonize, unary_union

from cpco.eprj3.reader import (
    _attrs, _child_attrs, _component_attrs, _components, _layer_id, _layers, _library,
    _line_points, _object, _reference, _text, load_board, resolve_project_files,
)
from cpco.eprj3.stream import RecordStream
from cpco.eprj3.writer import apply_placement_to_epcb2, apply_routing_to_epcb2
from cpco.ir import mil_to_mm, mm_to_mil
from cpco.spi import PlacementPlan, RoutingResult

from .._geometry import arc_points
from ..keepouts import bind_keepouts, write_keepouts
from ..protocol import (
    BBox2D, BoardIRv2, ComponentV2, GeometryRegion, PadV2, PlacementPlanV2,
    RoutingResultV2, TrackV2, ViaV2,
)
from ..protocol.board import FootprintOutline
from ..protocol.rules import (
    MECHANICAL_GAP_MM,
    LayerOperationPolicyV2, LayerPhysEntryV2, LayerSpecV2, NativeRuleInventory, RuleValue, SourceSnapshotV2,
    feature_fingerprint,
)
from .paths import PathPolygon, contours_to_polygons, path_contours_mm, path_to_polygons_mm, polygon_parts
from .resolve import resolve_contract_v2

__all__ = ["infer_layer_operation_policies", "load_board_v2", "path_to_polygons_mm", "resolve_contract_v2",
           "writeback_v2"]

_TOL = 0.02
_COPPER_TOL = 0.0005
_ARC_RECORDS = {"ARC", "CARC"}
_PROHIBIT_CODES = {
    1: ("TRACK", "COPPER"), 2: ("COMPONENT",), 3: ("VIA",), 4: ("COPPER",),
    5: ("TRACK",), 6: ("COPPER",), 7: ("COPPER",), 8: ("COPPER",),
}


def _pcb_records(stream):
    heads = list(stream.sections("PCB"))
    if len(heads) != 1:
        raise ValueError(f"Expected one PCB document, found {len(heads)}")
    index = heads[0].doc_index
    return index, stream.active_records(index)


def _layer_span(active_copper, start, end):
    a, b = sorted((active_copper.index(start), active_copper.index(end)))
    return active_copper[a:b + 1]


def _xy_in_mm(xy):
    return tuple(map(mil_to_mm, xy))


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _segment_points(record, tolerance):
    data = record.payload
    points = [_xy_in_mm(p) for p in _line_points(data)]
    if len(points) == 2 and record.kind in _ARC_RECORDS:
        return arc_points(*points, float(data.get("angle") or 0), tolerance)
    return points


def _shape_polygons(records):
    """Preserve closed contours and assemble separate LINE/ARC records into loops."""
    contours = []
    segments = []
    segment_exact = True
    for record in records:
        if record.kind in {"LINE", *_ARC_RECORDS}:
            points = _segment_points(record, _TOL)
            if len(points) >= 2:
                segments.append(LineString([(round(x, 8), round(y, 8)) for x, y in points]))
                segment_exact = segment_exact and record.kind == "LINE"
        else:
            contours.extend(path_contours_mm(record.payload.get("path"), _TOL))
    if segments:
        contours.extend((list(polygon.exterior.coords), segment_exact) for polygon in polygonize(segments))
    return contours_to_polygons(contours, _TOL)


def _regions(ref, kind, polygons, *, layers=(), prohibit=(), net="", is_filled=True, locked=False,
             role=None, parent_id="", input_digest=""):
    derived = role in {"derived_fill", "derived_teardrop"}
    for index, item in enumerate(polygons):
        polygon = item.polygon
        yield GeometryRegion(
            region_id=f"{ref}:{index}" if index else ref, kind=kind, layer_ids=list(layers),
            prohibit_types=list(prohibit), outer_ring_mm=list(polygon.exterior.coords),
            holes_mm=[list(hole.coords) for hole in polygon.interiors], exact=item.exact,
            approximation_tol_mm=item.approximation_tol_mm, net=net, is_filled=is_filled, locked=locked,
            ownership="imported", feature_role=role or kind,
            mutation_policy="derived_rebuildable" if derived else "preserve",
            fill_validity="valid" if role == "derived_fill" else None, pour_parent_id=parent_id,
            input_geometry_digest=input_digest,
        )


def _prohibitions(data):
    values = data.get("prohibitType") or []
    if isinstance(values, (str, int)):
        values = [values]
    return sorted({name for value in values for name in (
        _PROHIBIT_CODES.get(value, (str(value).upper(),)) if isinstance(value, int) else (value.upper(),)
    )})


def _pour_polygons(record, legacy_cache, parent):
    """Use actual, saved pour islands and stroked elements, including thermal spokes."""
    entries = record.payload.get("pourFill", [record.payload])
    # Instructions use mil, while the packed PCB pour cache uses ten-mil coordinates.
    packed = "pourFill" in record.payload
    tolerance = _COPPER_TOL / (10 if packed else 1)
    copper = []
    exact = True
    for entry in entries:
        path = entry.get("path")
        if entry.get("fill"):
            polygons = path_to_polygons_mm(path, tolerance)
            copper.extend(item.polygon for item in polygons)
            exact = exact and all(item.exact for item in polygons)
        width = mil_to_mm(entry.get("strokeWidth") or 0)
        if width > 0:
            exact = False
            copper.extend(LineString(points).buffer(width / 2, quad_segs=16)
                          for points, _ in path_contours_mm(path, tolerance) if len(points) >= 2)
    merged = unary_union(copper)
    scale = 1
    if packed and not merged.is_empty:
        # Both 3.x and 4.x write packed caches. Compare in the board frame,
        # including the origin offset, before scaling any island or stroke.
        envelope = unary_union([p.polygon for p in path_to_polygons_mm(parent.payload.get("path"))]).envelope
        if envelope.is_empty:
            scale = 10 if legacy_cache else 1
        else:
            expanded = box(*(v * 10 for v in merged.bounds))
            if (envelope.buffer(.5).covers(expanded)
                    and expanded.intersection(envelope).area > merged.envelope.intersection(envelope).area):
                scale = 10
    if scale != 1:
        merged = affinity.scale(merged, xfact=scale, yfact=scale, origin=(0, 0))
        if not merged.is_valid:
            # Scaling a union can collapse near-coincident vertices. Recompute
            # the union in final units from the original fills and strokes.
            rebuilt = unary_union([affinity.scale(part, xfact=scale, yfact=scale, origin=(0, 0))
                                   for part in copper])
            if not rebuilt.is_valid or not isclose(rebuilt.area, merged.area, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Invalid scaled pour {record.id!r}")
            merged = rebuilt
    return [PathPolygon(p, exact, _COPPER_TOL) for p in polygon_parts(merged)]


def _outline_regions(outlines):
    ordered = sorted(((r, r.polygon) for r in outlines), key=lambda entry: -entry[1].area)
    parents, depths = [], []
    for index, (_, polygon) in enumerate(ordered):
        parent = next((j for j in range(index - 1, -1, -1)
                       if ordered[j][1].area > polygon.area and ordered[j][1].covers(polygon)), None)
        parents.append(parent)
        depths.append(0 if parent is None else depths[parent] + 1)
    for index, (region, polygon) in enumerate(ordered):
        if depths[index] % 2 == 0:
            yield region
            continue
        islands = [(r, p) for j, (r, p) in enumerate(ordered) if parents[j] == index]
        shape = polygon.difference(unary_union([p for _, p in islands]))
        tolerance = max([region.approximation_tol_mm, *(r.approximation_tol_mm for r, _ in islands)])
        polygons = [PathPolygon(part, region.exact and all(r.exact for r, _ in islands), tolerance)
                    for part in polygon_parts(shape)]
        yield from _regions(region.region_id, "cutout", polygons)


_MECHANICAL = {"MULTI", "MULTILAYER", "MULTI_LAYER", "MECHANICAL", "SLOT", "HOLE", "DRILL", "NPTH",
               "CUTOUT", "BOARD_CUTOUT"}


def _obstacles(record, active, through_layers, clearance, component=None):
    data = record.payload
    layer = data.get("layerId")
    tags = {str(data.get(k, "")).upper() for k in ("regionType", "polyType", "fillType", "name")}
    through = layer in through_layers or bool(tags & _MECHANICAL)
    explicit = record.kind == "REGION" and (tags & {"PROHIBIT", "KEEPOUT"} or data.get("prohibitType"))
    if "ROUTE_KEEPIN" in tags or not (through or layer in active or explicit):
        return
    if not explicit and not through and _text(data.get("netName")):
        return
    layers = [12] if through else [layer] if layer is not None else []
    flags = _prohibitions(data) if explicit else ["TRACK", "VIA", "POUR"]
    polygons = path_to_polygons_mm(data.get("path"), _COPPER_TOL)
    if not explicit:
        # Include contour and buffer chord errors. A narrow slot may be
        # represented by an open path with a stroke rather than a closed ring.
        shapes = [item.polygon for item in polygons]
        if not shapes and data.get("width"):
            shapes = [LineString(points).buffer(mil_to_mm(data["width"]) / 2, quad_segs=32)
                      for points, _ in path_contours_mm(data.get("path"), _COPPER_TOL) if len(points) >= 2]
        gap = (clearance + 2 * _COPPER_TOL) / cos(tau / 256)
        polygons = [PathPolygon(p, False, _COPPER_TOL)
                    for p in polygon_parts(unary_union(shapes).buffer(gap, quad_segs=32))]
    ref = f"{component.id}:{record.id}" if component else record.id
    for region in _regions(ref, "keepout", polygons, layers=layers, prohibit=flags,
                           role="keepout" if explicit else "mechanical_obstacle", locked=bool(data.get("locked"))):
        if component:
            region.footprint = FootprintOutline(comp_id=component.id, outer=region.outer_ring_mm,
                                                holes=region.holes_mm, layers=region.layer_ids)
            region = region.projected(component)
        yield region


def _region_path(path):
    """Normalize REGION's R(x, top, w, h, radius, rotation) to the contour reader."""
    if path and isinstance(path[0], list):
        return [_region_path(part) for part in path]
    if path and len(path) == 7 and path[0] == "R":
        return [*path[:5], path[6], path[5]]
    return path


def _board_regions(records, outline_layers, active, legacy_cache, through_layers, clearance):
    outline_layers = {11, *outline_layers}
    outlines = []
    outline_lines = []
    pour_records = {}
    for record in records:
        data = record.payload
        layer = data.get("layerId")
        layers = [] if layer is None else [int(layer)]
        tags = {str(data.get(key, "")).upper() for key in ("polyType", "regionType", "fillType", "name")}
        kind = record.kind
        if kind in {"POLY", "POLYLINE", "BOARD", "REGION", "LINE", *_ARC_RECORDS} and tags & {"CUTOUT", "BOARD_CUTOUT"}:
            yield from _regions(record.id, "cutout", _shape_polygons([record]))
        elif kind in {"BOARD", "POLY", "POLYLINE", "LINE", *_ARC_RECORDS} and (
            kind == "BOARD" or layer in outline_layers or "BOARD_OUTLINE" in tags
        ):
            if kind in {"LINE", *_ARC_RECORDS}:
                outline_lines.append(record)
            else:
                outlines.extend(_regions(record.id, "board_outline", _shape_polygons([record])))
        elif kind == "REGION" and (tags & {"PROHIBIT", "KEEPOUT"} or data.get("prohibitType")):
            yield from _regions(record.id, "keepout", path_to_polygons_mm(_region_path(data.get("path")), _COPPER_TOL),
                                layers=layers, prohibit=_prohibitions(data), locked=bool(data.get("locked")))
        elif kind == "REGION" and "ROUTE_KEEPIN" in tags:
            yield from _regions(record.id, "route_keepin", path_to_polygons_mm(data.get("path")), layers=layers)
        elif kind in {"FILL", "REGION"} and (
            layer in through_layers or tags & _MECHANICAL or not _text(data.get("netName"))
        ):
            yield from _obstacles(record, active, through_layers, clearance)
        elif kind == "POUR" and layer in active:
            pour_records[record.id] = record
            yield from _regions(record.id, "copper_zone", path_to_polygons_mm(data.get("path")),
                                layers=layers, net=_text(data.get("netName")), is_filled=False, role="pour_intent",
                                locked=bool(data.get("locked")))
        elif kind in {"FILL", "REGION", "TEARDROP"} and layer in active:
            yield from _regions(record.id, "copper_zone", path_to_polygons_mm(data.get("path"), _COPPER_TOL),
                                role="derived_teardrop" if kind == "TEARDROP" else "fixed_copper",
                                layers=layers, net=_text(data.get("netName")), locked=bool(data.get("locked")))
    if outline_lines:
        ref = min(record.id for record in outline_lines)
        outlines.extend(_regions(ref, "board_outline", _shape_polygons(outline_lines)))
    # Board-outline primitives may encode routed internal openings as separate closed loops.
    yield from _outline_regions(outlines)
    if not pour_records:
        return
    inputs = {"COMPONENT", "PAD_NET", "RULE", "VIA", "POUR", "FILL", "REGION", "TEARDROP",
              "LINE", "BOARD", "POLY", "POLYLINE", *_ARC_RECORDS}
    input_digest = _digest(sorted((r.kind, r.id, _digest(r.payload)) for r in records if r.kind in inputs))
    for record in records:
        if record.kind != "POURED":
            continue
        key = record.keyed_id
        parent = pour_records.get(record.payload.get("targetId") or (str(key[1]) if len(key) > 1 else ""))
        if parent is not None:
            yield from _regions(f"{record.id}:fill", "copper_zone", _pour_polygons(record, legacy_cache, parent),
                                role="derived_fill", parent_id=parent.id,
                                input_digest=input_digest,
                                layers=[parent.payload["layerId"]], net=_text(parent.payload.get("netName")),
                                locked=bool(parent.payload.get("locked")))


def _silkscreen_bbox(shapes):
    """Printed body strokes only. Text placement is independent of the package."""
    geoms = []
    for record in shapes:
        data = record.payload
        if data.get("layerId") not in (3, 4) or record.kind in {"ATTR", "STRING", "TEXT"}:
            continue
        if record.kind in {"LINE", *_ARC_RECORDS}:
            contours = [(_segment_points(record, _TOL), True)]
        elif data.get("path"):
            contours = path_contours_mm(data["path"], _TOL)
        else:
            continue
        radius = max(mil_to_mm(data.get("width") or data.get("lineWidth") or 0) / 2, .02)
        for pts, _ in contours:
            if len(pts) >= 2:
                geoms.append(LineString(pts).buffer(radius))
            if record.kind == "FILL" and len(pts) >= 3:
                fill = Polygon(pts)
                if fill.is_valid:
                    geoms.append(fill)
    return BBox2D.from_bounds(unary_union(geoms).bounds) if geoms else None


def _courtyard_record(record):
    return record.payload.get("layerId") == 48 or record.payload.get("polyType") == "COURTYARD"


def _pad_shape(data):
    shape = _object(data.get("defaultPad"))
    if shape:
        return shape
    values = data.get("defaultPad")
    if isinstance(values, list) and values:
        kind, *args = values
        fields = {"POLY": ("path",), "NGON": ("diameter", "sides")}.get(kind, ("width", "height", "radius"))
        return {"padType": kind, **dict(zip(fields, args))}
    return data


def _mask_mm(value):
    return None if value in (None, -1000) else mil_to_mm(value)


def _hole_fields(data):
    hole = data.get("hole")
    if isinstance(hole, list):
        kind, *args = hole or ["NONE"]
        keys = ("path",) if kind == "POLY" else ("width", "height", "relativeAngle", "padOffsetX", "padOffsetY")
        hole = {"holeType": kind, **dict(zip(keys, args))}
    if not isinstance(hole, dict):
        hole = {"diameter": hole}
    diameter = hole.get("diameter") or data.get("holeDiameter") or 0
    width = mil_to_mm(hole.get("width") or diameter)
    height = mil_to_mm(hole.get("height") or diameter) or width
    kind = _text(hole.get("holeType")).upper()
    if kind not in {"SLOT", "POLY"}:
        kind = "ROUND" if width and height else "NONE"
    fields = dict(hole_shape=kind, hole_mm=min(width, height), hole_width_mm=width, hole_height_mm=height)
    if kind == "POLY":
        polygons = path_to_polygons_mm(hole.get("path"), _COPPER_TOL)
        if polygons:
            fields["hole_outline_mm"] = list(polygons[0].polygon.exterior.coords)
    return dict(**fields, hole_angle_deg=hole.get("relativeAngle", data.get("relativeAngle")) or 0,
                hole_offset_x_mm=mil_to_mm(hole.get("padOffsetX", data.get("padOffsetX")) or 0),
                hole_offset_y_mm=mil_to_mm(hole.get("padOffsetY", data.get("padOffsetY")) or 0))


def _pad_v2(pad, record, side):
    data = record.payload if record else {}
    shape = _pad_shape(data)
    hole = _hole_fields(data)
    pad_kind = _text(shape.get("padType"), shape.get("shape")) or pad.shape
    width = mil_to_mm(shape.get("width") or shape.get("diameter") or 0) or pad.width_mm
    height = mil_to_mm(shape.get("height") or shape.get("diameter") or 0) or pad.height_mm
    layer_ids = [int(layer) for layer in (data.get("layerIds") or [])]
    if side == "BOTTOM":
        layer_ids = [3 - layer if layer in (1, 2) else layer for layer in layer_ids]
    custom = []
    if pad_kind == "POLY" and shape.get("path"):
        polygons = path_to_polygons_mm(shape["path"], _COPPER_TOL)
        if polygons:
            custom = list(polygons[0].polygon.exterior.coords)
    elif pad_kind == "NGON" and shape.get("sides"):
        sides = int(shape["sides"])
        custom = [(width / 2 * cos(tau * k / sides), height / 2 * sin(tau * k / sides)) for k in range(sides)]
    return PadV2(
        **pad.model_dump(exclude={"shape", "width_mm", "height_mm"}), shape=pad_kind, width_mm=width,
        height_mm=height, angle_deg=data.get("padAngle") or 0, layer_ids=layer_ids, **hole,
        solder_mask_expansion_mm=_mask_mm(data.get("solderMaskExpansion",
                                                   data.get("bottomSolderExpansion" if data.get("layerId") == 2
                                                            else "topSolderExpansion"))),
        allow_via_in_pad=data.get("allowViaInPad"),
        unused_inner_layers=data.get("unusedInnerLayers") or [],
        is_through_hole=pad.layer_id in {0, 12} or len(layer_ids) > 1 or hole["hole_shape"] != "NONE",
        plated=bool(data.get("plated", True)), corner_radius_mm=mil_to_mm(shape.get("radius") or 0),
        custom_outline_mm=custom,
    )


def _board_components(stream, records, legacy, geometry, active, through_layers, clearance):
    attrs = _child_attrs(records)
    footprints = _library(stream, "FOOTPRINT")
    devices = _library(stream, "DEVICE")
    source = {r.id: r for r in records if r.kind == "COMPONENT"}
    courtyard_cache = {}
    silkscreen_cache = {}
    for comp in legacy.components:
        record = source[comp.id]
        fields = _component_attrs(record, attrs[comp.id])
        device, _ = devices.get(_reference(fields.get("Device")) or _reference(_object(fields.get("DeviceName"))),
                                ({}, []))
        footprint_id = _reference(fields.get("Footprint") or record.payload.get("footprintId")
                                  or _attrs(device.get("attributes")).get("Footprint"))
        _, shapes = footprints.get(footprint_id, ({}, []))
        for shape in shapes:
            if shape.kind in {"FILL", "REGION"}:
                geometry.extend(_obstacles(shape, active, through_layers, clearance, comp))
        if footprint_id not in courtyard_cache:
            silkscreen_cache[footprint_id] = _silkscreen_bbox(shapes)
            polygons = _shape_polygons(r for r in shapes if _courtyard_record(r))
            courtyard = unary_union([item.polygon for item in polygons])
            courtyard_cache[footprint_id] = [
                (list(p.exterior.coords), [list(ring.coords) for ring in p.interiors])
                for p in polygon_parts(courtyard)
            ]
        parts = courtyard_cache[footprint_id]
        pad_records = {r.id: r for r in shapes if r.kind == "PAD"}
        pads_by_number = defaultdict(list)
        for r in pad_records.values():
            pads_by_number[_text(r.payload.get("num"), r.payload.get("padNumber"))].append(r)
        pads = []
        for pad in comp.pads:
            matches = pads_by_number[pad.pad_number]
            pads.append(_pad_v2(pad, pad_records.get(pad.pad_id) or (matches[0] if len(matches) == 1 else None),
                                comp.layer))
        yield ComponentV2(
            **comp.model_dump(exclude={"courtyard_bbox", "pads"}), pads=pads,
            silkscreen_bbox=silkscreen_cache[footprint_id],
            courtyard_parts_mm=parts, courtyard_source="footprint" if parts else "pad_envelope",
        )


@dataclass(frozen=True)
class NativeRuleSchema:
    """Field units belong to the PCB stream format, independent of the UI's 'unit'."""

    family: str
    version: tuple[str, ...]
    radius_fields: tuple[tuple[str, str], ...]


_EPCB_32 = NativeRuleSchema("epcb2", ("3", "2"), tuple(
    (bound + field, f"via_{bound}_{quantity}_mm")
    for field, quantity in (("Radius", "diameter"), ("Inner", "drill"))
    for bound in ("min", "def", "max")
))


def _routing_defaults(safe, pair):
    """Read only the verified subset of the 3.2 and 4.1 all-layer triangular layout."""
    fields = {}
    scopes = safe.get("safeSpacing") or []
    if safe.get("isForAll") == "ALL" and len(scopes) == 1:
        scope = scopes[0]
        cells = scope.get("content") or []
        # Unlabelled primitive columns cannot distinguish customized pad/via
        # variants. Use the strictest copper contact and outline entries.
        if (scope.get("isOpen") and not scope.get("columnNames") and len(cells) == 13
                and all(isinstance(row, list) and len(row) == size
                        and all(type(v) in (int, float) and v >= 0 for v in row)
                        for size, row in zip((*range(1, 12), 11, 12), cells))):
            fields.update(native_track_mm=mil_to_mm(cells[0][0]),
                          native_contact_mm=mil_to_mm(max(max(row) for row in cells[1:7])),
                          native_edge_mm=mil_to_mm(max(cells[11][:7])))
    for key, prefix, target in (("stroWidth", "stro", "pair_width_mm"),
                                ("spacing", "spac", "pair_gap_mm")):
        scope = pair.get(key) or {}
        rows = scope.get("content") or []
        if scope.get("isOpen") and len(rows) == 1 and isinstance(rows[0], dict):
            row = rows[0]
            value = row.get(prefix + "Def")
            if (type(value) in (int, float) and value > 0
                    and row.get(prefix + "Min", 0) <= value <= row.get(prefix + "Max", value)):
                fields[target] = mil_to_mm(value)
    skew = pair.get("differPairLenTolerMax")
    if type(skew) in (int, float) and skew >= 0:
        fields["pair_skew_mm"] = mil_to_mm(skew)
    return fields


def _native_rules(records, active, edit_version):
    # Legacy unversioned records support named scalar fields only, never positional cells.
    version = tuple(edit_version.split(".")[:2])
    schema = _EPCB_32 if not edit_version or version in {_EPCB_32.version, ("4", "1")} else None
    contexts = {}
    for record in records:
        if record.kind != "RULE" or len(record.keyed_id) < 3:
            continue
        kind = record.keyed_id[1]
        if record.payload.get("ruleState", "DEFAULT") == "DEFAULT":
            contexts[kind] = record.payload.get("ruleContext", {})

    safe = contexts.get("SAFE", {})
    scopes = safe.get("safeSpacing") or []
    layouts = [(s.get("layerId"), s.get("isOpen", True), s.get("columnNames") or [],
                [len(row) if isinstance(row, list) else None for row in s.get("content") or []]) for s in scopes]
    rows = next((lengths for _, enabled, _, lengths in layouts if enabled and None not in lengths), [])
    # Partial routing bounds do not certify the rest of the SAFE matrix.
    fingerprint = _digest((_EPCB_32.family, edit_version, layouts, safe.get("isForAll"), sorted(safe)))
    fields = dict(edit_version=edit_version, safe_matrix_status="unknown_layout",
                  safe_matrix_row_lengths=rows, safe_matrix_raw=safe, safe_layout_fingerprint=fingerprint,
                  authorized_blind_spans=_via_rule_spans(records, active))
    solder = contexts.get("SOLDER", {})
    sentinels = {k: v for k, v in solder.items() if v in (None, -1000)}
    fields.update(solder_mask_sentinels=sentinels,
                  solder_mask_status="unknown_sentinel" if sentinels else "resolved" if solder else "missing")
    if schema:
        if edit_version:
            fields.update(_routing_defaults(safe, contexts.get("DIFFER_ENTAIL", {})))
        other = contexts.get("OTHER", {})
        clearance = other.get("otherClearance", other).get("holeClearance")
        if clearance is not None and clearance >= 0:
            fields["hole_to_hole_plated"] = RuleValue(
                status="disabled" if clearance == 0 else "enforced", provenance="eda_native_rule",
                value=mil_to_mm(clearance) if clearance else None)
        radius = contexts.get("RADIUS", {})
        radius = radius.get("viaSize", radius)
        for source, target in schema.radius_fields:
            value = radius.get(source)
            if value is not None and value >= 0:
                fields[target] = RuleValue(status="enforced", value=mil_to_mm(2 * value),
                                           provenance="eda_native_rule")
    return NativeRuleInventory(**fields)


def _via_rule_spans(records, active):
    spans = {}
    for record in records:
        key = record.keyed_id
        if record.kind != "RULE" or len(key) < 3 or key[1] != "BLIND":
            continue
        rules = record.payload.get("ruleContext", {}).get("blinds", {}).get("content", [])
        for rule in rules:
            layers = rule.get("layerIds") or []
            start = rule.get("startLayerId", rule.get("startLayer"))
            end = rule.get("endLayerId", rule.get("endLayer"))
            if layers:
                start, end = layers[0], layers[-1]
            if start in active and end in active:
                spans[_text(rule.get("ruleName"), rule.get("name"), key[2])] = _layer_span(active, start, end)
    return spans


def _routes(records, legacy, active, spans):
    tracks = [TrackV2(**t.model_dump(), ownership="imported", feature_role="routing_track",
                      mutation_policy="preserve" if t.locked else "replaceable") for t in legacy.tracks]
    vias = []
    via_data = {r.id: r.payload for r in records if r.kind == "VIA"}
    for via in legacy.vias:
        data = via_data[via.id]
        name = _text(data.get("ruleName"))
        layer_ids = data.get("layerIds") or spans.get(name) or []
        start, end = data.get("startLayerId"), data.get("endLayerId")
        if start in active and end in active:
            layer_ids = _layer_span(active, start, end)
        elif layer_ids and all(layer in active for layer in layer_ids):
            layer_ids = _layer_span(active, layer_ids[0], layer_ids[-1])
        unknown = (not layer_ids and bool(name or start is not None or end is not None)
                   or any(layer not in active for layer in layer_ids))
        span = active if unknown else layer_ids or active
        kind = "unknown_span" if unknown else "known_through" if span == active else "known_span"
        role = "routing_via" if via.net else "mounting_hole" if via.drill_mm >= 1 else "unknown_unnetted"
        vias.append(ViaV2(
            **via.model_dump(), layer_ids=layer_ids, unused_inner_layers=data.get("unusedInnerLayers") or [],
            ownership="imported", feature_role=role,
            mutation_policy="preserve" if via.locked or not via.net or unknown else "replaceable",
            span_kind=kind, physical_drill_span=span, conductive_span=[] if unknown else span,
            process_step="mechanical_through" if kind == "known_through" else "unknown" if unknown else "blind_buried",
            via_rule_name=name, top_solder_expansion_mm=_mask_mm(data.get("topSolderExpansion")),
            bottom_solder_expansion_mm=_mask_mm(data.get("bottomSolderExpansion")),
        ))
    track_ids = {track.id for track in tracks}
    for record in records:
        data = record.payload
        layer = data.get("layerId")
        # cpco does not classify INNER_PLANE as copper. Keep its imported tracks too.
        arc = record.kind in _ARC_RECORDS
        if (arc or record.kind == "LINE") and record.id not in track_ids and layer in active:
            (x0, y0), (x1, y1) = [_xy_in_mm(p) for p in _line_points(data)]
            tracks.append(TrackV2(id=record.id, net=_text(data.get("netName")), layer_id=layer,
                                  start_x_mm=x0, start_y_mm=y0, end_x_mm=x1, end_y_mm=y1,
                                  width_mm=mil_to_mm(data["width"]), locked=bool(data.get("locked")),
                                  arc_angle_deg=(data.get("angle") or 0) if arc else None, ownership="imported",
                                  feature_role="routing_track",
                                  mutation_policy="preserve" if data.get("locked") else "replaceable"))
    return tracks, vias


def _snapshot(active, tracks, vias, geometry, native):
    counts = Counter(t.layer_id for t in tracks)
    nets = defaultdict(set)
    for track in tracks:
        if track.net:
            nets[track.layer_id].add(track.net)
    protected = {}
    for item in (*tracks, *vias, *geometry):
        if item.mutation_policy == "preserve":
            ref = item.region_id if isinstance(item, GeometryRegion) else item.id
            if ref in protected:
                raise ValueError(f"Duplicate protected PCB identity {ref!r}")
            protected[ref] = feature_fingerprint(item)
    return SourceSnapshotV2(
        source_layer_track_counts={layer: counts[layer] for layer in active},
        source_layer_non_pour_nets={layer: sorted(nets[layer]) for layer in active},
        preserved_feature_ids=sorted(protected), preserved_feature_fingerprints=protected,
        native_rules=native.model_copy(deep=True),
    )


def infer_layer_operation_policies(layer_stack, snapshot=None, *, explicit_only=False):
    """Keep drill permission independent from track permission on every copper layer."""
    counts = snapshot.source_layer_track_counts if snapshot else {}
    has_tracks = any(counts.values())
    reference_reserved = False
    policies = []
    for spec in layer_stack:
        layer = spec.layer_id
        route, cost, preferred, provenance = "allow", 1.0, [], "native_layer_type"
        if spec.native_layer_type in {"INNER_PLANE", "PLANE"}:
            route = "forbid"
        elif spec.side == "INNER" and spec.native_layer_type == "SIGNAL" and spec.pour_nets and not explicit_only:
            if has_tracks:
                route = "allow" if counts.get(layer) else "forbid"
                preferred = snapshot.source_layer_non_pour_nets.get(layer, [])
                provenance = "source_pcb_evidence"
            elif not reference_reserved:
                # Physical stack order runs from top to bottom. Reserve only
                # the nearest poured signal layer for the return path.
                reference_reserved = True
                route, cost, provenance = "prefer_avoid", 3.0, "inferred_reference_preferred"
        policies.append(LayerOperationPolicyV2(
            layer_id=layer, route_track=route, drill_through="allow", preferred_nets=preferred,
            overflow_cost_multiplier=cost, provenance=provenance,
        ))
    return policies


def _physical_role(layer_id, label, material, between_copper, is_copper):
    if is_copper:
        return "copper"
    label = label.upper().replace("_", "").replace(" ", "").replace("-", "")
    if layer_id in (5, 6) or "SOLDERMASK" in label:
        return "solder_mask"
    if layer_id in (3, 4) or "SILK" in label:
        return "silkscreen"
    if layer_id in (7, 8) or "PASTE" in label:
        return "paste"
    substrate = label + " " + material.upper().replace("-", "")
    if layer_id >= 300 or between_copper or any(
        token in substrate for token in ("DIELECTRIC", "SUBSTRATE", "CORE", "PREPREG", "FR4")
    ):
        return "dielectric"
    return "other"


def _physical_number(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value):
        return float(value)
    return None


def _layer_phys(records, layers, active) -> list[LayerPhysEntryV2]:
    """Retain native zeroes as evidence, without treating them as measured properties."""
    definitions = {layer.layer_id: layer for layer in layers}
    copper = set(active) | {layer.layer_id for layer in layers
                            if layer.is_copper or layer.layer_type.upper() == "INNER_PLANE"}
    physical = []
    copper_z = []
    for record in records:
        if record.kind != "LAYER_PHYS" or (layer_id := _layer_id(record)) is None:
            continue
        z = _physical_number(record.payload.get("zIndex"))
        z_index = int(z) if z is not None and z.is_integer() else None
        if layer_id in copper and z_index is not None:
            copper_z.append(z_index)
        physical.append((layer_id, z_index, record.payload))

    first_z, last_z = min(copper_z, default=0), max(copper_z, default=0)
    entries = []
    for layer_id, z_index, data in physical:
        layer = definitions.get(layer_id)
        name = layer.name if layer else ""
        label = f"{layer.layer_type} {name}" if layer else ""
        material = _text(data.get("material")).strip()
        between = z_index is not None and first_z < z_index < last_z
        role = _physical_role(layer_id, label, material, between, layer_id in copper)
        thickness = _physical_number(data.get("thickness"))
        permittivity = _physical_number(data.get("permittivity"))
        has_thickness = thickness is not None and thickness > 0
        unknowns = []
        if not has_thickness:
            unknowns.append("thickness_missing_or_zero")
        if role in ("copper", "dielectric") and not material:
            unknowns.append("material_missing")
        confidence = "unverified"
        if role == "dielectric":
            if permittivity is None or permittivity <= 0:
                unknowns.append("permittivity_missing_or_zero")
            if unknowns:
                unknowns.append("impedance_unverified")
            if has_thickness and material:
                confidence = "raw_partial" if unknowns else "confirmed"
        elif role == "copper":
            if has_thickness and material:
                confidence = "confirmed"
            elif has_thickness or material:
                confidence = "raw_partial"
        elif role != "other" and has_thickness:
            confidence = "raw_partial"
        entries.append(LayerPhysEntryV2(
            layer_id=layer_id, z_index=z_index, layer_role=role, layer_name=name, material=material,
            thickness_raw=thickness, thickness_unit="mil" if has_thickness else "unknown",
            thickness_mm=round(mil_to_mm(thickness), 6) if has_thickness else None,
            permittivity_raw=permittivity, loss_tangent_raw=_physical_number(data.get("lossTangent")),
            confidence=confidence, unknowns=unknowns,
        ))
    return sorted(entries, key=lambda entry: (entry.z_index is None, entry.z_index, entry.layer_id))


def load_board_v2(path: str | Path) -> BoardIRv2:
    """Read project metadata through cpco and reconstruct exact PCB geometry from its stream."""
    path = Path(path)
    pcb_path = resolve_project_files(path)["pcb_path"] if path.suffix.lower() == ".eprj3" else path
    legacy = load_board(path)
    stream = RecordStream.load(pcb_path)
    _, records = _pcb_records(stream)
    layers, outline_layers, copper = _layers(records)
    layer_types = {layer.layer_id: layer.layer_type.upper() for layer in layers}
    physical = _layer_phys(records, layers, copper)
    physical_order = {entry.layer_id: entry.z_index for entry in physical if entry.z_index is not None}
    for r in records:
        if r.kind == "LAYER" and layer_types.get(layer := _layer_id(r)) == "INNER_PLANE":
            if r.payload.get("use", not physical_order or layer in physical_order):
                copper.add(layer)
    inner = sorted(copper - {1, 2}, key=lambda layer: (physical_order.get(layer, layer), layer))
    active = [layer for layer in [1, *inner, 2] if not copper or layer in copper]
    version = str(next(stream.sections("PCB")).payload.get("editVersion") or "")
    major = version.partition(".")[0]
    legacy_cache = not major.isdigit() or int(major) < 4
    native = _native_rules(records, active, version)
    through_layers = {0, 12, 14, *(layer for layer, kind in layer_types.items() if kind in _MECHANICAL)}
    clearance = MECHANICAL_GAP_MM
    geometry = list(_board_regions(records, outline_layers, active, legacy_cache, through_layers, clearance))
    components = list(_board_components(stream, records, legacy, geometry, active, through_layers, clearance))
    bind_keepouts(geometry, components, records)
    tracks, vias = _routes(records, legacy, active, native.authorized_blind_spans)
    snapshot = _snapshot(active, tracks, vias, geometry, native)
    plane_nets = defaultdict(set)
    pour_nets = defaultdict(set)
    for record in records:
        data = record.payload
        if record.kind == "POUR" and data.get("layerId") in active:
            pour_nets[data["layerId"]].add(_text(data.get("netName")))
        if record.kind in {"POUR", "FILL", "LAYER"} and data.get("layerId") in inner and data.get("netName"):
            plane_nets[data["layerId"]].add(_text(data["netName"]))
    stack_fields = {
        entry.layer_id: dict(material=entry.material, thickness_raw=entry.thickness_raw,
                             thickness_unit=entry.thickness_unit, thickness_mm=entry.thickness_mm,
                             permittivity_raw=entry.permittivity_raw, stackup_confidence=entry.confidence)
        for entry in physical if entry.layer_role == "copper"
    }
    stack = [LayerSpecV2(
        layer_id=layer, z_index=physical_order.get(layer, idx), native_layer_type=layer_types.get(layer, "SIGNAL"),
        side={1: "OUTER_TOP", 2: "OUTER_BOTTOM"}.get(layer, "INNER"), pour_nets=sorted(pour_nets[layer]),
        **stack_fields.get(layer, {}),
    ) for idx, layer in enumerate(active)]
    defaults = {}
    for quantity in ("diameter", "drill"):
        default = BoardIRv2.model_fields[f"default_via_{quantity}_mm"].default
        minimum, nominal, maximum = (getattr(native, f"via_{key}_{quantity}_mm").value
                                     for key in ("min", "def", "max"))
        if nominal and ((minimum is not None and default < minimum) or
                        (maximum is not None and default > maximum)):
            defaults[f"default_via_{quantity}_mm"] = nominal
    return BoardIRv2(
        **defaults,
        project_name=legacy.project_name, project_path=legacy.project_path,
        geometry_regions=geometry, active_copper_layers=active,
        native_rules=native, source_snapshot=snapshot, layer_stack=stack,
        layer_phys_raw=physical, sheet_titles=legacy.schematic.sheet_titles,
        schematic_text_notes=[note.model_dump() for note in legacy.schematic.text_notes],
        layer_operation_policies=infer_layer_operation_policies(stack, snapshot),
        authorized_via_spans=[active, *native.authorized_blind_spans.values()],
        plane_layer_nets={layer: next(iter(nets)) for layer, nets in plane_nets.items() if len(nets) == 1},
        components=components, tracks=tracks, vias=vias,
        nets=[net.model_dump() for net in legacy.nets], diff_pairs=[pair.model_dump() for pair in legacy.diff_pairs],
    )


def _pin_map(stream, records):
    pins = sorted((comp.id, comp.designator, pad.pad_number, pad.net)
                  for comp in _components(stream, records) for pad in comp.pads)
    nets = sorted((record.id, _text(record.payload.get("padNet"))) for record in records if record.kind == "PAD_NET")
    return pins, nets


def _apply_routes(stream, index, records, board, routing, replace_unlocked, moved_components):
    before = {item.id: item for item in [*board.tracks, *board.vias]}
    requested = [*routing.tracks, *routing.vias]
    ids = {item.id for item in requested}
    by_id = {r.id: r for r in records if r.id}
    if "" in ids or len(ids) != len(requested):
        raise ValueError("Route IDs must be nonempty and unique")
    changed_tracks, changed_vias = [], []
    via_fields = []
    retired = set()
    changed_ids = set()
    spans = board.native_rules.authorized_blind_spans
    for item in requested:
        existing = before.get(item.id)
        if existing is not None and item.model_copy(update={"mutation_policy": existing.mutation_policy}) == existing:
            continue
        if existing is not None and (existing.locked or existing.mutation_policy == "preserve"):
            raise ValueError(f"Cannot change locked or protected copper {item.id!r}")
        if existing is not None and (isinstance(existing, ViaV2) != isinstance(item, ViaV2)
                                     or isinstance(item, TrackV2) and isinstance(existing, TrackV2)
                                     and bool(existing.arc_angle_deg) != bool(item.arc_angle_deg)):
            # A cleared reroute can reuse a generated ID for a different
            # primitive. Retire all revisions of the old kind before insertion.
            if not replace_unlocked or item.ownership != "router_generated":
                raise ValueError(f"Route {item.id!r} collides with a different PCB primitive")
            kinds = {"VIA"} if isinstance(existing, ViaV2) else {"LINE", *_ARC_RECORDS}
            retired.update((kind, item.id) for kind in kinds)
            by_id.pop(item.id, None)
            existing = None
        changed_ids.add(item.id)
        if isinstance(item, TrackV2):
            if item.layer_id not in board.active_copper_layers:
                raise ValueError(f"Track {item.id!r} must use an active copper layer")
            changed_tracks.append(item.model_dump())
        else:
            if item.span_kind == "unknown_span" or item.approved_structure_id:
                raise ValueError(f"Via {item.id!r} has no verified process representation")
            changed_vias.append(item.model_dump())
            extra = {"unusedInnerLayers": item.unused_inner_layers}
            active = board.active_copper_layers
            span = item.layer_ids or active
            # An old client may modify layer_ids alone on a copied original. Honor
            # that edit, but reject unrepresentable new drill/land combinations.
            for field in ("physical_drill_span", "conductive_span"):
                supplied = getattr(item, field)
                if supplied and (existing is None or supplied != getattr(existing, field)):
                    if supplied != span:
                        raise ValueError(f"Via {item.id!r} has a conflicting {field}")
            if item.layer_ids != (existing.layer_ids if existing is not None else []) or item.via_rule_name:
                if not span or any(layer not in active for layer in span) or span != _layer_span(active, span[0], span[-1]):
                    raise ValueError(f"Via {item.id!r} requires a continuous active-layer span")
                source = by_id[item.id].payload if existing is not None else {}
                name = next((name for name, layers in spans.items() if layers == span), "")
                if item.via_rule_name:
                    if spans.get(item.via_rule_name) != span:
                        raise ValueError(f"Via {item.id!r} has a mismatched blind/buried via rule")
                    name = item.via_rule_name
                if "layerIds" in source:
                    extra["layerIds"] = item.layer_ids
                if "startLayerId" in source or "endLayerId" in source:
                    extra.update(startLayerId=span[0], endLayerId=span[-1])
                if span != active and not name and len(extra) == 1:
                    raise ValueError(f"Via {item.id!r} requires a matching blind/buried via rule")
                extra["ruleName"] = name
            for side in ("top", "bottom"):
                field = f"{side}_solder_expansion_mm"
                value = getattr(item, field)
                if value != getattr(existing, field, None):
                    extra[side + "SolderExpansion"] = None if value is None else mm_to_mil(value)
            via_fields.append((item.id, extra))
    if retired:
        stream.records[:] = [
            r for r in stream.records if r.doc_index != index or (r.kind, r.id) not in retired
        ]
    apply_routing_to_epcb2(stream, RoutingResult(tracks=changed_tracks, vias=changed_vias, engine_name=routing.engine_name))
    if via_fields:
        edited = {r.id: r for r in stream.active_records(index) if r.kind == "VIA"}
        for ref, fields in via_fields:
            edited[ref].update_payload(**fields)
    removed = {ref for ref, item in before.items() if replace_unlocked and ref not in ids
               and not item.locked and item.mutation_policy != "preserve"}
    remove_keys = {
        (r.kind, r.id) for r in records if r.kind in {"LINE", "VIA", *_ARC_RECORDS} and r.id in removed
    }
    affected = removed | changed_ids | moved_components
    for record in records:
        if record.kind == "TEARDROP" and not record.payload.get("locked"):
            refs = [str(ref) for ref in (record.payload.get("refs") or [])]
            if affected.intersection(refs):
                remove_keys.add((record.kind, record.id))
    if remove_keys:
        stream.records[:] = [
            r for r in stream.records if r.doc_index != index or (r.kind, r.id) not in remove_keys
        ]
    return bool(affected)


def writeback_v2(pcb_path, placement: PlacementPlanV2, routing: RoutingResultV2, output_path, *,
                 replace_unlocked=True, clear_unlocked_fills=False, enable_teardrops=True, contract=None,
                 enable_stitch_vias=False, enable_crystal_guard=False):
    """Apply poses and copper atomically after checking the serialized pin-net identity."""
    pcb_path, output_path = Path(pcb_path), Path(output_path)
    if pcb_path.suffix.lower() != ".epcb2":
        raise ValueError("writeback_v2 expects a standalone .epcb2 PCB stream")
    stream = RecordStream.load(pcb_path)
    index, records = _pcb_records(stream)
    baseline = _pin_map(stream, records)
    board = load_board_v2(pcb_path)
    components = {comp.id: comp for comp in board.components}
    moved_components = set()
    for pose in placement.poses:
        comp = components.get(pose.comp_id)
        if comp is None or (pose.designator and pose.designator != comp.designator):
            raise ValueError(f"Invalid placement component identity {pose.comp_id!r}")
        changed = (pose.layer != comp.layer or not isclose(pose.x_mm, comp.x_mm, abs_tol=1e-9, rel_tol=0)
                   or not isclose(pose.y_mm, comp.y_mm, abs_tol=1e-9, rel_tol=0)
                   or abs((pose.angle_deg - comp.angle_deg + 180) % 360 - 180) > 1e-9)
        if changed:
            if comp.locked:
                raise ValueError(f"Cannot move locked component {comp.designator!r}")
            moved_components.update(comp.id + pad.pad_id for pad in comp.pads if pad.pad_id)
            moved_components.add(comp.id)
    apply_placement_to_epcb2(stream, PlacementPlan.model_validate(placement.model_dump()))
    changed = _apply_routes(stream, index, records, board, routing, replace_unlocked, moved_components)
    changed |= write_keepouts(stream, index, records, board, placement, contract, moved_components)

    def clear_fills():
        # A lock protects the pour boundary, never the validity of a computed island.
        # Drop every revision so a superseded cache cannot become active again.
        remove = {(r.kind, r.id) for r in records if r.kind == "POURED"}
        stream.records[:] = [r for r in stream.records if r.doc_index != index or (r.kind, r.id) not in remove]

    stale = {(r.kind, r.id) for r in stream.active_records(index)
             if r.kind in {"VIA", "LINE"} and r.id.startswith(("cpco_sv_", "cpco_cg_"))
             and not r.payload.get("locked")}
    if clear_unlocked_fills or changed or stale:
        clear_fills()
    if stale:
        stream.records[:] = [r for r in stream.records if r.doc_index != index or (r.kind, r.id) not in stale]

    # Work on a private inventory so later passes see every surviving obstacle
    # and newly generated primitive, without changing the solver's result.
    if enable_crystal_guard or enable_stitch_vias or stale or (contract and getattr(contract, "intents", None)):
        from .stitching import insert_crystal_guards, insert_p1_via_patterns, insert_stitching_vias

        retained = stream.active_records(index)
        active = {r.id for r in retained}
        requested = any(i.id in active for i in (*routing.tracks, *routing.vias))
        routing = routing.model_copy(update={
            field: list({i.id: i for i in (*getattr(board, field), *getattr(routing, field))
                         if i.id in active}.values()) for field in ("tracks", "vias")
        })
        # The solver invalidates all derived copper on a route change. Native
        # tapers that actually survive writeback still need clearance.
        tapers = {r.id for r in retained if r.kind == "TEARDROP"
                  and (r.payload.get("locked") or not r.id.startswith("cpco_td_"))}
        regions = []
        for region in board.geometry_regions:
            if region.feature_role == "derived_teardrop":
                if region.region_id not in tapers and region.region_id.rpartition(":")[0] not in tapers:
                    continue
                region = region.model_copy(update={"feature_role": "fixed_copper"})
            regions.append(region)
        board = board.model_copy(update={"geometry_regions": regions})
        added = 0
        if requested and enable_crystal_guard:
            added += insert_crystal_guards(stream, index, board, placement, routing, contract)
        if requested and enable_stitch_vias:
            added += insert_stitching_vias(stream, index, board, placement, routing, contract)
        if requested and contract and getattr(contract, "intents", None):
            added += insert_p1_via_patterns(stream, index, board, placement, routing, contract)
        if added and not (clear_unlocked_fills or changed or stale):
            clear_fills()
    stream.records[:] = [r for r in stream.records if not (
        r.doc_index == index and r.kind == "TEARDROP" and r.id.startswith("cpco_td_")
        and not r.payload.get("locked"))]
    if enable_teardrops and routing.tracks:
        from .teardrops import insert_teardrops
        insert_teardrops(stream, index, board.with_placed_regions(placement, contract), placement, routing, contract)
    written = RecordStream.parse(stream.to_bytes().decode("utf-8"))
    _, actual = _pcb_records(written)
    if _pin_map(written, actual) != baseline:
        raise ValueError("PCB writeback changed schematic pin-net identity")
    written.save(output_path)
    return output_path
