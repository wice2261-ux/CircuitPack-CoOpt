"""Board interchange models. Distances are in millimeters and angles in degrees."""

from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient

from .base import BBox2D, Point2D, ProtocolModel
from .rules import LayerOperationPolicyV2, LayerPhysEntryV2, LayerSpecV2, NativeRuleInventory, SourceSnapshotV2

XY = tuple[float, float]
Ring = list[XY]
Side = Literal["TOP", "BOTTOM"]
RegionKind = Literal["board_outline", "cutout", "keepout", "copper_zone", "route_keepin"]


class PhysicalFeature(ProtocolModel):
    ownership: Literal["imported", "router_generated"] = "imported"
    feature_role: str = ""
    mutation_policy: Literal["preserve", "replaceable", "derived_rebuildable"] = "replaceable"


class FootprintOutline(ProtocolModel):
    comp_id: str
    outer: Ring
    holes: list[Ring]
    layers: list[int]


class GeometryRegion(PhysicalFeature):
    bound_comp_id: str = ""
    except_comp_ids: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)
    mutation_policy: Literal["preserve", "replaceable", "derived_rebuildable", "component_bound"] = "replaceable"
    # Source frame is immutable. Routing and audit consume a world projection.
    footprint: FootprintOutline | None = None
    ownership: Literal["imported", "router_generated", "conservative_preview"] = "imported"
    fill_validity: Literal["valid", "stale", "missing", "rebuilt"] | None = None
    input_geometry_digest: str = ""
    pour_parent_id: str = ""
    region_id: str
    kind: RegionKind
    layer_ids: list[int] = Field(default_factory=list)
    prohibit_types: list[str] = Field(default_factory=list)
    outer_ring_mm: Ring
    holes_mm: list[Ring] = Field(default_factory=list)
    bbox: BBox2D = Field(default_factory=lambda: BBox2D.from_bounds((0, 0, 0, 0)))
    exact: bool = True
    approximation_tol_mm: float = Field(default=0.02, gt=0)
    net: str = ""
    # A pour boundary is an instruction to the editor, not conductive material.
    is_filled: bool = True
    locked: bool = False

    @model_validator(mode="after")
    def normalize_polygon(self):
        polygon = orient(self.polygon)
        if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f"Invalid {self.kind} polygon {self.region_id!r}")
        self.outer_ring_mm = list(polygon.exterior.coords)
        self.holes_mm = [list(ring.coords) for ring in polygon.interiors]
        self.bbox = BBox2D.from_bounds(polygon.bounds)
        return self

    @property
    def polygon(self) -> Polygon:
        return Polygon(self.outer_ring_mm, self.holes_mm)

    def applies_to(self, layers) -> bool:
        return not self.layer_ids or 12 in self.layer_ids or bool(set(self.layer_ids).intersection(layers))

    def projected(self, pose):
        from .._geometry import footprint_to_world

        local = self.footprint
        shape = footprint_to_world(Polygon(local.outer, local.holes), pose)
        layers = [3 - n if pose.layer == "BOTTOM" and n in (1, 2) else n for n in local.layers]
        return self.model_copy(update={
            "outer_ring_mm": list(shape.exterior.coords),
            "holes_mm": [list(h.coords) for h in shape.interiors], "layer_ids": layers,
        }).normalize_polygon()


class PadV2(ProtocolModel):
    pad_number: str
    pad_id: str = ""
    net: str = ""
    rel_x_mm: float = 0.0
    rel_y_mm: float = 0.0
    width_mm: float = Field(default=0, ge=0)
    height_mm: float = Field(default=0, ge=0)
    layer_id: int = 1
    shape: str = "RECT"
    is_through_hole: bool = False
    hole_mm: float = Field(default=0, ge=0)
    angle_deg: float = 0.0
    corner_radius_mm: float = Field(default=0, ge=0)
    copper_offset_x_mm: float = 0.0
    copper_offset_y_mm: float = 0.0
    plated: bool = True
    layer_ids: list[int] = Field(default_factory=list)
    unused_inner_layers: list[int] = Field(default_factory=list)
    custom_outline_mm: Ring = Field(default_factory=list)

    hole_shape: Literal["NONE", "ROUND", "SLOT", "POLY"] = "NONE"
    hole_width_mm: float = Field(default=0, ge=0)
    hole_height_mm: float = Field(default=0, ge=0)
    hole_angle_deg: float = 0
    hole_offset_x_mm: float = 0
    hole_offset_y_mm: float = 0
    hole_outline_mm: Ring = Field(default_factory=list)
    allow_via_in_pad: bool | None = None
    solder_mask_expansion_mm: float | None = None
    pin_name: str = ""
    pin_type: str = ""
    pin_name_source: str = ""

    def _hole_pose(self, shape):
        shape = affinity.translate(shape, self.hole_offset_x_mm, self.hole_offset_y_mm)
        shape = affinity.rotate(shape, self.hole_angle_deg + self.angle_deg, origin=(0, 0))
        return affinity.translate(shape, self.rel_x_mm, self.rel_y_mm)

    def local_hole_core(self):
        """Analytic centre line and radius, before component reflection and placement."""
        if self.hole_shape == "POLY" and self.hole_outline_mm:
            return self._hole_pose(Polygon(self.hole_outline_mm)), 0.0
        w = self.hole_width_mm or self.hole_mm
        h = self.hole_height_mm if self.hole_shape == "SLOT" else w
        if not w or not h:
            return Point(), 0.0
        dx, dy = max(0, (w - h) / 2), max(0, (h - w) / 2)
        axis = LineString([(-dx, -dy), (dx, dy)]) if dx or dy else Point(0, 0)
        return self._hole_pose(axis), min(w, h) / 2

    def local_hole(self):
        axis, radius = self.local_hole_core()
        return axis.buffer(radius, quad_segs=128) if radius else axis

    def local_copper(self):
        """Copper envelope in the component's unmirrored footprint frame."""
        w, h = self.width_mm, self.height_mm
        shape = self.shape.upper()
        if self.custom_outline_mm:
            copper = Polygon(self.custom_outline_mm)
        elif not w or not h:
            copper = Point(0, 0)
        elif shape in {"ELLIPSE", "CIRCLE"}:
            copper = affinity.scale(Point(0, 0).buffer(1, quad_segs=32), w / 2, h / 2)
        elif shape in {"OVAL", "OBLONG", "CAPSULE", "ROUND"}:
            dx, dy = max(0, (w - h) / 2), max(0, (h - w) / 2)
            core = LineString([(-dx, -dy), (dx, dy)]) if dx or dy else Point(0, 0)
            copper = core.buffer(min(w, h) / 2, quad_segs=32)
        else:
            radius = min(self.corner_radius_mm, w / 2, h / 2)
            if radius:
                dx, dy = w / 2 - radius, h / 2 - radius
                if dx and dy:
                    core = box(-dx, -dy, dx, dy)
                else:
                    core = LineString([(-dx, -dy), (dx, dy)]) if dx or dy else Point(0, 0)
                copper = core.buffer(radius, quad_segs=32)
            else:
                copper = box(-w / 2, -h / 2, w / 2, h / 2)
        copper = affinity.rotate(copper, self.angle_deg, origin=(0, 0))
        return affinity.translate(copper, self.rel_x_mm + self.copper_offset_x_mm,
                                  self.rel_y_mm + self.copper_offset_y_mm)


class ComponentV2(ProtocolModel):
    id: str = Field(validation_alias=AliasChoices("id", "comp_id"))
    designator: str
    package: str = ""
    value: str = ""
    device_title: str = ""
    layer: Side = "TOP"
    layer_id: int = 1
    x_mm: float = 0.0
    y_mm: float = 0.0
    angle_deg: float = 0.0
    locked: bool = False
    group_id: str = ""
    sch_sheet: str = ""
    sch_x: float | None = None
    sch_y: float | None = None
    courtyard_polygon_mm: Ring = Field(default_factory=list)
    courtyard_bbox: BBox2D = Field(default_factory=lambda: BBox2D.from_bounds((0, 0, 0, 0)))
    courtyard_source: Literal["footprint", "pad_envelope"] = "pad_envelope"
    silkscreen_bbox: BBox2D | None = None
    # Preserve holes and disconnected footprint contours when there is more than one ring.
    courtyard_parts_mm: list[tuple[Ring, list[Ring]]] = Field(default_factory=list)
    pads: list[PadV2] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    lcsc_part: str = ""
    lcsc_part_name: str = ""
    manufacturer_part: str = ""
    manufacturer: str = ""
    description: str = ""
    symbol_title: str = ""
    sch_sheet_title: str = ""
    metadata_unknowns: list[str] = Field(default_factory=list)
    body_height_mm: float | None = Field(default=None, ge=0, exclude_if=lambda v: v is None)

    @property
    def comp_id(self) -> str:
        return self.id

    @model_validator(mode="after")
    def normalize_courtyard(self):
        if self.courtyard_parts_mm:
            polygons = [orient(Polygon(outer, holes)) for outer, holes in self.courtyard_parts_mm]
        elif self.courtyard_polygon_mm:
            polygons = [orient(Polygon(self.courtyard_polygon_mm))]
        else:
            bounds = [pad.local_copper().bounds for pad in self.pads] or [(0, 0, 0, 0)]
            x0, y0, x1, y1 = _bounds_union(bounds)
            polygons = [orient(box(x0 - 0.25, y0 - 0.25, x1 + 0.25, y1 + 0.25))]
            self.courtyard_source = "pad_envelope"
        if any(p.is_empty or not p.is_valid or p.area <= 0 for p in polygons):
            raise ValueError(f"Invalid courtyard for {self.designator!r}")
        self.courtyard_polygon_mm = list(max(polygons, key=lambda p: p.area).exterior.coords)
        self.courtyard_bbox = BBox2D.from_bounds(_bounds_union([p.bounds for p in polygons]))
        return self


def _bounds_union(bounds):
    x0, y0, x1, y1 = zip(*bounds)
    return min(x0), min(y0), max(x1), max(y1)


class TrackV2(PhysicalFeature):
    feature_role: str = "routing_track"
    id: str
    net: str
    layer_id: int
    start_x_mm: float
    start_y_mm: float
    end_x_mm: float
    end_y_mm: float
    width_mm: float = Field(gt=0)
    locked: bool = False
    arc_angle_deg: float | None = Field(default=None, gt=-360, lt=360)


class ViaV2(PhysicalFeature):
    feature_role: str = "routing_via"
    span_kind: Literal["known_through", "known_span", "unknown_span"] = "known_through"
    physical_drill_span: list[int] = Field(default_factory=list)
    conductive_span: list[int] = Field(default_factory=list)
    process_step: str = "mechanical_through"
    approved_structure_id: str = ""
    top_solder_expansion_mm: float | None = None
    bottom_solder_expansion_mm: float | None = None
    via_rule_name: str = ""
    id: str
    net: str
    x_mm: float
    y_mm: float
    drill_mm: float = Field(ge=0)
    diameter_mm: float = Field(gt=0)
    via_type: str = "NORMAL"
    locked: bool = False
    layer_ids: list[int] = Field(default_factory=list)
    unused_inner_layers: list[int] = Field(default_factory=list)


class NetV2(ProtocolModel):
    name: str
    pad_refs: list[str] = Field(default_factory=list)
    diff_pair_name: str | None = None
    is_positive_net: bool | None = None
    equal_length_group: str | None = None
    net_type: str | None = None


class DiffPairV2(ProtocolModel):
    name: str
    positive_net: str
    negative_net: str
    group_name: str | None = None


class BoardIRv2(ProtocolModel):
    layer_stack: list[LayerSpecV2] = Field(default_factory=list)
    layer_operation_policies: list[LayerOperationPolicyV2] = Field(default_factory=list)
    native_rules: NativeRuleInventory | None = None
    source_snapshot: SourceSnapshotV2 | None = None
    authorized_via_spans: list[list[int]] | None = None
    schema_version: Literal["2.0"] = "2.0"
    project_name: str = ""
    project_path: str = ""
    geometry_regions: list[GeometryRegion] = Field(default_factory=list)
    board_outline_bbox: BBox2D | None = None
    active_copper_layers: list[int] = Field(default_factory=lambda: [1, 2])
    plane_layer_nets: dict[int, str] = Field(default_factory=dict)
    default_clearance_mm: float = Field(default=0.15, ge=0)
    default_track_width_mm: float = Field(default=0.2, gt=0)
    default_via_drill_mm: float = Field(default=0.3, gt=0)
    default_via_diameter_mm: float = Field(default=0.6, gt=0)
    components: list[ComponentV2] = Field(default_factory=list)
    tracks: list[TrackV2] = Field(default_factory=list)
    vias: list[ViaV2] = Field(default_factory=list)
    nets: list[NetV2] = Field(default_factory=list)
    diff_pairs: list[DiffPairV2] = Field(default_factory=list)
    layer_phys_raw: list[LayerPhysEntryV2] = Field(default_factory=list)
    schematic_text_notes: list[dict] = Field(default_factory=list)
    sheet_titles: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def index_outline(self):
        bounds = [r.bbox.bounds for r in self.geometry_regions if r.kind == "board_outline"]
        if bounds:
            self.board_outline_bbox = BBox2D.from_bounds(_bounds_union(bounds))
        return self

    @property
    def copper_layer_count(self) -> int:
        return len(self.active_copper_layers)

    def pin_net_identity(self):
        """Stable pin-net multiset, including unnamed nets and duplicate pad numbers."""
        return sorted((c.id, c.designator, p.pad_number, p.net) for c in self.components for p in c.pads)

    def with_placed_regions(self, placement, contract=None):
        """Reproject from the footprint, even after repeated moves or side flips."""
        from ..keepouts import generate_keepouts, managed

        specs = getattr(contract, "component_keepouts", None)
        if placement is None or not (specs or any(r.footprint or managed(r) for r in self.geometry_regions)):
            return self
        poses = {c.id: c for c in self.components}
        poses.update((p.comp_id, p) for p in placement.poses)
        regions = [
            region.projected(poses[region.footprint.comp_id]) if region.footprint else region
            for region in self.geometry_regions
            if specs is None or not managed(region)
        ]
        if specs:
            regions.extend(generate_keepouts(self, regions, poses, specs))
        return self.model_copy(update={"geometry_regions": regions})
