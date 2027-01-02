"""Board interchange models. Geometry and sizes are in millimeters."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class Point2D(BaseModel):
    x_mm: float
    y_mm: float


class BBox2D(BaseModel):
    min_x_mm: float
    min_y_mm: float
    max_x_mm: float
    max_y_mm: float


class LayerDef(BaseModel):
    layer_id: int
    name: str
    layer_type: str = "SIGNAL"
    is_copper: bool = True
    is_active: bool = True


class PadInstance(BaseModel):
    pad_number: str
    pad_id: str = ""
    net: str = ""
    rel_x_mm: float = 0.0
    rel_y_mm: float = 0.0
    width_mm: float = 0.0
    height_mm: float = 0.0
    layer_id: int = 1
    shape: str = "RECT"
    pin_name: str = ""
    pin_type: str = ""
    pin_name_source: str = ""


class ComponentInstance(BaseModel):
    id: str
    designator: str
    package: str = ""
    value: str = ""
    device_title: str = ""
    layer: Literal["TOP", "BOTTOM"] = "TOP"
    layer_id: int = 1
    x_mm: float = 0.0
    y_mm: float = 0.0
    angle_deg: float = 0.0
    locked: bool = False
    group_id: str = ""
    # Native sheet coordinates, independent of PCB millimeters.
    sch_sheet: str = ""
    sch_x: float | None = None
    sch_y: float | None = None
    courtyard_bbox: BBox2D | None = None
    pads: list[PadInstance] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    lcsc_part: str = ""
    lcsc_part_name: str = ""
    manufacturer_part: str = ""
    manufacturer: str = ""
    description: str = ""
    symbol_title: str = ""
    sch_sheet_title: str = ""
    metadata_unknowns: list[str] = Field(default_factory=list)


class TrackSegment(BaseModel):
    id: str
    net: str
    layer_id: int
    start_x_mm: float
    start_y_mm: float
    end_x_mm: float
    end_y_mm: float
    width_mm: float
    arc_angle_deg: float | None = Field(default=None, gt=-360, lt=360)
    locked: bool = False


class ViaInstance(BaseModel):
    id: str
    net: str
    x_mm: float
    y_mm: float
    drill_mm: float
    diameter_mm: float
    via_type: str = "NORMAL"
    locked: bool = False


class KeepoutZone(BaseModel):
    id: str
    name: str = ""
    layer_id: int = 12
    prohibit_types: list[str] = Field(default_factory=list)
    bbox: BBox2D | None = None
    raw_path: list[Any] = Field(default_factory=list)


class NetInfo(BaseModel):
    name: str
    pad_refs: list[str] = Field(default_factory=list)
    diff_pair_name: str | None = None
    is_positive_net: bool | None = None
    equal_length_group: str | None = None
    net_type: str | None = None


class DiffPairDef(BaseModel):
    name: str
    positive_net: str
    negative_net: str
    group_name: str | None = None


class SchematicTextNote(BaseModel):
    sheet: str = ""
    sheet_title: str = ""
    x: float
    y: float
    text: str


class SchematicSummary(BaseModel):
    sheet_count: int = 0
    component_count: int = 0
    wire_count: int = 0
    designators: list[str] = Field(default_factory=list)
    sheet_titles: dict[str, str] = Field(default_factory=dict)
    text_notes: list[SchematicTextNote] = Field(default_factory=list)


class BoardIR(BaseModel):
    project_name: str
    default_track_width_mm: float = Field(default=0.2, gt=0)
    default_clearance_mm: float = Field(default=0.15, ge=0)
    project_path: str = ""
    board_outline_bbox: BBox2D | None = None
    copper_layer_count: int = 2
    layers: list[LayerDef] = Field(default_factory=list)
    components: list[ComponentInstance] = Field(default_factory=list)
    nets: list[NetInfo] = Field(default_factory=list)
    diff_pairs: list[DiffPairDef] = Field(default_factory=list)
    tracks: list[TrackSegment] = Field(default_factory=list)
    vias: list[ViaInstance] = Field(default_factory=list)
    keepouts: list[KeepoutZone] = Field(default_factory=list)
    schematic: SchematicSummary = Field(default_factory=SchematicSummary)
