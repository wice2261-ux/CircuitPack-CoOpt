"""Interchange models for hardware packs, selection, and installation."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from cpco.ir import BBox2D, ConstraintContract

PackMode = Literal["rigid", "elastic"]
PortRole = Literal[
    "power_in", "power_out", "ground", "diff_pair_p", "diff_pair_n",
    "bus_spi", "bus_i2c", "uart", "analog", "clock", "control", "signal",
]
PortDirection = Literal["in", "out", "bidi", "power"]


class PackPort(BaseModel):
    net: str
    role: PortRole
    direction: PortDirection = "bidi"
    connected_members: list[str] = Field(default_factory=list)
    description: str = ""


class BomItem(BaseModel):
    designator: str
    package: str = ""
    value: str = ""
    device_title: str = ""
    role: str = ""


class PackManifest(BaseModel):
    schema_version: str = "1.0"
    pack_id: str
    display_name: str
    category: str
    description: str
    source_project: str
    default_mode: PackMode = "rigid"
    members: list[str]
    core_members: list[str] = Field(default_factory=list)
    ports: list[PackPort] = Field(default_factory=list)
    internal_nets: list[str] = Field(default_factory=list)
    bom: list[BomItem] = Field(default_factory=list)
    files: dict[str, str] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class LayoutPadTemplate(BaseModel):
    pad_number: str
    pad_id: str
    net: str = ""


class LayoutComponentTemplate(BaseModel):
    designator: str
    package: str = ""
    value: str = ""
    device_title: str = ""
    footprint_uuid: str = ""
    device_uuid: str = ""
    dx_mm: float = 0.0
    dy_mm: float = 0.0
    d_angle_deg: float = 0.0
    layer: Literal["TOP", "BOTTOM"] = "TOP"
    courtyard_bbox: BBox2D | None = None
    pads: list[LayoutPadTemplate] = Field(default_factory=list)
    designator_offset_mil: tuple[float, float] | None = None


class LayoutTemplate(BaseModel):
    schema_version: str = "1.0"
    pack_id: str
    anchor_ref: str
    anchor_angle_deg: float = 0.0
    bbox_mm: BBox2D | None = None
    components: list[LayoutComponentTemplate] = Field(default_factory=list)


class ModuleCandidate(BaseModel):
    pack_id: str
    display_name: str
    category: str
    description: str
    members: list[str]
    core_members: list[str] = Field(default_factory=list)
    default_mode: PackMode = "rigid"
    ports: list[PackPort] = Field(default_factory=list)
    internal_nets: list[str] = Field(default_factory=list)
    bom: list[BomItem] = Field(default_factory=list)
    constraints: ConstraintContract = Field(default_factory=ConstraintContract)
    bbox_mm: BBox2D | None = None
    selected: bool = True


class PackSelectionItem(BaseModel):
    pack_id: str
    selected: bool = True
    mode: PackMode = "rigid"
    display_name: str | None = None
    description: str | None = None
    members: list[str] | None = None


class PackSelectionSpec(BaseModel):
    schema_version: str = "1.0"
    project_name: str = ""
    modules: list[PackSelectionItem] = Field(default_factory=list)


class InstallReport(BaseModel):
    pack_id: str
    instance_id: str
    mode: PackMode
    designator_map: dict[str, str]
    net_map: dict[str, str]
    sch_file: str
    pcb_file: str | None = None
    constraints_file: str
    inserted_sch_components: int
    inserted_pcb_components: int
    added_library_sections: int
    warnings: list[str] = Field(default_factory=list)


class ExportBundleReport(BaseModel):
    source_project: str
    output_dir: str
    exported_packs: list[dict[str, Any]]
    index_file: str
    catalog_file: str
    project_copy_dir: str | None = None
    selector_html: str | None = None
