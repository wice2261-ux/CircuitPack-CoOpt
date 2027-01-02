"""Pure protocol data models shared by intents, constraints, and physics plugins.

Keeping these models in ``coopt_v2.protocol.physics`` avoids circular imports
between ``coopt_v2.protocol`` and ``coopt_v2.plugins``.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from .base import ProtocolModel


class ConfirmedLayerDielectric(ProtocolModel):
    """Confirmed dielectric stackup parameters referenced by a copper layer."""

    layer_id: int
    reference_layer_id: int
    topology: Literal["microstrip", "stripline"]
    dielectric_thickness_mm: float = Field(gt=0)
    dielectric_thickness_upper_mm: float | None = Field(default=None, gt=0)
    copper_thickness_mm: float = Field(default=0.035, gt=0)
    er: float = Field(gt=1.0)
    loss_tangent: float | None = Field(default=None, ge=0)
    solder_mask_er: float | None = Field(default=None, gt=1.0)
    solder_mask_thickness_mm: float | None = Field(default=None, ge=0)


class ConfirmedStackupSpec(ProtocolModel):
    """Explicitly confirmed PCB stackup enabling model-based impedance calculations."""

    stackup_name: str = ""
    board_thickness_mm: float = Field(default=1.6, gt=0)
    layers: list[ConfirmedLayerDielectric] = Field(default_factory=list)
    source: str = "user_confirmed"
    confidence: Literal["confirmed"] = "confirmed"

    @model_validator(mode="after")
    def check_layers_non_empty(self):
        if not self.layers:
            raise ValueError("ConfirmedStackupSpec requires at least one layer dielectric entry")
        return self

    def for_layer(self, layer_id: int) -> ConfirmedLayerDielectric | None:
        for entry in self.layers:
            if entry.layer_id == layer_id:
                return entry
        return None


class Box3D(ProtocolModel):
    """Axis-aligned 3D bounding box in board coordinates (mm)."""

    min_x_mm: float
    min_y_mm: float
    min_z_mm: float
    max_x_mm: float
    max_y_mm: float
    max_z_mm: float

    @model_validator(mode="after")
    def check_ordered(self):
        if self.min_x_mm > self.max_x_mm or self.min_y_mm > self.max_y_mm or self.min_z_mm > self.max_z_mm:
            raise ValueError("Box3D requires min <= max on every axis")
        return self

    def overlap_box(self, other: "Box3D") -> "Box3D | None":
        ix0 = max(self.min_x_mm, other.min_x_mm)
        iy0 = max(self.min_y_mm, other.min_y_mm)
        iz0 = max(self.min_z_mm, other.min_z_mm)
        ix1 = min(self.max_x_mm, other.max_x_mm)
        iy1 = min(self.max_y_mm, other.max_y_mm)
        iz1 = min(self.max_z_mm, other.max_z_mm)
        if ix1 <= ix0 + 1e-9 or iy1 <= iy0 + 1e-9 or iz1 <= iz0 + 1e-9:
            return None
        return Box3D(
            min_x_mm=ix0, min_y_mm=iy0, min_z_mm=iz0,
            max_x_mm=ix1, max_y_mm=iy1, max_z_mm=iz1,
        )

    def signed_clearance(self, other: "Box3D") -> float:
        """Return >0 Euclidean separation when disjoint, or <0 penetration depth when overlapping."""
        dx = max(0.0, other.min_x_mm - self.max_x_mm, self.min_x_mm - other.max_x_mm)
        dy = max(0.0, other.min_y_mm - self.max_y_mm, self.min_y_mm - other.max_y_mm)
        dz = max(0.0, other.min_z_mm - self.max_z_mm, self.min_z_mm - other.max_z_mm)
        if dx > 0 or dy > 0 or dz > 0:
            return math.sqrt(dx * dx + dy * dy + dz * dz)
        ox = min(self.max_x_mm, other.max_x_mm) - max(self.min_x_mm, other.min_x_mm)
        oy = min(self.max_y_mm, other.max_y_mm) - max(self.min_y_mm, other.min_y_mm)
        oz = min(self.max_z_mm, other.max_z_mm) - max(self.min_z_mm, other.min_z_mm)
        return -min(ox, oy, oz)


class EnclosureObstacle3D(ProtocolModel):
    """3D enclosure/mechanical obstacle volume in board coordinates."""

    obstacle_id: str
    bbox: Box3D | None = None
    polygon_mm: list[tuple[float, float]] = Field(default_factory=list)
    min_z_mm: float = 0.0
    max_z_mm: float = 10.0
    step_path: str | None = None
    step_text: str | None = None
    min_clearance_mm: float = Field(default=0.5, ge=0)
    kind: Literal["wall", "roof", "rib", "battery", "shield_can", "mating_plug", "keepout"] = "wall"


class Component3DModel(ProtocolModel):
    """Optional 3D STEP/height override and dynamic mating sweep for a component."""

    comp_ref: str
    step_path: str | None = None
    step_text: str | None = None
    body_height_mm: float | None = Field(default=None, ge=0)
    z_offset_mm: float = 0.0
    mating_sweep_mm: tuple[float, float, float] | None = None
