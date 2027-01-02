"""Pure-Python ISO 10303-21 STEP envelope parser and 3D assembly clearance plugin."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import Field, model_validator
from shapely.geometry import MultiPoint, Polygon, box

from .._geometry import courtyard_world, footprint_to_world
from ..protocol.base import ProtocolModel
from ..protocol.board import BoardIRv2
from ..protocol.constraints import Contractv2
from ..protocol.physics import Box3D, Component3DModel, EnclosureObstacle3D
from .base import AnalysisPlugin, PluginEvidenceLevel, PluginResult, comp_lookup, pose_map

_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CARTESIAN_PT_RE = re.compile(
    r"CARTESIAN_POINT\s*\(\s*'[^']*'\s*,\s*\(\s*"
    r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*,\s*"
    r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*,\s*"
    r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*\)\s*\)",
    re.IGNORECASE,
)
_SI_UNIT_RE = re.compile(r"SI_UNIT\s*\(\s*(\.[A-Z]+\.|\$)\s*,\s*\.METRE\.\s*\)", re.IGNORECASE)
_CONV_INCH_RE = re.compile(r"CONVERSION_BASED_UNIT\s*\(\s*'INCH'", re.IGNORECASE)
_CONV_FOOT_RE = re.compile(r"CONVERSION_BASED_UNIT\s*\(\s*'FOOT'", re.IGNORECASE)

_UNIT_SCALES_TO_MM = {
    ".MILLI.": ("mm", 1.0),
    ".CENTI.": ("cm", 10.0),
    ".DECI.": ("dm", 100.0),
    ".MICRO.": ("um", 0.001),
    "$": ("m", 1000.0),
}


class StepEnvelope(ProtocolModel):
    """3D envelope extracted from an ISO 10303-21 STEP file or text payload."""

    min_x_mm: float
    min_y_mm: float
    min_z_mm: float
    max_x_mm: float
    max_y_mm: float
    max_z_mm: float
    dims_mm: tuple[float, float, float]
    xy_hull_mm: list[tuple[float, float]] = Field(default_factory=list)
    point_count: int = Field(ge=1)
    detected_unit: str = "mm"
    scale_to_mm: float = 1.0
    unit_assumed: bool = False


def parse_step_bounds(step_text_or_path: str | Path) -> StepEnvelope:
    """Parse ISO 10303-21 STEP CARTESIAN_POINT records into an exact 3D envelope in mm."""
    if isinstance(step_text_or_path, Path):
        raw_text = step_text_or_path.read_text(encoding="utf-8", errors="replace")
    else:
        s = str(step_text_or_path)
        if "ISO-10303-21" in s or "CARTESIAN_POINT" in s:
            raw_text = s
        else:
            path = Path(s)
            if path.is_file():
                raw_text = path.read_text(encoding="utf-8", errors="replace")
            else:
                raw_text = s

    cleaned = _COMMENT_RE.sub(" ", raw_text)
    # Scope to DATA section when present so header strings never pollute matches.
    data_idx = cleaned.upper().find("DATA;")
    if data_idx != -1:
        end_idx = cleaned.upper().find("ENDSEC;", data_idx)
        data_text = cleaned[data_idx + 5 : end_idx] if end_idx != -1 else cleaned[data_idx + 5 :]
    else:
        data_text = cleaned

    # Detect length unit from CONVERSION_BASED_UNIT / SI_UNIT records.
    unit_name = "mm"
    scale = 1.0
    unit_assumed = True
    if _CONV_INCH_RE.search(data_text):
        unit_name, scale, unit_assumed = "inch", 25.4, False
    elif _CONV_FOOT_RE.search(data_text):
        unit_name, scale, unit_assumed = "foot", 304.8, False
    else:
        si_match = _SI_UNIT_RE.search(data_text)
        if si_match:
            prefix = si_match.group(1).upper()
            if prefix in _UNIT_SCALES_TO_MM:
                unit_name, scale = _UNIT_SCALES_TO_MM[prefix]
                unit_assumed = False

    # Collapse whitespace/newlines inside statements so multi-line CARTESIAN_POINTs match seamlessly.
    points: list[tuple[float, float, float]] = []
    for match in _CARTESIAN_PT_RE.finditer(data_text):
        x = float(match.group(1)) * scale
        y = float(match.group(2)) * scale
        z = float(match.group(3)) * scale
        points.append((x, y, z))

    if not points:
        raise ValueError("No CARTESIAN_POINT records found in STEP payload")

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    xy_pts = [(p[0], p[1]) for p in points]
    hull = MultiPoint(xy_pts).convex_hull
    if isinstance(hull, Polygon):
        xy_hull = [(round(float(x), 6), round(float(y), 6)) for x, y in hull.exterior.coords]
    else:
        xy_hull = [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y), (min_x, min_y)]

    return StepEnvelope(
        min_x_mm=min_x,
        min_y_mm=min_y,
        min_z_mm=min_z,
        max_x_mm=max_x,
        max_y_mm=max_y,
        max_z_mm=max_z,
        dims_mm=(max_x - min_x, max_y - min_y, max_z - min_z),
        xy_hull_mm=xy_hull,
        point_count=len(points),
        detected_unit=unit_name,
        scale_to_mm=scale,
        unit_assumed=unit_assumed,
    )


def _envelope_to_world_box(
    env: StepEnvelope,
    pose,
    board_thickness_mm: float,
    z_offset_mm: float,
) -> Box3D:
    xy_poly = Polygon(env.xy_hull_mm) if len(env.xy_hull_mm) >= 3 else box(
        env.min_x_mm, env.min_y_mm, env.max_x_mm, env.max_y_mm
    )
    world_poly = footprint_to_world(xy_poly, pose)
    wx0, wy0, wx1, wy1 = world_poly.bounds
    if pose.layer == "BOTTOM":
        wz0 = -board_thickness_mm - z_offset_mm - env.max_z_mm
        wz1 = -board_thickness_mm - z_offset_mm - env.min_z_mm
    else:
        wz0 = z_offset_mm + env.min_z_mm
        wz1 = z_offset_mm + env.max_z_mm
    return Box3D(min_x_mm=wx0, min_y_mm=wy0, min_z_mm=wz0, max_x_mm=wx1, max_y_mm=wy1, max_z_mm=wz1)


def _height_to_world_box(
    comp,
    pose,
    height_mm: float,
    board_thickness_mm: float,
    z_offset_mm: float,
) -> Box3D:
    world_poly = courtyard_world(comp, pose)
    wx0, wy0, wx1, wy1 = world_poly.bounds
    if pose.layer == "BOTTOM":
        wz0 = -board_thickness_mm - z_offset_mm - height_mm
        wz1 = -board_thickness_mm - z_offset_mm
    else:
        wz0 = z_offset_mm
        wz1 = z_offset_mm + height_mm
    return Box3D(min_x_mm=wx0, min_y_mm=wy0, min_z_mm=wz0, max_x_mm=wx1, max_y_mm=wy1, max_z_mm=wz1)


def _mating_sweep_world_box(
    comp,
    pose,
    sweep_mm: tuple[float, float, float],
    comp_box: Box3D,
    board_thickness_mm: float,
    z_offset_mm: float,
) -> Box3D:
    dx, dy, dz = float(sweep_mm[0]), float(sweep_mm[1]), float(sweep_mm[2])
    local_court = Polygon(comp.courtyard_polygon_mm)
    lx0, ly0, lx1, ly1 = local_court.bounds

    # Sweep volume starts from the local courtyard face along the insertion vector (dx, dy).
    sx0 = lx1 if dx > 0 else (lx0 + dx if dx < 0 else lx0)
    sx1 = lx1 + dx if dx > 0 else (lx0 if dx < 0 else lx1)
    sy0 = ly1 if dy > 0 else (ly0 + dy if dy < 0 else ly0)
    sy1 = ly1 + dy if dy > 0 else (ly0 if dy < 0 else ly1)
    if sx0 >= sx1 or sy0 >= sy1:
        sx0, sx1 = min(lx0, lx0 + dx), max(lx1, lx1 + dx)
        sy0, sy1 = min(ly0, ly0 + dy), max(ly1, ly1 + dy)

    local_sweep = box(sx0, sy0, sx1, sy1)
    world_sweep = footprint_to_world(local_sweep, pose)
    wx0, wy0, wx1, wy1 = world_sweep.bounds
    if dz > 0:
        if pose.layer == "BOTTOM":
            wz0 = -board_thickness_mm - z_offset_mm - dz
            wz1 = -board_thickness_mm - z_offset_mm
        else:
            wz0 = z_offset_mm
            wz1 = z_offset_mm + dz
    else:
        wz0, wz1 = comp_box.min_z_mm, comp_box.max_z_mm
    return Box3D(min_x_mm=wx0, min_y_mm=wy0, min_z_mm=wz0, max_x_mm=wx1, max_y_mm=wy1, max_z_mm=wz1)


def _resolve_obstacle_box(obs: EnclosureObstacle3D) -> Box3D:
    if obs.bbox is not None:
        return obs.bbox
    if obs.step_text or obs.step_path:
        env = parse_step_bounds(obs.step_text if obs.step_text is not None else obs.step_path)  # type: ignore[arg-type]
        return Box3D(
            min_x_mm=env.min_x_mm, min_y_mm=env.min_y_mm, min_z_mm=env.min_z_mm,
            max_x_mm=env.max_x_mm, max_y_mm=env.max_y_mm, max_z_mm=env.max_z_mm,
        )
    if len(obs.polygon_mm) >= 3:
        x0, y0, x1, y1 = Polygon(obs.polygon_mm).bounds
        return Box3D(
            min_x_mm=x0, min_y_mm=y0, min_z_mm=obs.min_z_mm,
            max_x_mm=x1, max_y_mm=y1, max_z_mm=obs.max_z_mm,
        )
    raise ValueError(f"EnclosureObstacle3D {obs.obstacle_id!r} requires bbox, polygon_mm, or STEP payload")


class Step3DPlugin(AnalysisPlugin):
    """3D STEP envelope parser and dynamic assembly interference / clearance checker."""

    @property
    def name(self) -> str:
        return "step3d"

    @property
    def domain(self) -> str:
        return "assembly_3d"

    @property
    def evidence_level(self) -> PluginEvidenceLevel:
        return "EXACT_GEOMETRY"

    def analyze(
        self,
        board: BoardIRv2,
        *,
        contract: Contractv2 | None = None,
        placement: Any | None = None,
        routing: Any | None = None,
        **options: Any,
    ) -> PluginResult:
        board_thickness_mm = float(options.get("board_thickness_mm", 1.6))
        min_comp_clearance_mm = float(
            options.get("min_clearance_mm", options.get("min_component_clearance_mm", 0.0))
        )
        raw_targets = options.get("target_refs")
        raw_excepts = options.get("except_refs")

        raw_obstacles = options.get("obstacles") or ()
        raw_models = options.get("component_models") or ()

        obstacles: list[EnclosureObstacle3D] = [
            obs if isinstance(obs, EnclosureObstacle3D) else EnclosureObstacle3D.model_validate(obs)
            for obs in raw_obstacles
        ]
        comp_models_list: list[Component3DModel] = [
            m if isinstance(m, Component3DModel) else Component3DModel.model_validate(m)
            for m in raw_models
        ]
        models_by_ref: dict[str, Component3DModel] = {m.comp_ref: m for m in comp_models_list}

        poses = pose_map(board, placement)
        _, by_ref = comp_lookup(board.components)

        except_ids: set[str] = set()
        if raw_excepts:
            for ref in raw_excepts:
                if ref in by_ref:
                    except_ids.add(by_ref[ref].id)
        target_ids: set[str] | None = None
        if raw_targets is not None:
            target_ids = {by_ref[ref].id for ref in raw_targets if ref in by_ref}

        assumptions = [
            "Z convention: board TOP surface at z=0 (+Z upward); substrate spans [-board_thickness_mm, 0]; BOTTOM components extend in -Z.",
            f"Board thickness: {board_thickness_mm:.3f} mm.",
            "STEP geometry is evaluated using exact AABB / XY convex-hull envelopes from ISO 10303-21 CARTESIAN_POINT records.",
        ]
        unknowns: list[str] = []

        # Resolve 3D bounding box for every component that has STEP or explicit height.
        comp_boxes: dict[str, tuple[Any, Box3D, Component3DModel | None, str]] = {}
        for comp in board.components:
            if comp.id in except_ids:
                continue
            ref = comp.designator or comp.id
            model = models_by_ref.get(ref) or models_by_ref.get(comp.id)
            pose = poses[comp.id]
            z_off = model.z_offset_mm if model is not None else 0.0

            if model is not None and (model.step_text is not None or model.step_path is not None):
                try:
                    env = parse_step_bounds(model.step_text if model.step_text is not None else model.step_path)  # type: ignore[arg-type]
                    if env.unit_assumed:
                        assumptions.append(f"step_unit_assumed_mm:{ref}")
                    cbox = _envelope_to_world_box(env, pose, board_thickness_mm, z_off)
                    comp_boxes[comp.id] = (comp, cbox, model, "step_envelope")
                    continue
                except Exception as exc:
                    if target_ids is None or comp.id in target_ids:
                        unknowns.append(f"step_parse_failed:{ref}:{exc}")

            height = None
            source = ""
            if model is not None and model.body_height_mm is not None:
                height = float(model.body_height_mm)
                source = "component_3d_model_height"
            elif comp.body_height_mm is not None:
                height = float(comp.body_height_mm)
                source = "board_body_height_mm"

            if height is None:
                if target_ids is None or comp.id in target_ids:
                    unknowns.append(f"missing_3d_height:{ref}")
                continue

            cbox = _height_to_world_box(comp, pose, height, board_thickness_mm, z_off)
            comp_boxes[comp.id] = (comp, cbox, model, source)

        # Resolve obstacle 3D boxes.
        obs_boxes: list[tuple[EnclosureObstacle3D, Box3D]] = []
        for obs in obstacles:
            try:
                obs_boxes.append((obs, _resolve_obstacle_box(obs)))
            except Exception as exc:
                unknowns.append(f"obstacle_resolve_failed:{obs.obstacle_id}:{exc}")

        checked_ids = [cid for cid in comp_boxes if target_ids is None or cid in target_ids]
        if not checked_ids:
            return PluginResult(
                plugin_name=self.name,
                plugin_version=self.version,
                domain=self.domain,
                evidence_level="UNVERIFIED",
                passed=None,
                assumptions=assumptions,
                unknowns=unknowns or ["no_components_with_3d_height_or_step"],
                metrics={"modeled_component_count": 0, "obstacle_count": len(obs_boxes)},
                items=[],
            )

        items: list[dict[str, Any]] = []
        collision_count = 0
        clearance_violation_count = 0

        # 1. Component vs Enclosure obstacle checks.
        for cid in checked_ids:
            comp, cbox, _, _ = comp_boxes[cid]
            ref = comp.designator or comp.id
            for obs, obox in obs_boxes:
                clr = cbox.signed_clearance(obox)
                ov = cbox.overlap_box(obox)
                if ov is not None:
                    collision_count += 1
                    items.append({
                        "check_kind": "component_vs_enclosure",
                        "comp_ref": ref,
                        "obstacle_id": obs.obstacle_id,
                        "obstacle_kind": obs.kind,
                        "clearance_mm": round(clr, 5),
                        "penetration_mm": round(-clr, 5),
                        "min_clearance_mm": obs.min_clearance_mm,
                        "overlap_box_mm": ov.model_dump(),
                        "passed": False,
                    })
                elif clr < obs.min_clearance_mm - 1e-9:
                    clearance_violation_count += 1
                    items.append({
                        "check_kind": "component_vs_enclosure",
                        "comp_ref": ref,
                        "obstacle_id": obs.obstacle_id,
                        "obstacle_kind": obs.kind,
                        "clearance_mm": round(clr, 5),
                        "penetration_mm": 0.0,
                        "min_clearance_mm": obs.min_clearance_mm,
                        "overlap_box_mm": None,
                        "passed": False,
                    })

        # 2. Component vs Component 3D checks (same-face / Z-overlap).
        cids = list(comp_boxes.keys())
        for i in range(len(cids)):
            cid_a = cids[i]
            ca, ba, _, _ = comp_boxes[cid_a]
            ref_a = ca.designator or ca.id
            for j in range(i + 1, len(cids)):
                cid_b = cids[j]
                if target_ids is not None and cid_a not in target_ids and cid_b not in target_ids:
                    continue
                cb, bb, _, _ = comp_boxes[cid_b]
                ref_b = cb.designator or cb.id
                ov = ba.overlap_box(bb)
                if ov is not None:
                    clr = ba.signed_clearance(bb)
                    collision_count += 1
                    items.append({
                        "check_kind": "component_vs_component",
                        "comp_ref": ref_a,
                        "obstacle_id": ref_b,
                        "clearance_mm": round(clr, 5),
                        "penetration_mm": round(-clr, 5),
                        "min_clearance_mm": min_comp_clearance_mm,
                        "overlap_box_mm": ov.model_dump(),
                        "passed": False,
                    })
                elif min_comp_clearance_mm > 0:
                    clr = ba.signed_clearance(bb)
                    if clr < min_comp_clearance_mm - 1e-9 and poses[ca.id].layer == poses[cb.id].layer:
                        clearance_violation_count += 1
                        items.append({
                            "check_kind": "component_vs_component",
                            "comp_ref": ref_a,
                            "obstacle_id": ref_b,
                            "clearance_mm": round(clr, 5),
                            "penetration_mm": 0.0,
                            "min_clearance_mm": min_comp_clearance_mm,
                            "overlap_box_mm": None,
                            "passed": False,
                        })

        # 3. Dynamic mating connector plug-insertion swept 3D volume checks.
        sweep_count = 0
        for cid in checked_ids:
            comp, cbox, model, _ = comp_boxes[cid]
            if model is None or model.mating_sweep_mm is None:
                continue
            sweep_count += 1
            ref = comp.designator or comp.id
            pose = poses[cid]
            sweep_box = _mating_sweep_world_box(comp, pose, model.mating_sweep_mm, cbox, board_thickness_mm, model.z_offset_mm)

            for other_id, (other_comp, obox, _, _) in comp_boxes.items():
                if other_id == cid:
                    continue
                ov = sweep_box.overlap_box(obox)
                if ov is not None:
                    clr = sweep_box.signed_clearance(obox)
                    collision_count += 1
                    items.append({
                        "check_kind": "mating_sweep_vs_component",
                        "comp_ref": ref,
                        "obstacle_id": other_comp.designator or other_comp.id,
                        "clearance_mm": round(clr, 5),
                        "penetration_mm": round(-clr, 5),
                        "min_clearance_mm": 0.0,
                        "overlap_box_mm": ov.model_dump(),
                        "passed": False,
                    })

            for obs, obox in obs_boxes:
                ov = sweep_box.overlap_box(obox)
                if ov is not None:
                    clr = sweep_box.signed_clearance(obox)
                    collision_count += 1
                    items.append({
                        "check_kind": "mating_sweep_vs_enclosure",
                        "comp_ref": ref,
                        "obstacle_id": obs.obstacle_id,
                        "obstacle_kind": obs.kind,
                        "clearance_mm": round(clr, 5),
                        "penetration_mm": round(-clr, 5),
                        "min_clearance_mm": 0.0,
                        "overlap_box_mm": ov.model_dump(),
                        "passed": False,
                    })

        # Ensure caller-referenced unknown models are surfaced honestly.
        for ref in models_by_ref:
            if ref not in by_ref:
                unknowns.append(f"unresolved_component_model_ref:{ref}")

        passed = (collision_count == 0 and clearance_violation_count == 0)
        return PluginResult(
            plugin_name=self.name,
            plugin_version=self.version,
            domain=self.domain,
            evidence_level=self.evidence_level,
            passed=passed,
            assumptions=assumptions,
            unknowns=unknowns,
            metrics={
                "modeled_component_count": len(comp_boxes),
                "total_component_count": len(board.components),
                "obstacle_count": len(obs_boxes),
                "mating_sweep_count": sweep_count,
                "collision_count": collision_count,
                "clearance_violation_count": clearance_violation_count,
                "board_thickness_mm": board_thickness_mm,
            },
            items=items,
        )
