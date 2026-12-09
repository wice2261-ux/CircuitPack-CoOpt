"""Deterministic AABB placement with rigid module translation."""

from dataclasses import dataclass
from itertools import combinations
from math import hypot, inf

from cpco.ir import BBox2D
from cpco.spi.engine import IdentityPlacementEngine, PlacementEngine
from cpco.spi.models import PlacementPlan, PlacementRequest

from .geometry import (
    XY,
    bbox_contains,
    bbox_escape_vectors,
    bbox_intersects,
    component_forbidden_bboxes,
    component_world_bbox,
    decoupling_distance_mm,
    decoupling_pad_offset_mm,
)

_BOARD_MARGIN = 0.5


@dataclass
class _RigidGroup:
    anchor: str
    offsets: dict[str, tuple[float, float, float]]
    fallback: set[str]
    tolerance: float


def _translated(box: BBox2D, dx: float, dy: float) -> BBox2D:
    return BBox2D(
        min_x_mm=box.min_x_mm + dx, min_y_mm=box.min_y_mm + dy,
        max_x_mm=box.max_x_mm + dx, max_y_mm=box.max_y_mm + dy,
    )


def _bounded(delta: float, lower: float, upper: float) -> float:
    return min(max(delta, lower), upper) if lower <= upper else (lower + upper) / 2


class _Placement:
    def __init__(
        self, request: PlacementRequest, plan: PlacementPlan, *, congestion_push_scale: float,
        overlap_padding_mm: float, pad_pull_fraction: float | None, allow_rigid_member_rotation: bool,
    ):
        self.request = request
        self.congestion_push_scale = congestion_push_scale
        self.overlap_padding_mm = overlap_padding_mm
        self.pad_pull_fraction = pad_pull_fraction
        self.allow_rigid_member_rotation = allow_rigid_member_rotation
        self.outline = request.board.board_outline_bbox
        self.parts = {comp.id: comp for comp in request.board.components}
        self.poses = {pose.comp_id: pose for pose in plan.poses}
        self.ids = {part.designator: ref for ref, part in self.parts.items()}
        self.ids.update({ref: ref for ref in self.parts})
        self.fixed = {ref for ref, part in self.parts.items() if part.locked}
        self.fixed.update(
            self.ids[lock.comp_ref] for lock in request.contract.spatial_locks
            if lock.lock_type == "fixed" and lock.comp_ref in self.ids
        )
        policy = request.contract.layer_policy
        for ref, pose in self.poses.items():
            if ref not in self.fixed:
                default_layer = "TOP" if policy.policy == "top_only" else pose.layer
                pose.layer = policy.locked_layers.get(pose.designator, policy.locked_layers.get(ref, default_layer))
        self.groups: dict[str, _RigidGroup] = {}
        self.elastic: list[list[str]] = []
        self.core = {
            self.ids[ref] for group in request.contract.module_groups
            for ref in group.core_locked_members if ref in self.ids
        }
        self._set_group_templates()
        self.boxes = {
            ref: component_world_bbox(self.parts[ref], pose) for ref, pose in self.poses.items()
        }
        self.forbidden = {
            ref: tuple(component_forbidden_bboxes(request.board, request.contract, self.parts[ref], pose))
            for ref, pose in self.poses.items()
        }
        self.edges: dict[str, str] = {}
        if self.outline is not None:
            for lock in request.contract.spatial_locks:
                ref = self.ids.get(lock.comp_ref)
                if lock.lock_type == "board_edge" and ref is not None and ref not in self.fixed:
                    distances = self._edge_distances(self.boxes[ref])
                    self.edges[ref] = lock.edge if lock.edge in distances else min(
                        distances, key=lambda edge: abs(distances[edge]),
                    )

    def _set_group_templates(self) -> None:
        request = self.request
        feedback = request.feedback
        affected = set()
        if feedback is not None and request.iteration >= 2:
            affected.update(ref for hotspot in feedback.congestion_hotspots for ref in hotspot.blocking_components)
            affected.update(detour.cap_ref for detour in feedback.decoupling_detours)
        affected_ids = {self.ids[ref] for ref in affected if ref in self.ids}
        for group in request.contract.module_groups:
            members = list(dict.fromkeys(
                self.ids[ref] for ref in group.members
                if ref in self.ids and self.ids[ref] not in self.groups
            ))
            if not members:
                continue
            if group.mode == "elastic":
                self.elastic.append(members)
                continue
            templates = {
                self.ids[ref]: offset for ref, offset in group.template_offsets_mm.items()
                if ref in self.ids
            }
            anchor = next((ref for ref in members if templates.get(ref) == (0, 0, 0)), members[0])
            anchor_pose = self.poses[anchor]
            ax, ay, aa = templates.get(anchor, (0.0, 0.0, 0.0))
            offsets = {}
            for ref in members:
                pose = self.poses[ref]
                if ref in templates:
                    x, y, angle = templates[ref]
                    offsets[ref] = x - ax, y - ay, angle - aa
                else:
                    offsets[ref] = (
                        pose.x_mm - anchor_pose.x_mm, pose.y_mm - anchor_pose.y_mm,
                        pose.angle_deg - anchor_pose.angle_deg,
                    )
            fallback = set()
            if group.allow_edge_fallback_elastic:
                fallback = (set(members) & affected_ids) - self.core - self.fixed - {anchor}
            rigid = _RigidGroup(anchor, offsets, fallback, max(0.0, group.edge_fallback_tolerance_mm))
            fixed_anchor = next((ref for ref in members if ref in self.fixed), anchor)
            pinned = self.poses[fixed_anchor]
            ox, oy, oa = offsets[fixed_anchor]
            origin_x, origin_y, origin_angle = pinned.x_mm - ox, pinned.y_mm - oy, pinned.angle_deg - oa
            for ref, (dx, dy, da) in offsets.items():
                self.groups[ref] = rigid
                if ref in self.fixed:
                    continue
                pose = self.poses[ref]
                x, y = origin_x + dx, origin_y + dy
                if ref in fallback:
                    x += _bounded(pose.x_mm - x, -rigid.tolerance, rigid.tolerance)
                    y += _bounded(pose.y_mm - y, -rigid.tolerance, rigid.tolerance)
                pose.x_mm, pose.y_mm, pose.angle_deg = x, y, (origin_angle + da) % 360

    def _edge_distances(self, box: BBox2D) -> dict[str, float]:
        board = self.outline
        assert board is not None
        return {
            "LEFT": board.min_x_mm + _BOARD_MARGIN - box.min_x_mm,
            "RIGHT": board.max_x_mm - _BOARD_MARGIN - box.max_x_mm,
            "BOTTOM": board.min_y_mm + _BOARD_MARGIN - box.min_y_mm,
            "TOP": board.max_y_mm - _BOARD_MARGIN - box.max_y_mm,
        }

    def _translation(self, ref: str, dx: float, dy: float) -> dict[str, BBox2D]:
        group = self.groups.get(ref)
        refs = [ref] if group is None or ref in group.fallback else list(group.offsets)
        if self.fixed.intersection(refs):
            return {}
        min_dx, max_dx, min_dy, max_dy = -inf, inf, -inf, inf
        x_edges, y_edges = [], []
        if self.outline is not None:
            for member in refs:
                distances = self._edge_distances(self.boxes[member])
                min_dx = max(min_dx, distances["LEFT"])
                max_dx = min(max_dx, distances["RIGHT"])
                min_dy = max(min_dy, distances["BOTTOM"])
                max_dy = min(max_dy, distances["TOP"])
                edge = self.edges.get(member)
                if edge in ("LEFT", "RIGHT"):
                    x_edges.append(distances[edge])
                if edge in ("TOP", "BOTTOM"):
                    y_edges.append(distances[edge])
        if group is not None and ref in group.fallback:
            anchor, pose = self.poses[group.anchor], self.poses[ref]
            offset_x, offset_y, _ = group.offsets[ref]
            x = anchor.x_mm + offset_x - pose.x_mm
            y = anchor.y_mm + offset_y - pose.y_mm
            tolerance = group.tolerance
            min_dx, max_dx = max(min_dx, x - tolerance), min(max_dx, x + tolerance)
            min_dy, max_dy = max(min_dy, y - tolerance), min(max_dy, y + tolerance)
            if min_dx > max_dx or min_dy > max_dy:
                return {}
        dx = _bounded(x_edges[0] if x_edges else dx, min_dx, max_dx)
        dy = _bounded(y_edges[0] if y_edges else dy, min_dy, max_dy)
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return {}
        return {member: _translated(self.boxes[member], dx, dy) for member in refs}

    def _apply(self, moved: dict[str, BBox2D]) -> None:
        for ref, box in moved.items():
            old = self.boxes[ref]
            self.poses[ref].x_mm += box.min_x_mm - old.min_x_mm
            self.poses[ref].y_mm += box.min_y_mm - old.min_y_mm
            self.boxes[ref] = box

    def _pull(self, source: str, target: str, scale: float) -> None:
        if source not in self.ids or target not in self.ids:
            return
        ref, dest = self.ids[source], self.ids[target]
        group = self.groups.get(ref)
        if group is not None and dest in group.offsets and ref not in group.fallback:
            return
        a, b = self.poses[ref], self.poses[dest]
        self._apply(self._translation(ref, (b.x_mm - a.x_mm) * scale, (b.y_mm - a.y_mm) * scale))

    def _pull_decoupling_pads(self, detours: set[tuple[str | None, str | None]]) -> None:
        assert self.pad_pull_fraction is not None
        for rule in self.request.contract.decoupling:
            ref, target = self.ids.get(rule.cap_ref), self.ids.get(rule.target_ic)
            if ref is None or target is None or ref in self.core:
                continue
            group = self.groups.get(ref)
            if group is not None and target in group.offsets and ref not in group.fallback:
                continue
            offset = decoupling_pad_offset_mm(rule, self.request.board.components, self.poses)
            if offset is None:
                continue
            dx, dy = offset
            if abs(dx) + abs(dy) > rule.max_dist_mm or (ref, target) in detours:
                self._apply(self._translation(ref, dx * self.pad_pull_fraction, dy * self.pad_pull_fraction))

    def apply_feedback(self) -> None:
        feedback = self.request.feedback
        if feedback is not None:
            for hotspot in feedback.congestion_hotspots:
                moved_groups = set()
                for name in hotspot.blocking_components:
                    ref = self.ids.get(name)
                    if ref is None or name not in hotspot.push_vectors_mm or ref in self.fixed:
                        continue
                    group = self.groups.get(ref)
                    if group is not None and ref not in group.fallback:
                        if group.anchor in moved_groups:
                            continue
                        moved_groups.add(group.anchor)
                    dx, dy = hotspot.push_vectors_mm[name]
                    self._apply(self._translation(ref, dx * self.congestion_push_scale, dy * self.congestion_push_scale))
            for violation in feedback.diff_pair_violations:
                if "rotate" in violation.suggested_action.lower():
                    ref = next((self.ids[r] for r in violation.components
                                if r in self.ids and self.ids[r] not in self.fixed
                                and (self.allow_rigid_member_rotation or self.ids[r] not in self.groups)), None)
                    if ref is not None:
                        self.poses[ref].angle_deg = (self.poses[ref].angle_deg + 180) % 360
                        self.boxes[ref] = component_world_bbox(self.parts[ref], self.poses[ref])
            if self.pad_pull_fraction is None:
                for detour in feedback.decoupling_detours:
                    self._pull(detour.cap_ref, detour.target, 0.5)

        for members in self.elastic:
            cx = sum(self.poses[ref].x_mm for ref in members) / len(members)
            cy = sum(self.poses[ref].y_mm for ref in members) / len(members)
            for ref in members:
                pose = self.poses[ref]
                dx, dy = cx - pose.x_mm, cy - pose.y_mm
                if hypot(dx, dy) > 5:
                    self._apply(self._translation(ref, dx * 0.25, dy * 0.25))
        if self.pad_pull_fraction is not None:
            detours = {(self.ids.get(item.cap_ref), self.ids.get(item.target))
                       for item in feedback.decoupling_detours} if feedback else set()
            self._pull_decoupling_pads(detours)
        elif self.request.iteration >= 1:
            for constraint in self.request.contract.decoupling:
                if self.ids.get(constraint.cap_ref) in self.core:
                    continue
                distance = decoupling_distance_mm(constraint, self.request.board.components, self.poses)
                if distance is not None and distance > constraint.max_dist_mm:
                    self._pull(constraint.cap_ref, constraint.target_ic, 0.25)

    def _issues(self, moved: dict[str, BBox2D]) -> tuple[int, int]:
        keepouts = sum(bbox_intersects(box, zone) for ref, box in moved.items() for zone in self.forbidden[ref])
        overlaps = sum(
            bbox_intersects(box, other)
            for ref, box in moved.items()
            for other_ref, other in self.boxes.items()
            if other_ref not in moved and self.poses[ref].layer == self.poses[other_ref].layer
        )
        return keepouts, overlaps

    def _escape(self, ref: str, obstacle: BBox2D, *, other: str | None = None) -> bool:
        best = {}
        best_rank = (inf, inf, inf)
        current_issues = None
        padding = self.overlap_padding_mm if other else 0.4
        for dx, dy in bbox_escape_vectors(self.boxes[ref], obstacle, padding):
            moved = self._translation(ref, dx, dy)
            if not moved or other in moved or bbox_intersects(moved[ref], obstacle):
                continue
            if current_issues is None:
                current_issues = self._issues({member: self.boxes[member] for member in moved})
            issues = self._issues(moved)
            if issues >= current_issues:
                continue
            rank = (*issues, abs(dx) + abs(dy))
            if rank < best_rank:
                best, best_rank = moved, rank
        self._apply(best)
        return bool(best)

    def legalize(self) -> dict[str, float]:
        for ref in self.poses:
            self._apply(self._translation(ref, 0, 0))
        pairs = [
            (left, right) for left, right in combinations(self.poses, 2)
            if self.poses[left].layer == self.poses[right].layer
        ]
        for _ in range(10):
            changed = False
            for ref, zones in self.forbidden.items():
                for zone in zones:
                    if bbox_intersects(self.boxes[ref], zone):
                        changed |= self._escape(ref, zone)
            for left, right in pairs:
                if bbox_intersects(self.boxes[left], self.boxes[right]):
                    changed |= self._escape(right, self.boxes[left], other=left) or self._escape(
                        left, self.boxes[right], other=right,
                    )
            if not changed:
                break
        return {
            "overlaps": float(sum(bbox_intersects(self.boxes[left], self.boxes[right]) for left, right in pairs)),
            "keepout_violations": float(sum(
                bbox_intersects(self.boxes[ref], zone) for ref, zones in self.forbidden.items() for zone in zones
            )),
            "out_of_board": float(sum(
                self.outline is not None and not bbox_contains(self.outline, box) for box in self.boxes.values()
            )),
        }


class MinimalPlacementEngine(PlacementEngine):
    name = "minimal-placer"
    _congestion_push_scale = 1.0
    _overlap_padding_mm = 0.15
    _pad_pull_fraction: float | None = None
    _allow_rigid_member_rotation = True

    def place(self, request: PlacementRequest) -> PlacementPlan:
        plan = IdentityPlacementEngine().place(request)
        placement = _Placement(
            request, plan, congestion_push_scale=self._congestion_push_scale,
            overlap_padding_mm=self._overlap_padding_mm, pad_pull_fraction=self._pad_pull_fraction,
            allow_rigid_member_rotation=self._allow_rigid_member_rotation,
        )
        placement.apply_feedback()
        plan.engine_name = self.name
        plan.score_breakdown = placement.legalize()
        plan.score = max(0.0, 100.0 - 10.0 * sum(plan.score_breakdown.values()))
        if any(plan.score_breakdown.values()):
            plan.warnings.append("Placement has unresolved overlaps, keepouts, or board bounds.")
        return plan
