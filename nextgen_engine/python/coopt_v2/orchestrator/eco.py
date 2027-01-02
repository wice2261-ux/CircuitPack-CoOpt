"""Controlled local Engineering Change Order (ECO) with atomic rollback."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import hypot
import re
from time import monotonic, perf_counter
from typing import Any

from shapely.geometry import LineString, Point, box

from cpco.pack.clustering import is_ground_net, is_power_net

from .._geometry import courtyard_world, pad_center_world
from ..adapters._intent_primitives import _SIDE_POLICY_CAP, _is_tht_component, canonical_refs
from ..adapters.intent_compiler import compile_intent_patch
from ..eval import AuditReportV2, audit_board_v2
from ..eval.copper import _track_points
from ..placer.cpsat_placer import CPSATPlacementEngineV2, NoLegalPlacement
from ..planner.placement import pose_map
from ..protocol import (
    BBox2D,
    BoardIRv2,
    Contractv2,
    EcoReport,
    EcoRequest,
    EcoScope,
    IntentPatch,
    MobilityPolicy,
    PlacementPlanV2,
    PlacementRequestV2,
    RoutingEngineV2,
    RoutingResultV2,
    SidePolicy,
    TrackV2,
    ViaV2,
)
from ..protocol.spi import PourRealizationMode
from ..router import resolve_routing_engine
from ..waivers import bottom_exemptions
from .coopt_v2 import _route_request, colliding_routing_nets

_POSE_TOL = 1e-6
_PASSIVE_PREFIX_RE = re.compile(r"^(?:C|CP|R|RN|RT|L|FB)\d", re.IGNORECASE)


@dataclass
class EcoExecutionResult:
    placement: PlacementPlanV2
    routing: RoutingResultV2
    audit: AuditReportV2
    contract: Contractv2
    report: EcoReport


def compute_eco_digests(board: BoardIRv2, contract: Contractv2 | None = None) -> tuple[str, str, str]:
    """Compute content-hash digests matching EngineeringSession exactly."""
    from ..adapters import resolve_contract_v2
    from ..protocol.rules import resolve_effective_rules
    from ..query.session import _digest

    board_copy = board.model_copy(deep=True)
    resolved_contract, _ = resolve_contract_v2(board_copy, contract)
    rules = resolve_effective_rules(board_copy, resolved_contract)
    return (
        _digest(board_copy),
        _digest(resolved_contract),
        "sha256:" + rules.effective_rule_digest.removeprefix("sha256:"),
    )


def _id_lookup(board: BoardIRv2) -> dict[str, str]:
    """Resolve component IDs and unambiguous designators to component IDs."""
    counts = Counter(c.designator for c in board.components if c.designator)
    mapping: dict[str, str] = {c.id: c.id for c in board.components}
    for comp in board.components:
        if comp.designator and counts[comp.designator] == 1 and comp.designator not in mapping:
            mapping[comp.designator] = comp.id
    return mapping


def _resolve_ref_to_id(ref: str, id_map: dict[str, str], canon: dict[str, str]) -> str | None:
    if ref in id_map:
        return id_map[ref]
    canonical = canon.get(ref)
    if canonical is not None and canonical in id_map:
        return id_map[canonical]
    return None


def _clip_bbox(bbox: BBox2D, outline: BBox2D | None) -> BBox2D:
    if outline is None:
        return bbox
    x0 = max(bbox.min_x_mm, outline.min_x_mm)
    y0 = max(bbox.min_y_mm, outline.min_y_mm)
    x1 = min(bbox.max_x_mm, outline.max_x_mm)
    y1 = min(bbox.max_y_mm, outline.max_y_mm)
    if x0 < x1 and y0 < y1:
        return BBox2D.from_bounds((x0, y0, x1, y1))
    return bbox


def _extract_patch_comp_refs(patch: IntentPatch | None) -> list[str]:
    if patch is None:
        return []
    refs: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and value:
            refs.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, str) and item:
                    refs.append(item)

    for prim in patch.intents:
        for attr in (
            "subject_refs", "object_refs", "members", "owner_ref", "stages",
            "source_ref", "sink_refs", "target_refs", "owner_refs",
            "member_refs", "tie_ref", "heat_source_refs", "sensitive_refs",
            "comp_refs", "require_same_side_with",
        ):
            if hasattr(prim, attr):
                add(getattr(prim, attr))
        if hasattr(prim, "endpoints"):
            for ep in getattr(prim, "endpoints"):
                if hasattr(ep, "comp_ref"):
                    add(ep.comp_ref)
    for op in patch.operations:
        if isinstance(op.value, dict):
            for key in ("comp_ref", "cap_ref", "target_ic", "source_ref", "target_ref", "owner_ref"):
                add(op.value.get(key))
            for key in ("members", "subject_refs", "object_refs", "comp_refs", "sink_refs", "target_refs"):
                add(op.value.get(key))
    for spec in patch.length_budgets or ():
        add(spec.source_ref)
        add(spec.target_ref)
    for section in (patch.mobility_policies, patch.anchor_hints, patch.spatial_locks, patch.component_keepouts):
        for entry in section or ():
            if isinstance(entry, dict):
                add(entry.get("comp_ref"))
    for entry in patch.decoupling or ():
        if isinstance(entry, dict):
            add(entry.get("cap_ref"))
            add(entry.get("target_ic"))
    return list(dict.fromkeys(refs))


def _patched_intent_ids(base_contract: Contractv2, patch: IntentPatch | None) -> set[str]:
    """Intent IDs explicitly removed or updated by the ECO's intent_patch."""
    if patch is None:
        return set()
    patched: set[str] = set()
    existing_ids = {getattr(item, "intent_id", "") for item in base_contract.intents if getattr(item, "intent_id", "")}
    for op in patch.operations:
        if op.op in ("remove", "update"):
            if op.intent_id:
                patched.add(op.intent_id)
            if op.key:
                patched.add(op.key)
            if isinstance(op.value, dict) and op.value.get("intent_id"):
                patched.add(str(op.value["intent_id"]))
    for prim in patch.intents:
        pid = getattr(prim, "intent_id", "")
        if pid and pid in existing_ids:
            patched.add(pid)
    return patched


def _track_geometry(track: TrackV2):
    if not track.arc_angle_deg:
        a = (track.start_x_mm, track.start_y_mm)
        b = (track.end_x_mm, track.end_y_mm)
        return LineString([a, b]) if a != b else Point(a)
    pts = _track_points(track)
    if len(pts) >= 2 and pts[0] != pts[-1]:
        return LineString(pts)
    return Point(pts[0])


def _is_protected_track(track: TrackV2, protected_nets: set[str], region_boxes: list[Any]) -> bool:
    if track.locked or track.net in protected_nets:
        return True
    if not region_boxes:
        return False
    geom = _track_geometry(track)
    r = track.width_mm / 2.0
    probe = geom.buffer(r) if r > 0 else geom
    return any(probe.intersects(region) for region in region_boxes)


def _is_protected_via(via: ViaV2, protected_nets: set[str], region_boxes: list[Any]) -> bool:
    if via.locked or via.net in protected_nets:
        return True
    if not region_boxes:
        return False
    r = max(via.diameter_mm, via.drill_mm) / 2.0
    probe = Point(via.x_mm, via.y_mm).buffer(r) if r > 0 else Point(via.x_mm, via.y_mm)
    return any(probe.intersects(region) for region in region_boxes)


def _tracks_equal(a: TrackV2, b: TrackV2, tol: float = _POSE_TOL) -> bool:
    return (
        a.net == b.net
        and a.layer_id == b.layer_id
        and abs(a.start_x_mm - b.start_x_mm) <= tol
        and abs(a.start_y_mm - b.start_y_mm) <= tol
        and abs(a.end_x_mm - b.end_x_mm) <= tol
        and abs(a.end_y_mm - b.end_y_mm) <= tol
        and abs(a.width_mm - b.width_mm) <= tol
        and ((a.arc_angle_deg is None and b.arc_angle_deg is None)
             or (a.arc_angle_deg is not None and b.arc_angle_deg is not None
                 and abs(a.arc_angle_deg - b.arc_angle_deg) <= tol))
    )


def _vias_equal(a: ViaV2, b: ViaV2, tol: float = _POSE_TOL) -> bool:
    return (
        a.net == b.net
        and abs(a.x_mm - b.x_mm) <= tol
        and abs(a.y_mm - b.y_mm) <= tol
        and abs(a.drill_mm - b.drill_mm) <= tol
        and abs(a.diameter_mm - b.diameter_mm) <= tol
        and sorted(a.layer_ids) == sorted(b.layer_ids)
    )


def _poses_equal(a, b, tol: float = _POSE_TOL) -> bool:
    ang_diff = abs(((a.angle_deg - b.angle_deg + 180.0) % 360.0) - 180.0)
    return (
        a.layer == b.layer
        and abs(a.x_mm - b.x_mm) <= tol
        and abs(a.y_mm - b.y_mm) <= tol
        and ang_diff <= tol
    )


def _audit_summary(audit: AuditReportV2) -> dict[str, Any]:
    tier0, tier1 = audit.lexicographic_key()[:2]
    return {
        "tier0_violations": tier0,
        "tier1_violations": tier1,
        "pin_net_invariant": audit.pin_net_invariant,
        "connected_endpoints": audit.connected_endpoints,
        "total_endpoints": audit.total_endpoints,
        "endpoint_connectivity_ratio": audit.endpoint_connectivity_ratio,
        "unrouted_nets": list(audit.unrouted_nets),
        "locked_copper_violations": list(audit.locked_copper_violations),
        "total_track_length_mm": audit.total_track_length_mm,
        "via_count": audit.via_count,
        "bottom_component_count": audit.bottom_component_count,
    }


def derive_eco_scope(
    board: BoardIRv2,
    contract: Contractv2,
    eco_request: EcoRequest,
    *,
    placement: PlacementPlanV2 | None = None,
    routing: RoutingResultV2 | None = None,
) -> EcoScope:
    """Derive the bounded unfreeze set, protected sets, window, and conflicts without mutating inputs."""
    canon = canonical_refs(board)
    id_map = _id_lookup(board)
    comps_by_id = {c.id: c for c in board.components}
    poses = pose_map(board, placement)
    courtyards = {c.id: courtyard_world(c, poses[c.id]) for c in board.components}
    region_boxes = [box(*r.bounds) for r in eco_request.protected_regions]
    window_box = box(*eco_request.local_window.bounds) if eco_request.local_window is not None else None

    conflicts: list[str] = []
    warnings: list[str] = []

    protected_set: set[str] = {c.id for c in board.components if c.locked}
    for ref in eco_request.protected_comp_refs:
        cid = _resolve_ref_to_id(ref, id_map, canon)
        if cid is None:
            warnings.append(f"UNKNOWN_PROTECTED_REF:{ref}")
        else:
            protected_set.add(cid)
    for lock in contract.spatial_locks:
        if lock.lock_type == "fixed":
            cid = _resolve_ref_to_id(lock.comp_ref, id_map, canon)
            if cid is not None:
                protected_set.add(cid)
    for pol in contract.mobility_policies:
        if pol.mode == "fixed":
            cid = (pol.comp_id if pol.comp_id in comps_by_id
                   else _resolve_ref_to_id(pol.comp_ref, id_map, canon))
            if cid is not None:
                protected_set.add(cid)
    if region_boxes:
        for cid, shape in courtyards.items():
            if any(shape.intersects(region) for region in region_boxes):
                protected_set.add(cid)

    protected_nets_set = set(eco_request.protected_nets)
    target_nets_set = set(eco_request.target_nets)

    target_ids: list[str] = []
    explicit_target_ids: set[str] = set()
    if eco_request.target_comp_refs:
        for ref in eco_request.target_comp_refs:
            cid = _resolve_ref_to_id(ref, id_map, canon)
            if cid is None:
                conflicts.append(f"UNKNOWN_TARGET_REF:{ref}")
                continue
            if cid in protected_set:
                conflicts.append(f"PROTECTED_TARGET_CONFLICT:{ref}")
            if cid not in explicit_target_ids:
                target_ids.append(cid)
                explicit_target_ids.add(cid)
    else:
        for ref in _extract_patch_comp_refs(eco_request.intent_patch):
            cid = _resolve_ref_to_id(ref, id_map, canon)
            if cid is not None and cid not in target_ids:
                target_ids.append(cid)
        if not target_ids and target_nets_set:
            for comp in board.components:
                if any(p.net in target_nets_set for p in comp.pads):
                    if window_box is None or courtyards[comp.id].intersects(window_box):
                        target_ids.append(comp.id)
        if not target_ids and window_box is not None:
            for comp in board.components:
                if courtyards[comp.id].intersects(window_box):
                    target_ids.append(comp.id)

    for net in eco_request.target_nets:
        if net in protected_nets_set:
            conflicts.append(f"PROTECTED_NET_CONFLICT:{net}")

    unfrozen: list[str] = []
    unfrozen_set: set[str] = set()
    for cid in target_ids:
        if cid in protected_set or cid in unfrozen_set:
            continue
        if len(unfrozen) >= eco_request.max_unfreeze_comps:
            warnings.append(f"UNFREEZE_CAP_REACHED:{eco_request.max_unfreeze_comps}")
            break
        unfrozen.append(cid)
        unfrozen_set.add(cid)

    # Expand unfrozen frontier through non-power/ground shared nets or local_window neighbors.
    if eco_request.max_unfreeze_hops > 0 and unfrozen and len(unfrozen) < eco_request.max_unfreeze_comps:
        net_to_comps: dict[str, set[str]] = defaultdict(set)
        for comp in board.components:
            for pad in comp.pads:
                if pad.net and not is_ground_net(pad.net) and not is_power_net(pad.net):
                    net_to_comps[pad.net].add(comp.id)

        frontier = list(unfrozen)
        for _ in range(eco_request.max_unfreeze_hops):
            if len(unfrozen) >= eco_request.max_unfreeze_comps or not frontier:
                break
            cx = sum(poses[cid].x_mm for cid in unfrozen) / len(unfrozen)
            cy = sum(poses[cid].y_mm for cid in unfrozen) / len(unfrozen)
            candidates: set[str] = set()
            for cid in frontier:
                for pad in comps_by_id[cid].pads:
                    if pad.net and not is_ground_net(pad.net) and not is_power_net(pad.net):
                        candidates.update(net_to_comps.get(pad.net, ()))
            if window_box is not None:
                candidates = {cid for cid in candidates if courtyards[cid].intersects(window_box)}
                for comp in board.components:
                    if courtyards[comp.id].intersects(window_box):
                        candidates.add(comp.id)
            candidates.difference_update(unfrozen_set)
            candidates.difference_update(protected_set)
            ranked = sorted(
                candidates,
                key=lambda cid: (round(hypot(poses[cid].x_mm - cx, poses[cid].y_mm - cy), 6), cid),
            )
            next_frontier: list[str] = []
            for cid in ranked:
                if len(unfrozen) >= eco_request.max_unfreeze_comps:
                    warnings.append(f"UNFREEZE_CAP_REACHED:{eco_request.max_unfreeze_comps}")
                    break
                unfrozen.append(cid)
                unfrozen_set.add(cid)
                next_frontier.append(cid)
            frontier = next_frontier

    # Compute local_window if omitted.
    local_window = _clip_bbox(eco_request.local_window, board.board_outline_bbox) if eco_request.local_window else None
    if local_window is None:
        margin = 4.0
        if unfrozen:
            bounds = [courtyards[cid].bounds for cid in unfrozen]
            x0 = min(b[0] for b in bounds) - margin
            y0 = min(b[1] for b in bounds) - margin
            x1 = max(b[2] for b in bounds) + margin
            y1 = max(b[3] for b in bounds) + margin
            local_window = _clip_bbox(BBox2D.from_bounds((x0, y0, x1, y1)), board.board_outline_bbox)
        elif target_nets_set:
            pts: list[tuple[float, float]] = []
            for comp in board.components:
                for pad in comp.pads:
                    if pad.net in target_nets_set:
                        pt = pad_center_world(pad, poses[comp.id])
                        pts.append((pt.x, pt.y))
            active_routing = routing if routing is not None else RoutingResultV2.from_board(board)
            for track in active_routing.tracks:
                if track.net in target_nets_set:
                    pts.append((track.start_x_mm, track.start_y_mm))
                    pts.append((track.end_x_mm, track.end_y_mm))
            if pts:
                xs, ys = zip(*pts)
                local_window = _clip_bbox(
                    BBox2D.from_bounds((min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)),
                    board.board_outline_bbox,
                )

    # Compute rerouted_nets.
    rerouted: set[str] = set(target_nets_set)
    for cid in unfrozen:
        for pad in comps_by_id[cid].pads:
            if pad.net:
                rerouted.add(pad.net)

    all_non_protected = (
        ({n.name for n in board.nets} | {p.net for c in board.components for p in c.pads})
        - {""}
        - protected_nets_set
    )
    active_routing = routing if routing is not None else RoutingResultV2.from_board(board)
    if unfrozen_set and active_routing is not None:
        rerouted.update(
            colliding_routing_nets(board, contract, active_routing, poses, unfrozen_set, all_non_protected)
        )

    # Expand diff-pair partners.
    changed = True
    while changed:
        changed = False
        for pair in (*board.diff_pairs, *contract.diff_pairs):
            if pair.positive_net in rerouted or pair.negative_net in rerouted:
                for net in (pair.positive_net, pair.negative_net):
                    if net and net not in rerouted:
                        rerouted.add(net)
                        changed = True

    rerouted.difference_update(protected_nets_set)

    return EcoScope(
        target_comp_ids=target_ids,
        unfrozen_comp_ids=unfrozen,
        protected_comp_ids=sorted(protected_set),
        protected_nets=sorted(protected_nets_set),
        rerouted_nets=sorted(rerouted),
        local_window=local_window,
        conflicts=conflicts,
        warnings=warnings,
    )


def _is_passive_smd(comp) -> bool:
    if _is_tht_component(comp):
        return False
    return bool(_PASSIVE_PREFIX_RE.match(comp.designator or ""))


def _build_placement_contract(
    board: BoardIRv2,
    contract: Contractv2,
    scope: EcoScope,
    allow_dynamic_side_flip: bool,
) -> Contractv2:
    """Freeze every component outside scope.unfrozen_comp_ids for bounded local placement."""
    placement_contract = contract.model_copy(deep=True)
    unfrozen_set = set(scope.unfrozen_comp_ids)
    comps_by_id = {c.id: c for c in board.components}
    id_map = _id_lookup(board)
    canon = canonical_refs(board)

    kept_policies: list[MobilityPolicy] = []
    for pol in placement_contract.mobility_policies:
        cid = pol.comp_id if pol.comp_id in comps_by_id else _resolve_ref_to_id(pol.comp_ref, id_map, canon)
        if cid is not None and cid not in unfrozen_set:
            continue
        kept_policies.append(pol)

    for comp in board.components:
        if comp.id not in unfrozen_set:
            kept_policies.append(
                MobilityPolicy(
                    comp_ref=comp.designator or comp.id,
                    comp_id=comp.id,
                    mode="fixed",
                )
            )
    placement_contract.mobility_policies = kept_policies

    if allow_dynamic_side_flip and scope.unfrozen_comp_ids:
        locked_layer_ids = {
            _resolve_ref_to_id(ref, id_map, canon)
            for ref in placement_contract.layer_policy.locked_layers
        }
        protected_set = set(scope.protected_comp_ids)
        existing_dynamic: set[str] = set()
        for pol in placement_contract.side_policies:
            if {"TOP", "BOTTOM"} <= set(pol.allowed_layers):
                for ref in pol.comp_refs:
                    cid = _resolve_ref_to_id(ref, id_map, canon)
                    if cid is not None:
                        existing_dynamic.add(cid)

        exempt = bottom_exemptions(board, placement_contract, canon)
        is_top_only = placement_contract.layer_policy.policy == "top_only"
        eligible: list[str] = []
        for cid in scope.unfrozen_comp_ids:
            if cid in protected_set or cid in locked_layer_ids or cid in existing_dynamic:
                continue
            comp = comps_by_id[cid]
            if comp.locked or not _is_passive_smd(comp):
                continue
            if is_top_only and cid not in exempt:
                continue
            eligible.append(canon.get(cid, cid))

        remaining_cap = max(0, _SIDE_POLICY_CAP - len(existing_dynamic))
        if eligible and remaining_cap > 0:
            selected = eligible[:remaining_cap]
            placement_contract.intents.append(
                SidePolicy(
                    intent_id="eco_dynamic_side_flip",
                    comp_refs=selected,
                    allowed_layers=["TOP", "BOTTOM"],
                    prefer_layer="TOP",
                    bottom_penalty=50.0,
                )
            )
        elif is_top_only and not eligible:
            scope.warnings.append("DYNAMIC_SIDE_FLIP_BLOCKED_BY_TOP_ONLY")

    return placement_contract


def run_controlled_eco(
    board: BoardIRv2,
    contract: Contractv2 | None,
    eco_request: EcoRequest,
    *,
    baseline_placement: PlacementPlanV2 | None = None,
    baseline_routing: RoutingResultV2 | None = None,
    router: RoutingEngineV2 | None = None,
    require_base_digest: bool = False,
    pour_realization_mode: PourRealizationMode = "disabled",
    allow_placement_reopt: bool = True,
) -> EcoExecutionResult:
    """Execute a bounded local ECO with zero-disturbance checks and atomic rollback."""
    wall_start = monotonic()
    t0 = perf_counter()
    deadline = wall_start + eco_request.time_budget_s

    base_board = board.model_copy(deep=True)
    orig_contract = (contract or Contractv2()).model_copy(deep=True)
    from ..adapters import resolve_contract_v2

    resolved_base_contract, _ = resolve_contract_v2(base_board, orig_contract)
    base_placement = (
        baseline_placement.model_copy(deep=True)
        if baseline_placement is not None
        else PlacementPlanV2.from_board(base_board)
    )
    base_routing = (
        baseline_routing.model_copy(deep=True)
        if baseline_routing is not None
        else RoutingResultV2.from_board(base_board)
    )

    actual_board_digest, actual_contract_digest, actual_rule_digest = compute_eco_digests(
        base_board, resolved_base_contract
    )

    def _reject_no_rollback(reasons: list[str], *, receipts: list[dict[str, Any]] | None = None,
                            scope: EcoScope | None = None,
                            audit: AuditReportV2 | None = None) -> EcoExecutionResult:
        aud = audit or audit_board_v2(
            base_board, base_placement, base_routing, resolved_base_contract,
            baseline_board=base_board, pour_realization_mode=pour_realization_mode,
        )
        return EcoExecutionResult(
            placement=base_placement,
            routing=base_routing,
            audit=aud,
            contract=resolved_base_contract,
            report=EcoReport(
                accepted=False,
                rollback_applied=False,
                rejection_reasons=reasons,
                base_board_digest=actual_board_digest,
                base_contract_digest=actual_contract_digest,
                base_rule_digest=actual_rule_digest,
                unfrozen_comp_ids=scope.unfrozen_comp_ids if scope else [],
                protected_comp_ids=scope.protected_comp_ids if scope else [],
                rerouted_nets=scope.rerouted_nets if scope else [],
                local_window=scope.local_window if scope else eco_request.local_window,
                before_summary=_audit_summary(aud),
                after_summary=_audit_summary(aud),
                intent_receipts=receipts or [],
                intent_evaluations=[e.model_dump(mode="json") for e in aud.intent_evaluations],
                elapsed_ms=(perf_counter() - t0) * 1000.0,
            ),
        )

    # 1. Content-hash verification (never mtime).
    stale_reasons: list[str] = []
    if require_base_digest and not eco_request.base_board_digest:
        stale_reasons.append("STALE_BASE_DIGEST:base_board_digest_missing")
    elif eco_request.base_board_digest is not None and eco_request.base_board_digest != actual_board_digest:
        stale_reasons.append(
            f"STALE_BASE_DIGEST:base_board_digest expected={eco_request.base_board_digest} actual={actual_board_digest}"
        )
    if eco_request.base_contract_digest is not None and eco_request.base_contract_digest != actual_contract_digest:
        stale_reasons.append(
            f"STALE_BASE_DIGEST:base_contract_digest expected={eco_request.base_contract_digest} actual={actual_contract_digest}"
        )
    if eco_request.base_rule_digest is not None and eco_request.base_rule_digest != actual_rule_digest:
        stale_reasons.append(
            f"STALE_BASE_DIGEST:base_rule_digest expected={eco_request.base_rule_digest} actual={actual_rule_digest}"
        )
    if stale_reasons:
        return _reject_no_rollback(stale_reasons)

    # 2. Transactional compilation of optional intent_patch.
    working_contract = resolved_base_contract.model_copy(deep=True)
    intent_receipts: list[dict[str, Any]] = []
    patched_ids = _patched_intent_ids(resolved_base_contract, eco_request.intent_patch)
    orig_protected_status: dict[str, str] = {}
    if eco_request.intent_patch is not None:
        if eco_request.protected_intent_ids:
            orig_audit = audit_board_v2(
                base_board, base_placement, base_routing, resolved_base_contract,
                baseline_board=base_board, pour_realization_mode=pour_realization_mode,
            )
            orig_protected_status = {
                e.intent_id: e.status for e in orig_audit.intent_evaluations
                if e.intent_id in eco_request.protected_intent_ids
            }
        compile_res = compile_intent_patch(
            base_board, working_contract, eco_request.intent_patch,
            current_revision=eco_request.base_revision,
            board_digest=actual_board_digest,
            contract_digest=actual_contract_digest,
        )
        intent_receipts = [r.model_dump(mode="json") for r in compile_res.receipts]
        conflicted = [f"INTENT_CONFLICT:{r.intent_id}" for r in compile_res.receipts if r.status == "CONFLICTED"]
        if compile_res.errors or conflicted:
            reasons = list(dict.fromkeys([*compile_res.errors, *conflicted]))
            return _reject_no_rollback(reasons, receipts=intent_receipts)
        working_contract = compile_res.resolved_v2

    # 3. Baseline audit under working_contract.
    before_audit = audit_board_v2(
        base_board, base_placement, base_routing, working_contract,
        baseline_board=base_board, pour_realization_mode=pour_realization_mode,
    )

    # 4. Derive bounded ECO scope & check explicit conflicts.
    scope = derive_eco_scope(
        base_board, working_contract, eco_request,
        placement=base_placement, routing=base_routing,
    )
    if scope.conflicts:
        return _reject_no_rollback(scope.conflicts, receipts=intent_receipts, scope=scope, audit=before_audit)

    # 5. Prepare working board & routing copies with protected copper locked.
    protected_nets_set = set(scope.protected_nets)
    region_boxes = [box(*r.bounds) for r in eco_request.protected_regions]
    orig_track_locked = {t.id: t.locked for t in base_routing.tracks}
    orig_via_locked = {v.id: v.locked for v in base_routing.vias}

    protected_tracks_before: dict[str, TrackV2] = {}
    working_tracks: list[TrackV2] = []
    for t in base_routing.tracks:
        if _is_protected_track(t, protected_nets_set, region_boxes):
            protected_tracks_before[t.id] = t.model_copy(deep=True)
            working_tracks.append(t.model_copy(update={"locked": True}))
        else:
            working_tracks.append(t.model_copy(deep=True))

    protected_vias_before: dict[str, ViaV2] = {}
    working_vias: list[ViaV2] = []
    for v in base_routing.vias:
        if _is_protected_via(v, protected_nets_set, region_boxes):
            protected_vias_before[v.id] = v.model_copy(deep=True)
            working_vias.append(v.model_copy(update={"locked": True}))
        else:
            working_vias.append(v.model_copy(deep=True))

    working_routing = base_routing.model_copy(update={"tracks": working_tracks, "vias": working_vias})
    board_tracks = [
        t.model_copy(update={"locked": True}) if _is_protected_track(t, protected_nets_set, region_boxes)
        else t.model_copy(deep=True)
        for t in base_board.tracks
    ]
    board_vias = [
        v.model_copy(update={"locked": True}) if _is_protected_via(v, protected_nets_set, region_boxes)
        else v.model_copy(deep=True)
        for v in base_board.vias
    ]
    working_board = base_board.model_copy(update={"tracks": board_tracks, "vias": board_vias})

    def _rollback(reasons: list[str], *, disturbed: list[str] | None = None,
                  route_violations: list[str] | None = None,
                  regressed: list[str] | None = None,
                  after_audit_obj: AuditReportV2 | None = None) -> EcoExecutionResult:
        return EcoExecutionResult(
            placement=base_placement,
            routing=base_routing,
            audit=before_audit,
            contract=resolved_base_contract,
            report=EcoReport(
                accepted=False,
                rollback_applied=True,
                rejection_reasons=reasons,
                base_board_digest=actual_board_digest,
                base_contract_digest=actual_contract_digest,
                base_rule_digest=actual_rule_digest,
                unfrozen_comp_ids=scope.unfrozen_comp_ids,
                protected_comp_ids=scope.protected_comp_ids,
                disturbed_protected_comps=disturbed or [],
                protected_route_violations=route_violations or [],
                regressed_intent_ids=regressed or [],
                rerouted_nets=scope.rerouted_nets,
                local_window=scope.local_window,
                before_summary=_audit_summary(before_audit),
                after_summary=_audit_summary(after_audit_obj or before_audit),
                intent_receipts=intent_receipts,
                intent_evaluations=[e.model_dump(mode="json") for e in before_audit.intent_evaluations],
                elapsed_ms=(perf_counter() - t0) * 1000.0,
            ),
        )

    # 6. Bounded local placement optimization.
    candidate_placement = base_placement.model_copy(deep=True)
    if scope.unfrozen_comp_ids and allow_placement_reopt and deadline - monotonic() > 0.05:
        placement_contract = _build_placement_contract(
            working_board, working_contract, scope, eco_request.allow_dynamic_side_flip
        )
        place_budget = max(0.1, min(eco_request.time_budget_s * 0.5, deadline - monotonic()))
        place_req = PlacementRequestV2(
            board=working_board,
            contract=placement_contract,
            previous_placement=base_placement,
            mode="optimize",
            local_window=scope.local_window,
            time_budget_s=place_budget,
        )
        try:
            candidate_placement = CPSATPlacementEngineV2().place(place_req)
        except (NoLegalPlacement, ValueError) as exc:
            unfrozen_set = set(scope.unfrozen_comp_ids)
            has_frozen_defect = any(
                a not in unfrozen_set and b not in unfrozen_set
                for a, b in before_audit.overlap_pairs
            ) or any(cid not in unfrozen_set for cid in before_audit.out_of_board_comps)
            if eco_request.target_nets or has_frozen_defect:
                scope.warnings.append(f"LOCAL_PLACEMENT_FALLBACK:{exc}")
                candidate_placement = base_placement.model_copy(deep=True)
            else:
                return _rollback([f"NO_LEGAL_LOCAL_PLACEMENT:{exc}"])

    # 7. Incremental local routing on rerouted_nets.
    candidate_routing = working_routing
    if scope.rerouted_nets and deadline - monotonic() > 0.05:
        active_router = router if router is not None else resolve_routing_engine("auto")
        route_budget = max(0.05, deadline - monotonic())
        route_req, _ = _route_request(
            working_board, working_contract, candidate_placement,
            scope.rerouted_nets, [],
            previous=working_routing,
            window=scope.local_window,
            time_budget_s=route_budget,
        )
        route_req.pour_realization_mode = pour_realization_mode
        try:
            route_out = active_router.route(route_req)
            candidate_routing = route_out.result
        except Exception as exc:
            return _rollback([f"LOCAL_ROUTING_FAILED:{exc}"])

    # Restore original locked flags on items that were only temporarily locked during ECO.
    restored_tracks = [
        t.model_copy(update={"locked": orig_track_locked[t.id]}) if t.id in orig_track_locked else t
        for t in candidate_routing.tracks
    ]
    restored_vias = [
        v.model_copy(update={"locked": orig_via_locked[v.id]}) if v.id in orig_via_locked else v
        for v in candidate_routing.vias
    ]
    candidate_routing = candidate_routing.model_copy(update={"tracks": restored_tracks, "vias": restored_vias})

    # 8. Independent post-ECO audit.
    after_audit = audit_board_v2(
        base_board, candidate_placement, candidate_routing, working_contract,
        baseline_board=base_board, pour_realization_mode=pour_realization_mode,
    )

    # 9. Zero-disturbance & monotonic non-regression gate.
    rejection_reasons: list[str] = []
    unfrozen_set = set(scope.unfrozen_comp_ids)
    canon = canonical_refs(base_board)
    base_poses = pose_map(base_board, base_placement)
    cand_poses = pose_map(base_board, candidate_placement)

    disturbed_comps: list[str] = []
    for comp in base_board.components:
        if comp.id in unfrozen_set:
            continue
        if not _poses_equal(base_poses[comp.id], cand_poses[comp.id]):
            ref = canon.get(comp.id, comp.id)
            disturbed_comps.append(ref)
            rejection_reasons.append(f"PROTECTED_COMP_DISTURBED:{ref}")

    cand_tracks_by_id = {t.id: t for t in candidate_routing.tracks}
    cand_vias_by_id = {v.id: v for v in candidate_routing.vias}
    route_violations: list[str] = []
    for tid, before_t in protected_tracks_before.items():
        after_t = cand_tracks_by_id.get(tid)
        if after_t is None or not _tracks_equal(before_t, after_t):
            route_violations.append(tid)
    for vid, before_v in protected_vias_before.items():
        after_v = cand_vias_by_id.get(vid)
        if after_v is None or not _vias_equal(before_v, after_v):
            route_violations.append(vid)
    for lcv in after_audit.locked_copper_violations:
        if lcv not in route_violations:
            route_violations.append(lcv)
    for item_id in route_violations:
        rejection_reasons.append(f"PROTECTED_ROUTE_VIOLATION:{item_id}")

    before_tier0 = before_audit.lexicographic_key()[0]
    after_tier0 = after_audit.lexicographic_key()[0]
    if after_tier0 > before_tier0:
        rejection_reasons.append("TIER0_REGRESSION")
    if not after_audit.pin_net_invariant:
        rejection_reasons.append("PIN_NET_INVARIANT_FAILED")
    if after_audit.connected_endpoints < before_audit.connected_endpoints:
        rejection_reasons.append("CONNECTIVITY_REGRESSION")

    before_evals = {e.intent_id: e for e in before_audit.intent_evaluations}
    after_evals = {e.intent_id: e for e in after_audit.intent_evaluations}
    protected_intents = set(eco_request.protected_intent_ids)
    regressed_ids: list[str] = []
    for iid, prev in before_evals.items():
        curr = after_evals.get(iid)
        if iid in protected_intents:
            if prev.status == "SATISFIED" and (curr is None or curr.status != "SATISFIED"):
                regressed_ids.append(iid)
        elif (
            prev.status == "SATISFIED"
            and prev.strength in ("H0", "H1", "S1")
            and iid not in patched_ids
            and curr is not None
            and curr.status == "VIOLATED"
        ):
            regressed_ids.append(iid)
    for iid, prev_status in orig_protected_status.items():
        curr = after_evals.get(iid)
        if prev_status == "SATISFIED" and (curr is None or curr.status != "SATISFIED"):
            if iid not in regressed_ids:
                regressed_ids.append(iid)
    regressed_ids.sort()
    for iid in regressed_ids:
        rejection_reasons.append(f"INTENT_REGRESSION:{iid}")

    if rejection_reasons:
        return _rollback(
            rejection_reasons,
            disturbed=disturbed_comps,
            route_violations=route_violations,
            regressed=regressed_ids,
            after_audit_obj=after_audit,
        )

    return EcoExecutionResult(
        placement=candidate_placement,
        routing=candidate_routing,
        audit=after_audit,
        contract=working_contract,
        report=EcoReport(
            accepted=True,
            rollback_applied=False,
            rejection_reasons=[],
            base_board_digest=actual_board_digest,
            base_contract_digest=actual_contract_digest,
            base_rule_digest=actual_rule_digest,
            unfrozen_comp_ids=scope.unfrozen_comp_ids,
            protected_comp_ids=scope.protected_comp_ids,
            disturbed_protected_comps=[],
            protected_route_violations=[],
            regressed_intent_ids=[],
            rerouted_nets=scope.rerouted_nets,
            local_window=scope.local_window,
            before_summary=_audit_summary(before_audit),
            after_summary=_audit_summary(after_audit),
            intent_receipts=intent_receipts,
            intent_evaluations=[e.model_dump(mode="json") for e in after_audit.intent_evaluations],
            elapsed_ms=(perf_counter() - t0) * 1000.0,
        ),
    )
