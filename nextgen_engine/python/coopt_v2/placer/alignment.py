"""TeX-style passive array alignment in the world-space courtyard frame."""

from collections import defaultdict
from itertools import pairwise
from statistics import mean

from .._geometry import courtyard_world, silkscreen_overlaps
from ..eval import audit_board_v2
from ..planner.placement import PlacementScorer, component_refs, fixed_components, pose_map
from ..planner.topology import _group_anchor, evaluate_port_inversions
from ..protocol import BoardIRv2, Contractv2, PlacementPlanV2, PlacementRequestV2

_BAND = 0.75
_MIN_GAP = 0.25


def _families(board, contract, poses, unlocks=None):
    refs = component_refs(board)
    fixed = fixed_components(board, contract)
    blocked = fixed.copy()
    blocked.update(refs.get(h.comp_ref) for h in contract.anchor_hints)
    arrays = {}
    for group in contract.module_groups:
        ids = {refs.get(ref, ref) for ref in group.members}
        protected = {refs.get(ref, ref) for ref in group.core_locked_members}
        blocked.update(protected)
        if group.mode == "rigid":
            free = set()
            if group.allow_edge_fallback_elastic and not ids.intersection(fixed):
                free = ids if unlocks is None else ids.intersection(unlocks)
            blocked.update(ids - free)
            blocked.add(refs.get(_group_anchor(group)))
        else:
            arrays.update(dict.fromkeys(ids, group.pack_id))

    families = defaultdict(list)
    for comp in board.components:
        if comp.id in blocked:
            continue
        family = arrays.get(comp.id)
        if family is None:
            family = next((p for p in ("FB", "R", "C", "L") if comp.designator.startswith(p)
                           and comp.designator[len(p):].isdigit()), None)
        if family:
            families[poses[comp.id].layer, family, comp.package].append(comp.id)
    return families.values()


def _bands(families, boxes):
    for axis in (0, 1):
        cross = 1 - axis
        for family in families:
            ordered = sorted(family, key=lambda ref: (boxes[ref][cross], ref))
            start = 0
            while start < len(ordered):
                end = start + 1
                while end < len(ordered) and boxes[ordered[end]][cross] - boxes[ordered[start]][cross] <= _BAND:
                    end += 1
                if end > start + 1:
                    yield axis, sorted(ordered[start:end], key=lambda ref: (boxes[ref][axis], ref))
                start = end


def _boxes(board, poses):
    return {comp.id: courtyard_world(comp, poses[comp.id]).bounds for comp in board.components}


def _glue(boxes, ids, axis):
    return [boxes[b][axis] - boxes[a][axis + 2] for a, b in pairwise(ids)]


def optical_alignment_score(board: BoardIRv2, placement: PlacementPlanV2, contract: Contractv2) -> float:
    """Mean best row/column quality per sibling, with isolated siblings scoring zero."""
    poses = pose_map(board, placement)
    families = [ids for ids in _families(board, contract, poses) if len(ids) > 1]
    quality = {ref: 0.0 for ids in families for ref in ids}
    if not quality:
        return 1.0
    boxes = _boxes(board, poses)
    for axis, ids in _bands(families, boxes):
        edges = [boxes[ref][1 - axis] for ref in ids]
        gaps = _glue(boxes, ids, axis)
        spread = max(edges) - min(edges)
        deviation = max(gaps) - min(gaps) + max(0, _MIN_GAP - min(gaps))
        value = 1 / (1 + (spread + deviation) / _BAND)
        for ref in ids:
            quality[ref] = max(quality[ref], value)
    return mean(quality.values())


def _align(plan, boxes, ids, axis):
    cross = 1 - axis
    edge = mean(boxes[ref][cross] for ref in ids)
    baseline = round(edge * 20) / 20
    gaps = _glue(boxes, ids, axis)
    glue = max(_MIN_GAP, mean(gaps))
    # Preserve the outer span, expanding symmetrically if the minimum glue requires it.
    cursor = boxes[ids[0]][axis] + (sum(gaps) - glue * len(gaps)) / 2
    offsets = {}
    for ref in ids:
        bounds = boxes[ref]
        along, across = cursor - bounds[axis], baseline - bounds[cross]
        offsets[ref] = (along, across) if axis == 0 else (across, along)
        cursor += bounds[axis + 2] - bounds[axis] + glue
    return plan.model_copy(update={"poses": [
        p.model_copy(update={"x_mm": p.x_mm + offsets[p.comp_id][0], "y_mm": p.y_mm + offsets[p.comp_id][1]})
        if p.comp_id in offsets else p for p in plan.poses
    ]})


def apply_tex_box_glue_alignment(board: BoardIRv2, placement: PlacementPlanV2, contract: Contractv2, *,
                                 rigid_edge_unlocks=(), scorer=None) -> PlacementPlanV2:
    """Commit a whole band only after checking geometry and each electrical cost."""
    refs = component_refs(board)
    unlocks = {refs.get(ref, ref) for ref in rigid_edge_unlocks}
    full = PlacementScorer(PlacementRequestV2(board=board, contract=contract))
    scorer = scorer or full
    families = _families(board, contract, pose_map(board, placement), unlocks)

    def metrics(plan):
        ports = evaluate_port_inversions(board, plan, contract)
        wire = full.hpwl(full.positions(plan))
        scoped = ()
        if scorer.request.target_nets is not None or scorer.request.target_endpoints:
            ports_in_scope = evaluate_port_inversions(board, plan, contract, scorer.request.target_nets,
                                                       target_endpoints=scorer.request.target_endpoints)
            scoped = (ports_in_scope.inversions, ports_in_scope.polarity_crossings,
                      scorer.hpwl(scorer.positions(plan)))
        report = audit_board_v2(board, plan, contract=contract, rigid_edge_unlocks=unlocks)
        lengths = [item.pad_geom_dist_mm for item in report.decoupling_reports]
        return (report.lexicographic_key()[0], ports.inversions, ports.polarity_crossings, wire, *scoped,
                *(d if d is not None else float("inf") for d in lengths))

    best = placement
    components = {c.id: c for c in board.components}
    base_ink = silkscreen_overlaps(components, pose_map(board, best))
    quality = optical_alignment_score(board, best, contract)
    costs = None
    for axis in (0, 1):
        boxes = _boxes(board, pose_map(board, best))
        for direction, ids in _bands(families, boxes):
            if direction != axis:
                continue
            trial = _align(best, boxes, ids, axis)
            score = optical_alignment_score(board, trial, contract)
            if score <= quality + 1e-9 or not scorer.legal(trial, unlocks):
                continue
            if silkscreen_overlaps(components, pose_map(board, trial), set(ids)) - base_ink:
                continue
            costs = costs or metrics(best)
            new = metrics(trial)
            if new[0] == 0 and all(a <= b + 1e-9 for a, b in zip(new, costs, strict=True)):
                best, quality, costs = trial, score, new
                base_ink = silkscreen_overlaps(components, pose_map(board, best))
    return best
