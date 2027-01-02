"""Read-only placement trials. No routing or PCB materialization."""
from collections import defaultdict
from copy import deepcopy
from math import floor, isfinite
from time import monotonic
from typing import Any, Literal

from pydantic import Field

from .._geometry import courtyard_world, pad_center_world
from ..eval._intent_eval import evaluate_intents
from ..eval.auditor import AuditReportV2, _placement_checks
from ..placer.cpsat_placer import CPSATPlacementEngineV2
from ..planner.placement import PlacementScorer, component_refs, fixed_components, pose_map
from ..planner.topology import evaluate_port_inversions
from ..protocol import BBox2D, PlacementPlanV2, PlacementRequestV2
from .models import _Input
from .space import _bbox

_ASSUMPTIONS = ["Placement only. HPWL uses net pad centers. Routing and routed lengths are unverified."]
_DEFECTS = ("overlap_pairs", "out_of_board_comps", "component_keepout_violations",
            "fixed_comp_violations", "board_edge_violations", "layer_policy_violations",
            "rigid_drift_violations")


class _Pose(_Input):
    comp_ref: str
    x_mm: float = Field(allow_inf_nan=False)
    y_mm: float = Field(allow_inf_nan=False)
    angle_deg: float = Field(default=0, multiple_of=90, ge=0, lt=360)
    layer: Literal["TOP", "BOTTOM"] = "TOP"


def _resolve(refs, name):
    if name not in refs:
        raise ValueError(f"Unknown component: {name}")
    return refs[name]


def _override(current, refs, entries):
    if not entries:
        raise ValueError("A non-empty pose list is required")
    updated = current.copy()
    seen = set()
    for entry in entries:
        patch = _Pose.model_validate(entry)
        key = _resolve(refs, patch.comp_ref)
        if key in seen:
            raise ValueError(f"Duplicate pose: {patch.comp_ref}")
        seen.add(key)
        updated[key] = current[key].model_copy(update=patch.model_dump(exclude_unset=True, exclude={"comp_ref"}))
    return updated


def _moved(a, b):
    return [dict(comp_ref=p.designator or i, **p.model_dump()) for i, p in sorted(b.items()) if p != a[i]]


def _decoupling(contract, positions):
    pins = defaultdict(list)
    for (comp, number, _, net), point in positions.items():
        pins[comp, number, net].append(point)

    def center(e):
        if e is None:
            return None
        if e.pad_id:
            return positions.get((e.comp_id, e.pad_number, e.pad_id, e.net))
        points = pins[e.comp_id, e.pad_number, e.net]
        return points[0] if len(points) == 1 else None

    for rule in contract.decoupling:
        a, b = center(rule.cap_endpoint), center(rule.target_endpoint)
        distance = None if a is None or b is None else a.distance(b)
        yield dict(cap_ref=rule.cap_ref, target_ic=rule.target_ic, target_pin=rule.target_pin,
                   pad_geom_dist_mm=distance, max_dist_mm=rule.max_dist_mm,
                   excess_mm=None if distance is None else max(0., distance - rule.max_dist_mm))


def _measure(scorer, poses, plan=None):
    board, contract = scorer.board, scorer.contract
    plan = plan or PlacementPlanV2(poses=list(poses.values()))
    report = AuditReportV2()
    bodies = {c.id: courtyard_world(c, poses[c.id]) for c in board.components}
    edges = _placement_checks(board, board, poses, contract, scorer.outline, scorer.cutouts, report,
                              courtyards=bodies)
    # Empty routed-net scope keeps path-dependent evaluations UNVERIFIED.
    evaluate_intents(board, contract, plan, poses, bodies, scorer.outline, report, None, set(), edges)
    positions = scorer.positions(plan)
    caps = list(_decoupling(contract, positions))
    defects = {key: getattr(report, key) for key in _DEFECTS}
    return dict(**defects, legal=scorer.legal(plan), tier0_placement_defects=report.lexicographic_key()[0],
                mating_ok=scorer.mating_legal(poses, bodies) and not report.board_edge_violations,
                edge_checks=edges, hpwl_mm=scorer.hpwl(positions), decoupling_distances=caps,
                decoupling_max_excess_mm=max((c["excess_mm"] or 0 for c in caps), default=0.),
                intent_evaluations=report.intent_evaluations)


def _rank(scorer, current, key):
    trials = []
    for angle in range(0, 360, 90):
        poses = current | {key: current[key].model_copy(update={"angle_deg": angle})}
        plan = PlacementPlanV2(poses=list(poses.values()))
        info = _measure(scorer, poses, plan)
        reasons = [name for name in _DEFECTS if info[name]]
        if not info["mating_ok"]:
            reasons.append("mating")
        if not info["legal"] and not reasons:
            reasons.append("placement_scorer")
        ports = evaluate_port_inversions(scorer.board, plan, scorer.contract)
        trials.append(dict(angle_deg=angle, legal=info["legal"], rejection_reasons=reasons,
                           hpwl_mm=info["hpwl_mm"], mating_ok=info["mating_ok"],
                           decoupling_excess_mm=sum(c["excess_mm"] or 0 for c in info["decoupling_distances"]),
                           port_inversions=ports.inversions, polarity_crossings=ports.polarity_crossings))
    trials.sort(key=lambda t: (not t["legal"], t["polarity_crossings"], t["port_inversions"],
                               t["hpwl_mm"] + t["decoupling_excess_mm"], t["angle_deg"]))
    return dict(comp_ref=current[key].designator or key, orientations=trials)


def _compare(scorer, a, b):
    first, second = _measure(scorer, a), _measure(scorer, b)
    grades = {"CONFLICTED": 0, "UNSUPPORTED": 0, "UNVERIFIED": 0, "VIOLATED": 1,
              "PARTIALLY_SATISFIED": 2, "SATISFIED": 3}
    changes = dict(improved=[], regressed=[], unchanged=[])
    for x, y in zip(first["intent_evaluations"], second["intent_evaluations"], strict=True):
        delta = grades[y.status] - grades[x.status]
        changes["improved" if delta > 0 else "regressed" if delta < 0 else "unchanged"].append(x.intent_id)
    return dict(candidate_a=first, candidate_b=second, moved_components=_moved(a, b),
                hpwl_delta_mm=second["hpwl_mm"] - first["hpwl_mm"],
                tier0_placement_defects_delta=second["tier0_placement_defects"] - first["tier0_placement_defects"],
                decoupling_max_excess_delta_mm=second["decoupling_max_excess_mm"] - first["decoupling_max_excess_mm"],
                intent_evaluations=changes)


def _cells(board, poses, bounds, step):
    """Sparse pin cells plus every cell touched by a multi-pin net envelope."""
    x, y, right, top = bounds
    if not isfinite((right-x)/step + (top-y)/step) or (1+(right-x)/step)*(1+(top-y)/step) > 250_000:
        raise ValueError("Grid too large. Increase grid_step_mm or narrow bbox.")
    pins, nets = defaultdict(list), defaultdict(list)
    crossings = defaultdict(int)

    def index(px, py):
        return floor((px-x)/step), floor((py-y)/step)

    for comp in board.components:
        for pad in comp.pads:
            point = pad_center_world(pad, poses[comp.id])
            if x <= point.x < right and y <= point.y < top:
                pins[index(point.x, point.y)].append(comp.designator or comp.id)
            if pad.net:
                nets[pad.net].append((point.x, point.y))
    for points in nets.values():
        if len(points) < 2:
            continue
        xs, ys = zip(*points)
        i, j = index(max(x, min(xs)), max(y, min(ys)))
        u, v = index(min(right, max(xs)), min(top, max(ys)))
        for col in range(i, u+1):
            for row in range(j, v+1):
                if x+col*step < right and y+row*step < top:
                    crossings[col, row] += 1
    cells = []
    for key in pins.keys() | crossings.keys():
        left, bottom = x+key[0]*step, y+key[1]*step
        count, demand = len(pins[key]), crossings[key]
        cells.append(dict(bbox=[left, bottom, min(right, left+step), min(top, bottom+step)],
                          pin_count=count, crossing_nets=demand, demand_score=count+demand,
                          hot_components=sorted(set(pins[key]))))
    return sorted(cells, key=lambda c: (-c["demand_score"], c["bbox"]))


class PlacementEvalMixin:
    def evaluate_placement(self, mode, comp_refs=None, poses=None, candidate_a=None, candidate_b=None,
                           draft=None, bbox=None, time_budget_s=.8, grid_step_mm=2., cursor=None, limit=20):
        session = self.session
        board, contract, previous = deepcopy((session.board, session.contract, session.placement))
        receipts = []
        if draft is not None:
            from .intent import compile_draft

            validation, contract = compile_draft(session, draft)
            receipts = validation["receipts"]
            if not validation["valid"] or any(r["status"] == "CONFLICTED" for r in receipts):
                return self.result(validation, status="error", evidence_level="UNVERIFIED")
        refs = component_refs(board)
        current = pose_map(board, previous)
        selected = list(dict.fromkeys(_resolve(refs, ref) for ref in comp_refs or []))
        window = BBox2D.from_bounds(_bbox(bbox).bounds) if bbox is not None else None
        request = PlacementRequestV2(board=board, contract=contract, previous_placement=previous,
                                     mode="optimize", time_budget_s=min(time_budget_s, 5.), local_window=window)
        scorer = PlacementScorer(request)
        if mode == "rank_orientations":
            if comp_refs is None:
                fixed = fixed_components(board, contract)
                selected = [c.id for c in sorted(board.components, key=lambda c: (-len(c.pads), c.id))
                            if len(c.pads) > 1 and c.id not in fixed and scorer.rotation_allowed([c.id])]
            page = self.page(selected, cursor, limit, "rankings", assumptions=_ASSUMPTIONS)
            page.data["rankings"] = [_rank(scorer, current, key) for key in page.data["rankings"]]
            return page
        if mode == "congestion":
            bounds = window.bounds if window else scorer.outline.bounds if scorer.outline is not None else None
            if not bounds:
                raise ValueError("Provide bbox for a board without an outline")
            trial = _override(current, refs, poses) if poses is not None else current
            return self.page(_cells(board, trial, bounds, grid_step_mm), cursor, limit, "cells",
                             evidence_level="HEURISTIC_ESTIMATE",
                             assumptions=["Pin count plus intersecting multi-pin net bounding boxes. "
                                          "No layer capacity, obstacle or routing model."])
        if mode == "compare":
            a = _override(current, refs, candidate_a) if candidate_a is not None else current
            b = _override(current, refs, candidate_b if candidate_b is not None else poses)
            return self.result(_compare(scorer, a, b), assumptions=_ASSUMPTIONS)

        before = scorer.hpwl(scorer.positions(previous))
        if mode == "preview_pose":
            trial = _override(current, refs, poses)
            data = _measure(scorer, trial)
            data.update(receipts=receipts, hpwl_before_mm=before, hpwl_delta_mm=data["hpwl_mm"]-before,
                        moved_components=_moved(current, trial))
            return self.result(data, assumptions=_ASSUMPTIONS)

        # Preserve the original baseline for independent verification of the solver's output.
        solve = request.model_copy(deep=True)
        if comp_refs is not None:
            for c in solve.board.components:
                if c.id not in selected:
                    p = current[c.id]
                    c.x_mm, c.y_mm, c.angle_deg = p.x_mm, p.y_mm, p.angle_deg
                    c.layer, c.layer_id = p.layer, 1 if p.layer == "TOP" else 2
                    c.locked = True
        started = monotonic()
        unknowns = []
        try:
            plan = CPSATPlacementEngineV2().place(solve)
            trial = pose_map(board, plan)
            if comp_refs is not None and any(trial[i] != current[i] for i in current if i not in selected):
                raise ValueError("Sketch moved a component outside the requested focus")
            if monotonic()-started > time_budget_s or any("UNKNOWN" in w for w in plan.warnings):
                unknowns.append("preview_sketch_budget_exhausted")
        except (ValueError, RuntimeError, TimeoutError) as exc:
            trial = current
            plan = PlacementPlanV2(poses=list(current.values()), warnings=[str(exc)])
            unknowns.extend(["preview_sketch_budget_exhausted", "current_placement_returned"])
        data = _measure(scorer, trial, plan)
        if not data["legal"] and not unknowns:
            unknowns.append("preview_sketch_budget_exhausted")
        metrics = dict(frozen_comp_ids=[], unfrozen_comp_ids=[]) | plan.metrics
        metrics["global_infeasibility_proven"] = False

        # Lightweight channel congestion summary when budget allows
        channel_congestion: dict[str, Any]
        if monotonic() - started < time_budget_s * 0.85 and scorer.outline is not None:
            try:
                from ..planner.channel_graph import build_channel_graph, price_channel_congestion
                cg = build_channel_graph(board, plan, contract, pitch_mm=max(2.0, grid_step_mm))
                pricing = price_channel_congestion(cg, iterations=2)
                overflows = [ld for ld in pricing.loads if ld.overflow_mm > 1e-6]
                max_ratio = max(
                    (ld.demand_mm / ld.capacity_mm for ld in pricing.loads if ld.capacity_mm > 1e-6),
                    default=0.0,
                )
                congested_regions = [
                    {
                        "layer_id": layer_id,
                        "bbox": list(reg.bounds),
                        "price": round(price, 4),
                    }
                    for layer_id, entries in sorted(pricing.priced_regions.items())
                    for reg, price in entries[:5]
                ][:10]
                channel_congestion = {
                    "skipped": False,
                    "diagnostic": pricing.diagnostic,
                    "overflow_corridors": len(overflows),
                    "max_congestion_ratio": round(max_ratio, 4),
                    "congested_regions": congested_regions,
                }
            except Exception:
                # Fallback to lightweight grid congestion estimate
                cells = _cells(board, trial, scorer.outline.bounds, max(2.0, grid_step_mm))
                top_cells = cells[:5]
                channel_congestion = {
                    "skipped": False,
                    "diagnostic": "grid_fallback",
                    "overflow_corridors": sum(1 for c in cells if c["crossing_nets"] >= 4),
                    "max_congestion_ratio": round(max((c["demand_score"] / 4.0 for c in top_cells), default=0.0), 4),
                    "congested_regions": [{"bbox": c["bbox"], "demand_score": c["demand_score"]} for c in top_cells],
                }
        else:
            channel_congestion = {
                "skipped": True,
                "reason": "time_budget_exhausted" if scorer.outline is not None else "missing_outline",
                "overflow_corridors": 0,
                "max_congestion_ratio": None,
                "congested_regions": [],
            }
            if scorer.outline is not None:
                unknowns.append("channel_congestion_skipped_budget")

        data.update(receipts=receipts, hpwl_before_mm=before, hpwl_after_mm=data["hpwl_mm"],
                    hpwl_delta_mm=data["hpwl_mm"]-before, moved_components=_moved(current, trial),
                    metrics=metrics, warnings=plan.warnings, global_infeasibility_proven=False,
                    channel_congestion=channel_congestion)
        return self.result(data, evidence_level="MODEL_BASED_ESTIMATE", assumptions=_ASSUMPTIONS,
                           unknowns=unknowns)
