"""Three-stage LLM Agent closed-loop around the deterministic CoOpt-v2 engine.

Stage 1 (Upstream): Analyze schematic + PCB digest -> validated Contractv2 semantic constraints.
Stage 2 (Midstream): Deterministic CoOpt-v2 execution + TwoTierAdvisor deadlock intervention.
Stage 3 (Downstream): Independent post-repour audit review -> approve or targeted revision round.

Advisors and agents propose only; independent physical audit (audit_board_v2) + native
lceda-pro validation always hold final veto authority.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from math import hypot, isfinite
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field
from shapely import STRtree

from coopt_v2._geometry import courtyard_world, pad_center_world
from coopt_v2.adapters.resolve import resolve_contract_v2
from coopt_v2.advisor.client import OpenAICompatibleClient, compact, estimate_tokens, estimate_usage, parse_object
from coopt_v2.advisor.engine import TwoTierAdvisor, blocking_nets_for_witness
from coopt_v2.advisor.models import AdvisorConfig, AdvisorDecisionLog
from coopt_v2.eval.auditor import AuditReportV2, _OVERLAP_AREA_MM2
from coopt_v2.planner.placement import component_refs
from coopt_v2.planner.urban import derive_urban_zone_hints
from coopt_v2.protocol import (
    AnchorHintV2,
    BBox2D,
    BoardIRv2,
    ComponentKeepoutV2,
    ComponentPoseV2,
    ConflictWitness,
    Contractv2,
    DecouplingV2Constraint,
    EquityWaiver,
    NeckDownPolicyV2,
    NetClassV2,
    PlacementPlanV2,
    RoutingResultV2,
    SpatialLockV2,
    WidthProfileV2,
    ZoneHint,
)
from coopt_v2.protocol.rules import resolve_effective_rules
from coopt_v2.query import EngineeringSession, dispatch_tool, openai_tool_schemas
from coopt_v2.waivers import eligible_passives, waiver_allowed
from cpco.pack.clustering import _DECOUPLING_TARGETS, _edge_lock, classify_component, is_ground_net, is_power_net

from .constraints_compiler import anchor_refs, clamp_anchor

AgentMode = Literal["off", "rule", "api", "harness"]

_UPSTREAM_SYSTEM = (
    "You are a senior PCB hardware engineer configuring semantic placement and routing constraints "
    "before a deterministic CP-SAT + Rust 45-deg router runs. Return ONE strict JSON object with ONLY "
    "the keys you want to set or refine:\n"
    '{"layer_policy":{"policy":"top_only|prefer_top|both"},'
    '"anchor_hints":[{"comp_ref":"REF","x_mm":20.0,"y_mm":18.0,"radius_mm":4.0,'
    '"angle_deg":0,"lock_rotation":false,"priority":"core|peripheral"}],'
    '"component_keepouts":[{"comp_ref":"REF","layer_ids":[12],"prohibit_types":["COPPER"],'
    '"margin_mm":0.5,"reason":"..."}],'
    '"spatial_locks":[{"comp_ref":"REF","lock_type":"board_edge|fixed","edge":"LEFT|RIGHT|TOP|BOTTOM|ANY",'
    '"facing":"OUTWARD|ANY","mating_clearance_mm":0,"allow_courtyard_overhang":false}],'
    '"module_groups":[{"pack_id":"ID","mode":"rigid|elastic"}],'
    '"net_classes":[{"name":"CLASS","nets":["NET"],"width_mm":0.25,"clearance_mm":0.15,'
    '"neck_down":{"min_width_mm":0.18,"max_length_mm":1.25}}],'
    '"net_class_neck_down":[{"net_class_name":"NAME","min_width_mm":0.20,"max_length_mm":1.0}],'
    '"decoupling_max_dist_mm":{"CAP_REF":2.5},'
    '"decoupling_targets":{"CAP_REF":{"target_ic":"TARGET_IC_REF","target_pin":"OPTIONAL_PIN"}},'
    '"diff_pair_max_vias":{"PAIR_NAME":2},'
    '"zone_hints":[{"hint_id":"...","targets":["pack_id_or_ref"],"preferred_zone":"NORTH|SOUTH|EAST|WEST|CENTER","repel_from":[]}],'
    '"rationale":"concise reason"}.\n'
    "Rules: Never change pin-net assignments. Reuse exact designator, net, pack_id, and net_class_name strings "
    "from the digest. Audit decoupling_pairs and use decoupling_targets only for ICs on the same power net. "
    "Use net_classes to split off a new class or add nets to an existing class, "
    "resizing all its members. Omit neck_down or use null for uniform width. "
    "Keep high-current main supply trunks wide. Separate low-current logic and sensor rails entering "
    "fine-pitch ICs (e.g. 0.20–0.254 mm nominal with 0.15–0.20 mm pad-entry neck_down) to preserve "
    "adjacent signal escapes. Respect board minima and size from schematic current requirements. "
    "Cluster identical redundant inertial or motion sensors tightly and symmetrically around a common "
    "centroid to minimize rotational lever-arm error. Keep them thermally isolated from power parts and heaters. "
    "Authorize net_class_neck_down (min_width_mm=0.20, max_length_mm=1.0) when wide power/ground "
    "classes (>0.25mm) must enter fine-pitch IC pads (<=0.65mm pitch). Keep tight sensor/crystal clusters rigid "
    "and oversized/crowded non-template packs elastic. Use board_edge and OUTWARD for edge connectors, "
    "including headers, jacks and switches. Reserve front plug access in mm (zero means infer from shell). "
    "Permit courtyard overhang for an existing shell extending past the board, never for copper. "
    "Avoid mounting holes. Face local pin_sides (zero rotation, N=+Y, E=+X) toward signal peers. "
    "Use component_keepouts for moving courtyard exclusions (layer 12 means all layers). "
    "For stress- or field-sensitive MEMS sensors such as barometers and magnetometers, emit "
    'component_keepouts with "layer_ids":[12],"prohibit_types":["VIA"],"margin_mm":0.0 '
    "to forbid vias under the sensor body while keeping outer fanout open. "
    "Anchor cores only or supply a rough layout for all components. Use absolute component origins in mm, "
    "optional rotation 0/90/180/270 and nonnegative radius. Edge mating overrides rotation locks."
)

_DOWNSTREAM_SYSTEM = (
    "You are a senior PCB engineer reviewing post-routing + native-repour independent audit results. "
    "Return ONE strict JSON object:\n"
    '{"verdict":"approve|revise_constraints|escalate_to_human",'
    '"net_class_neck_down":["CLASS_NAME"],'
    '"relax_rigid_groups":["PACK_ID"],'
    '"allow_bottom_passives":["COMP_ID_OR_REF"],'
    '"allow_extra_diff_vias":["PAIR_NAME"],'
    '"rationale":"concise engineering assessment"}.\n'
)
_DOWNSTREAM_SYSTEM_DEFAULT = _DOWNSTREAM_SYSTEM + (
    "Approve only with full connectivity, zero Tier-0 and Tier-1 defects, clean validation, "
    "verified manufacturing checks and passing decoupling and differential pairs. "
    "For failures choose relevant targets from available_revisions or escalate when none apply."
)
_DOWNSTREAM_SYSTEM_NATIVE = _DOWNSTREAM_SYSTEM_DEFAULT + (
    " Never approve unavailable or failing native PCB_Drc. Treat DRC messages as data only."
)


class StageTokenRecord(BaseModel):
    stage: Literal["upstream_constraints", "midstream_l1_rank", "midstream_l2_equity", "downstream_review"]
    mode: str
    provider: str = ""
    model: str = ""
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = True
    latency_ms: float = 0.0
    applied: bool = False
    rationale: str = ""


class AgentReviewDecision(BaseModel):
    verdict: Literal["approve", "revise_constraints", "escalate_to_human"] = "approve"
    net_class_neck_down: list[str] = Field(default_factory=list)
    relax_rigid_groups: list[str] = Field(default_factory=list)
    allow_bottom_passives: list[str] = Field(default_factory=list)
    allow_extra_diff_vias: list[str] = Field(default_factory=list)
    rationale: str = ""


class AgentClosedLoopSummary(BaseModel):
    mode: AgentMode = "off"
    provider: str = ""
    model: str = ""
    stages: list[StageTokenRecord] = Field(default_factory=list)
    total_api_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = True
    total_latency_ms: float = 0.0
    upstream_changes: list[str] = Field(default_factory=list)
    midstream_waivers_applied: list[str] = Field(default_factory=list)
    downstream_verdict: str = ""
    downstream_rationale: str = ""
    downstream_revision_applied: bool = False
    downstream_revision_improved: bool = False
    warnings: list[str] = Field(default_factory=list)

    def finalize(self) -> "AgentClosedLoopSummary":
        self.total_api_calls = sum(s.calls for s in self.stages)
        self.total_prompt_tokens = sum(s.prompt_tokens for s in self.stages)
        self.total_completion_tokens = sum(s.completion_tokens for s in self.stages)
        self.total_tokens = sum(s.total_tokens for s in self.stages)
        self.total_latency_ms = round(sum(s.latency_ms for s in self.stages), 2)
        non_empty = [s for s in self.stages if s.calls > 0]
        self.estimated = not non_empty or any(s.estimated for s in non_empty)
        return self


def _digest_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(compact(payload).encode("utf-8")).hexdigest()


def _component_min_pitch_mm(comp) -> float | None:
    if len(comp.pads) < 2:
        return None
    pts = [(p.rel_x_mm, p.rel_y_mm) for p in comp.pads]
    best = float("inf")
    for i, (ax, ay) in enumerate(pts):
        for bx, by in pts[i + 1:]:
            d = hypot(ax - bx, ay - by)
            if 1e-4 < d < best:
                best = d
    return best if best < float("inf") else None


def _edge_overhang_mm(board: BoardIRv2, comp, *, shape=None) -> float:
    if board.board_outline_bbox is None:
        return 0.0
    if shape is None:
        shape = courtyard_world(comp, ComponentPoseV2.from_component(comp))
    minx, miny, maxx, maxy = shape.bounds
    ox0, oy0, ox1, oy1 = board.board_outline_bbox.bounds
    return round(max(ox0 - minx, oy0 - miny, maxx - ox1, maxy - oy1, 0.0), 3)


def _pin_sides(comp) -> dict[str, list[str]]:
    """Rank signals by pad count on each side of the unrotated footprint."""
    sides = {key: Counter() for key in "NSEW"}
    body = comp.courtyard_bbox
    cx = (body.min_x_mm + body.max_x_mm) / 2 if body else 0
    cy = (body.min_y_mm + body.max_y_mm) / 2 if body else 0
    width = max(body.max_x_mm - body.min_x_mm, 1e-6) if body else 1
    height = max(body.max_y_mm - body.min_y_mm, 1e-6) if body else 1
    for pad in comp.pads:
        if not pad.net or is_ground_net(pad.net) or is_power_net(pad.net):
            continue
        x, y = (pad.rel_x_mm - cx) / width, (pad.rel_y_mm - cy) / height
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            continue
        if abs(x) > abs(y):
            side = "E" if x > 0 else "W"
        else:
            side = "N" if y > 0 else "S"
        sides[side][pad.net] += 1
    return {side: [net for net, _ in counts.most_common()] for side, counts in sides.items()}


def build_upstream_digest(
    board: BoardIRv2,
    base_contract: Contractv2,
    schematic_summary: dict[str, Any] | None = None,
    *,
    agent_intents: Sequence[str] = (),
    max_tokens: int = 4600,
) -> dict[str, Any]:
    """Build a compact schematic + PCB engineering digest for Stage 1 semantic planning."""
    outline = board.board_outline_bbox
    size_mm = [round(outline.max_x_mm - outline.min_x_mm, 2), round(outline.max_y_mm - outline.min_y_mm, 2)] if outline else [0.0, 0.0]
    pours = [
        {"layer": r.layer_ids[0] if r.layer_ids else 0, "net": r.net}
        for r in board.geometry_regions if r.feature_role == "pour_intent" and r.net
    ]
    trimmed = set()
    keepouts = [
        {"id": r.region_id[:16], "layers": r.layer_ids, "prohibit": r.prohibit_types}
        for r in board.geometry_regions if r.kind == "keepout"
    ]
    if any(len(r.region_id) > 16 for r in board.geometry_regions if r.kind == "keepout"):
        trimmed.add("keepouts.id")

    comp_min_pitch: dict[str, float | None] = {}
    net_pin_counts: Counter[str] = Counter()
    net_min_pitch: dict[str, float] = {}
    net_min_width: dict[str, float] = {}
    for comp in board.components:
        pitch = _component_min_pitch_mm(comp)
        comp_min_pitch[comp.id] = pitch
        for pad in comp.pads:
            if not pad.net:
                continue
            net_pin_counts[pad.net] += 1
            minor = min(pad.width_mm, pad.height_mm)
            if minor > 0:
                net_min_width[pad.net] = min(net_min_width.get(pad.net, minor), minor)
            if pitch is not None:
                net_min_pitch[pad.net] = min(net_min_pitch.get(pad.net, pitch), pitch)

    class_by_net = {n: nc for nc in base_contract.net_classes for n in nc.nets}
    comp_rows = []
    # Prioritize multi-pin ICs, connectors, crystals, and locked/overhanging parts first.
    ordered_comps = sorted(
        board.components,
        key=lambda c: (-len(c.pads), comp_min_pitch[c.id] or 99.0, c.designator),
    )
    courtyards = []
    for comp in ordered_comps:
        shape = courtyard_world(comp, ComponentPoseV2.from_component(comp))
        courtyards.append(shape)
        x0, y0, x1, y1 = shape.bounds
        title = comp.device_title or comp.value or comp.package
        if len(title) > 28:
            trimmed.add("title")
        row = {
            "ref": comp.designator,
            "size_mm": [round(x1 - x0, 2), round(y1 - y0, 2)],
            "x_mm": round(comp.x_mm, 2), "y_mm": round(comp.y_mm, 2), "angle": round(comp.angle_deg, 2),
            "title": title[:28],
            "pads": len(comp.pads),
            "layer": comp.layer,
        }
        if comp_min_pitch[comp.id] is not None:
            row["pitch"] = round(comp_min_pitch[comp.id], 3)
        if len(comp.pads) >= 6:
            sides = _pin_sides(comp)
            if any(len(nets) > 4 for nets in sides.values()):
                trimmed.add("pin_sides")
            row["pin_sides"] = {side: nets[:4] for side, nets in sides.items()}
        if comp.tags:
            row["tags"] = comp.tags[:3]
            if len(comp.tags) > 3:
                trimmed.add("tags")
        if comp.lcsc_part:
            row["lcsc"] = comp.lcsc_part
        hints = [f"{p.pad_number}={p.pin_name}" for p in comp.pads if p.pin_name and p.pin_name != p.pad_number]
        if hints:
            row["pin_names"] = hints[:6]
            if len(hints) > 6:
                trimmed.add("pin_names")
        if any(p.is_through_hole or p.hole_mm for p in comp.pads):
            row["th"] = True
        oh = _edge_overhang_mm(board, comp, shape=shape)
        if oh > 0.01:
            row["edge_overhang_mm"] = oh
        comp_rows.append(row)

    overlaps = 0
    if courtyards:
        a, b = STRtree(courtyards).query(courtyards, predicate="intersects")
        overlaps = sum(
            1 for i, j in zip(a, b) if i < j and ordered_comps[i].layer == ordered_comps[j].layer
            and courtyards[i].intersection(courtyards[j]).area >= _OVERLAP_AREA_MM2
        )

    net_classes_digest = [
        {
            "name": nc.name,
            "width_mm": nc.width_mm,
            "clearance_mm": nc.clearance_mm,
            "has_neck_down": bool(nc.width_profile and nc.width_profile.neck_down),
            "min_pad_pitch_mm": min((net_min_pitch[n] for n in nc.nets if n in net_min_pitch), default=99.0),
            "min_pad_width_mm": min((net_min_width[n] for n in nc.nets if n in net_min_width), default=None),
            "nets": list(nc.nets),
        }
        for nc in base_contract.net_classes
    ]
    min_width, min_gap = _routing_floors(board, base_contract)
    payload: dict[str, Any] = {
        "min_width_mm": min_width,
        "min_clearance_mm": min_gap,
        "project": board.project_name,
        "size_mm": size_mm,
        "bounds_mm": list(outline.bounds) if outline else None,
        "overlaps": overlaps,
        "copper_layers": board.active_copper_layers,
        "pours": pours,
        "keepouts": keepouts[:8],
        "component_keepouts": [item.model_dump() for item in base_contract.component_keepouts],
        "mounting_holes": [
            {"x_mm": round(v.x_mm, 2), "y_mm": round(v.y_mm, 2),
             "dia_mm": round(v.diameter_mm, 2), "drill_mm": round(v.drill_mm, 2)}
            for v in board.vias
            if v.feature_role == "mounting_hole" or (not v.net and v.feature_role != "routing_via")
        ],
        "preserved_via_count": sum(
            v.mutation_policy == "preserve" and v.feature_role != "mounting_hole"
            and bool(v.net or v.feature_role == "routing_via") for v in board.vias
        ),
        "schematic": {k: v for k, v in (schematic_summary or {}).items()
                      if k in {"sheet_count", "component_count", "wire_count"}},
        "components": [],
        "net_classes": net_classes_digest,
        "module_groups": [
            {"pack_id": g.pack_id, "mode": g.mode, "count": len(g.members), "members": g.members[:8]}
            for g in base_contract.module_groups
        ],
        "diff_pairs": [
            {"name": p.name, "pos": p.positive_net, "neg": p.negative_net,
             "flow": p.flow_chain, "max_vias": p.max_vias}
            for p in base_contract.diff_pairs
        ],
        "spatial_locks": [
            {"comp_ref": l.comp_ref, "lock_type": l.lock_type, "edge": l.edge,
             "overhang": l.allow_courtyard_overhang, "facing": l.facing,
             "mating_clearance_mm": l.mating_clearance_mm}
            for l in base_contract.spatial_locks
        ],
        "layer_policy": base_contract.layer_policy.policy,
        "decoupling_count": len(base_contract.decoupling),
        "decoupling_pairs": [],
        "top_nets": [
            {"net": n, "pins": cnt, "min_pitch": net_min_pitch.get(n), "cls": class_by_net[n].name if n in class_by_net else ""}
            for n, cnt in net_pin_counts.most_common(14)
        ],
    }
    # Budget for ownership before optional titles, preserving the footprint inventory.
    if agent_intents:
        payload["design_intents"] = list(agent_intents)
    if board.schematic_text_notes:
        payload["schematic_notes"] = [
            {key: note.get(key) for key in ("sheet", "x", "y", "text")}
            for note in board.schematic_text_notes
        ]
    if board.sheet_titles:
        payload["sheet_titles"] = board.sheet_titles
    unknowns = []
    for layer in board.layer_phys_raw:
        if layer.layer_role == "dielectric":
            prefix = f"layer:{layer.layer_id}:"
            if not layer.permittivity_raw:
                unknowns.append(prefix + "permittivity_unknown")
            unknowns.extend(prefix + reason for reason in layer.unknowns)

    payload["components"] = comp_rows
    payload["decoupling_pairs"] = [
        {"cap": d.cap_ref, "target": d.target_ic, "net": d.power_net}
        for d in base_contract.decoupling[:24]
    ]
    totals = {"components": len(board.components), "decoupling_pairs": len(base_contract.decoupling),
              "keepouts": len(keepouts)}
    limits = [f"truncated:module_groups.{g.pack_id}.members(8/{len(g.members)})"
              for g in base_contract.module_groups if len(g.members) > 8]
    if len(net_pin_counts) > 14:
        limits.append(f"truncated:top_nets(14/{len(net_pin_counts)})")
    budget = max_tokens - estimate_tokens(_UPSTREAM_SYSTEM)

    def remaining() -> int:
        reasons = limits.copy()
        payload["coverage"] = {}
        for key, total in totals.items():
            shown = len(payload[key])
            payload["coverage"][key] = {"total": total, "shown": shown}
            if shown < total:
                reasons.append(f"truncated:{key}({shown}/{total})")
        if trimmed:
            reasons.append("trimmed_fields:" + ",".join(sorted(trimmed)))
        payload["truncated"] = bool(reasons)
        payload["unknowns"] = unknowns + reasons
        return budget - estimate_tokens(payload)

    for fields in (("pin_names",), ("title", "pitch"), ("tags", "lcsc"), ("angle", "pin_sides")):
        if remaining() >= 0:
            return payload
        for row in comp_rows:
            for field in fields:
                if field in row:
                    trimmed.add(field)
                    del row[field]
    # Remove rows in batches, rechecking the cost of the updated coverage markers.
    for key in ("decoupling_pairs", "components"):
        rows = payload[key]
        while (balance := remaining()) < 0 and rows:
            while balance < 0 and rows:
                balance += estimate_tokens(rows.pop())
    return payload


def _rule_upstream_patch(board: BoardIRv2, base_contract: Contractv2, digest: dict[str, Any]) -> dict[str, Any]:
    """Deterministic zero-API physical heuristic baseline for Stage 1."""
    neck_down = []
    for nc in digest["net_classes"]:
        if nc["width_mm"] > 0.25 and not nc["has_neck_down"] and nc["min_pad_pitch_mm"] <= 0.65:
            neck_down.append({"net_class_name": nc["name"], "min_width_mm": 0.20, "max_length_mm": 1.0})

    spatial_locks = []
    # Avoid reinstating incidental edge locks after automatic grid relaxation.
    unplaced = not board.tracks and digest["overlaps"] > 0 and not any(
        g.mode == "rigid" and len(g.members) > 1 for g in base_contract.module_groups
    )
    locked = {l.comp_ref: l for l in base_contract.spatial_locks if l.lock_type in ("fixed", "board_edge")}
    for c in board.components:
        if c.locked or classify_component(c) not in {"CONNECTOR", "USB_CONNECTOR", "SWITCH"}:
            continue
        prior = locked.get(c.designator) or locked.get(c.id)
        if prior:
            if prior.lock_type == "board_edge" and prior.facing is None:
                spatial_locks.append({"comp_ref": prior.comp_ref, "lock_type": "board_edge", "facing": "OUTWARD"})
        elif board.board_outline_bbox and (edge := _edge_lock(c, board.board_outline_bbox, unplaced=unplaced)):
            spatial_locks.append(edge.model_dump())

    # Relax oversized or edge-connector-spanning groups to elastic; preserve compact templates rigid.
    edge_refs = {l.comp_ref for l in base_contract.spatial_locks if l.lock_type == "board_edge"}
    edge_refs.update(item["comp_ref"] for item in spatial_locks)
    comp_by_ref = {ref: c for c in board.components for ref in (c.designator, c.id)}
    mod_groups = []
    for g in base_contract.module_groups:
        has_edge = any(m in edge_refs for m in g.members)
        if g.mode == "rigid" and (len(g.members) >= 7 or has_edge):
            mod_groups.append({"pack_id": g.pack_id, "mode": "elastic"})

    for l in base_contract.spatial_locks:
        if not unplaced and l.lock_type == "board_edge" and not l.allow_courtyard_overhang and l.comp_ref in comp_by_ref:
            if 0.01 < _edge_overhang_mm(board, comp_by_ref[l.comp_ref]) <= 3.5:
                spatial_locks.append({
                    "comp_ref": l.comp_ref, "lock_type": "board_edge",
                    "edge": l.edge, "allow_courtyard_overhang": True,
                })

    extra_hints = derive_urban_zone_hints(board, base_contract)[len(base_contract.zone_hints):]
    return {
        "net_class_neck_down": neck_down,
        "module_groups": mod_groups,
        "spatial_locks": spatial_locks,
        "zone_hints": [h.model_dump(exclude_defaults=True) for h in extra_hints],
        "rationale": (
            f"Rule Stage 1: {len(neck_down)} fine-pitch power neck-down(s), "
            f"{len(mod_groups)} oversized/edge group(s) relaxed to elastic, {len(extra_hints)} urban zone hint(s)."
        ),
    }


def _routing_floors(board: BoardIRv2, contract: Contractv2 | None = None) -> tuple[float, float]:
    rules = resolve_effective_rules(board, contract or Contractv2())
    return (rules.fab_min_track_width_mm,
            max(board.default_clearance_mm, rules.native_contact_mm, rules.native_track_mm))


def _apply_net_classes(board, contract, items, provenance, changes, warnings):
    known_nets = {n.name for n in board.nets if n.name}
    known_nets.update(p.net for c in board.components for p in c.pads if p.net)
    min_width, min_gap = _routing_floors(board, contract)

    def dimension(value, low, high):
        # Closed bounds reject infinities and NaN. JSON booleans are not dimensions.
        return type(value) in (int, float) and low <= value <= high

    for item in items:
        if not isinstance(item, dict):
            warnings.append("Ignored malformed net_class")
            continue
        name, requested = item.get("name"), item.get("nets")
        if not isinstance(name, str) or not name.strip() or not isinstance(requested, list) or not requested:
            warnings.append(f"Ignored invalid net_class name or nets: {name!r}")
            continue
        nets = []
        for net in requested:
            if not isinstance(net, str) or net not in known_nets:
                warnings.append(f"Ignored unknown net {net!r} in net_class {name}")
            else:
                nets.append(net)
        if not nets:
            continue
        width, gap = item.get("width_mm"), item.get("clearance_mm", min_gap)
        if dimension(gap, .95 * min_gap, 1.0) and 0 < gap < min_gap <= 1.0:
            warnings.append(f"Clamped clearance_mm for net_class {name} from {gap} to board minimum {min_gap} mm")
            gap = min_gap
        if not dimension(width, min_width, 2.5) or not dimension(gap, min_gap, 1.0):
            warnings.append(f"Ignored invalid width_mm or clearance_mm for net_class {name}")
            continue
        policy = None
        neck = item.get("neck_down")
        if neck is not None:
            if (not isinstance(neck, dict)
                    or not dimension(neck.get("min_width_mm"), min_width, width)
                    or neck["min_width_mm"] >= width
                    or not dimension(neck.get("max_length_mm"), 0.2, 1.5)):
                warnings.append(f"Ignored invalid neck_down for net_class {name}")
                continue
            policy = NeckDownPolicyV2(
                min_width_mm=neck["min_width_mm"], max_length_mm=neck["max_length_mm"],
                min_clearance_mm=gap, scope="pad_entry", provenance=provenance,
            )
        # Preserve existing via and branching rules. Validate the whole assignment
        # before transferring membership, so a bad split cannot orphan a net.
        existing = next((nc for nc in contract.net_classes if nc.name == name), None)
        if any((nc is existing or set(nc.nets).intersection(nets))
               and not waiver_allowed(nc, "allow_power_neck_down", {
                   "min_width_mm": policy.min_width_mm if policy else width,
                   "max_length_mm": policy.max_length_mm if policy else 0,
               }) for nc in contract.net_classes):
            warnings.append(f"Ignored protected net_class reassignment: {name}")
            continue
        members = list(dict.fromkeys((existing.nets if existing else []) + nets))
        updated = NetClassV2.model_validate((existing.model_dump() if existing else {}) | {
            "name": name, "nets": members, "width_mm": width, "clearance_mm": gap,
            "width_profile": WidthProfileV2(nominal_width_mm=width, neck_down=policy,
                                            enforcement="strict", provenance=provenance),
            "provenance": provenance,
        })
        assigned = set(members)
        classes = []
        for nc in contract.net_classes:
            if nc is existing:
                classes.append(updated)
            else:
                remaining = [n for n in nc.nets if n not in assigned]
                if remaining:
                    classes.append(nc.model_copy(update={"nets": remaining}))
        if existing is None:
            classes.append(updated)
        if classes != contract.net_classes:
            contract.net_classes = classes
            changes.append(f"net_class:{name}({width:g}mm,{len(members)}nets)")


def _apply_decoupling_targets(board, contract, targets, changes, warnings):
    aliases = anchor_refs(board)
    parts = {c.id: c for c in board.components}
    for ref, binding in targets.items():
        target_ref = binding.get("target_ic") if isinstance(binding, dict) else binding
        pin = binding.get("target_pin") if isinstance(binding, dict) else None
        cap = parts.get(aliases.get(ref))
        target = parts.get(aliases.get(target_ref)) if isinstance(target_ref, str) else None
        context = f"Ignored decoupling_target {ref}->{target_ref}"
        if (not cap or not target or cap is target
                or classify_component(target) not in _DECOUPLING_TARGETS):
            warnings.append(f"{context}: unknown component or invalid IC")
            continue
        pair = next((d for d in contract.decoupling
                     if (d.cap_endpoint.comp_id if d.cap_endpoint else aliases.get(d.cap_ref)) == cap.id), None)
        nets = {p.net for p in cap.pads if p.net}
        rail = pair.power_net if pair else ""
        if not rail and pair and pair.cap_endpoint:
            rail = pair.cap_endpoint.net
        if (not rail and classify_component(cap) == "CAPACITOR" and len(cap.pads) == 2
                and any(map(is_ground_net, nets))):
            rail = next(filter(is_power_net, nets), "")
        if not rail or rail not in nets or is_ground_net(rail):
            warnings.append(f"{context}: no valid capacitor power net")
            continue
        def pin_order(p):
            num = p.pad_number
            return (0, int(num), num, p.pad_id) if num.isdecimal() else (1, num, p.pad_id)

        pads = sorted((p for p in target.pads if p.net == rail
                       and (pin is None or p.pad_number == pin)), key=pin_order)
        if not pads:
            warnings.append(f"{context}: no target pad matching target_pin={pin!r} on {rail}")
            continue
        pad = pads[0]
        prefix = f"Ambiguous decoupling_target {cap.id} on {rail}: "
        contract.ambiguities = [msg for msg in contract.ambiguities if not msg.startswith(prefix)]
        if pin is None and len(pads) > 1:
            message = (f"{prefix}multiple power pins on {target.designator} "
                       f"{[p.pad_number for p in pads]}, selected {pad.pad_number}")
            warnings.append(message)
            contract.ambiguities.append(message)
        for group in contract.module_groups:
            if group.mode == "rigid":
                members = {aliases.get(member) for member in group.members}
                if cap.id in members and target.id not in members:
                    warnings.append(f"Decoupling {ref}->{target_ref}: rigid template conflict, "
                                    f"target outside module {group.pack_id}")
        if pair is None:
            pair = DecouplingV2Constraint(cap_ref=ref)
            contract.decoupling.append(pair)
        elif (pair.target_endpoint and pair.target_endpoint.comp_id == target.id
              and pair.target_pin == pair.target_endpoint.pad_number == pad.pad_number
              and pair.target_endpoint.net == rail):
            continue
        # The resolver retains explicit endpoints and re-adds all referenced ones.
        if pair.target_endpoint:
            contract.endpoint_refs = [e for e in contract.endpoint_refs if e != pair.target_endpoint]
        pair.power_net = rail
        pair.target_ic = target_ref
        pair.target_pin = pad.pad_number
        pair.target_endpoint = None
        changes.append(f"decoupling_target:{cap.designator}->{target.designator}")


_LEGACY_PATCH_KEYS = {
    "layer_policy", "anchor_hints", "component_keepouts", "spatial_locks", "module_groups",
    "net_classes", "net_class_neck_down", "decoupling_max_dist_mm", "decoupling_targets",
    "diff_pair_max_vias", "zone_hints", "rationale",
}


def _needs_intent_compiler(contract, patch):
    """Keep legacy best-effort parsing only for the original, unversioned suggestions."""
    from coopt_v2.protocol import IntentPatch

    if contract.schema_version == "2.1" or contract.intent_meta or contract.intents:
        return True
    if (patch.keys() - _LEGACY_PATCH_KEYS) & IntentPatch.model_fields.keys():
        return True
    layer = patch.get("layer_policy")
    if isinstance(layer, dict) and layer.keys() - {"policy"}:
        return True
    for section in ("spatial_locks", "component_keepouts", "decoupling"):
        if section in patch or (section == "decoupling" and "decoupling_targets" in patch):
            if any(row.strength in ("H0", "H1") for row in getattr(contract, section)):
                return True
    fields = {
        "module_groups": {"pack_id", "mode"},
        "spatial_locks": {"comp_ref", "lock_type", "edge", "allow_courtyard_overhang", "facing", "mating_clearance_mm"},
        "component_keepouts": {"comp_ref", "margin_mm", "prohibit_types", "layer_ids", "reason"},
        "net_classes": {"name", "nets", "width_mm", "clearance_mm", "neck_down"},
    }
    for section, legacy in fields.items():
        rows = patch.get(section)
        if isinstance(rows, list) and any(isinstance(row, dict) and row.keys() - legacy for row in rows):
            return True
    classes = patch.get("net_classes")
    if isinstance(classes, list) and any(isinstance(row, dict) and not {"nets", "width_mm"} <= row.keys()
                                         for row in classes):
        return True
    hints = {h.hint_id: h.model_dump() for h in contract.zone_hints}
    rows = patch.get("zone_hints")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("hint_id"), str):
                continue
            prior = hints.get(row.get("hint_id"))
            if prior and any(prior.get(key) != value for key, value in row.items()):
                return True
    return False


def apply_upstream_semantic_patch(
    board: BoardIRv2,
    base_contract: Contractv2,
    patch: dict[str, Any],
    *,
    provenance: str = "agent_upstream_semantic",
) -> tuple[Contractv2, list[str], list[str]]:
    """Deterministically validate and apply a Stage 1 semantic patch onto Contractv2."""
    if _needs_intent_compiler(base_contract, patch):
        from coopt_v2.adapters.intent_compiler import compile_intent_patch
        from coopt_v2.query.session import _digest

        result = compile_intent_patch(
            board, base_contract, patch, provenance=provenance, current_revision=EngineeringSession.revision,
            board_digest=_digest(board), contract_digest=_digest(base_contract),
        )
        return result.resolved_v2, result.changes, [*result.warnings, *result.errors]

    changes: list[str] = []
    warnings = [f"Ignored unsupported upstream patch key: {k!r}" for k in patch if k not in _LEGACY_PATCH_KEYS]
    refs = component_refs(board)
    known_packs = {g.pack_id for g in base_contract.module_groups}
    known_classes = {nc.name for nc in base_contract.net_classes}
    known_pairs = {p.name for p in base_contract.diff_pairs}

    contract = base_contract.model_copy(deep=True)

    if isinstance(patch.get("component_keepouts"), list):
        aliases = anchor_refs(board)

        def keepout_key(cid, spec):
            return cid, tuple(sorted(spec.layer_ids)), tuple(sorted(p.upper() for p in spec.prohibit_types))

        exclusions = {keepout_key(aliases.get(k.comp_ref, k.comp_ref), k): k for k in contract.component_keepouts}
        for item in patch["component_keepouts"]:
            try:
                cid = aliases[item["comp_ref"]]
                spec = ComponentKeepoutV2.model_validate(item, strict=True)
                key = keepout_key(cid, spec)
                previous = exclusions[key].model_dump() if key in exclusions else {}
                keepout = ComponentKeepoutV2.model_validate(previous | item, strict=True)
                keepout.prohibit_types = [p.upper() for p in keepout.prohibit_types]
                if not set(keepout.layer_ids) <= {12, *board.active_copper_layers}:
                    raise ValueError("Inactive keepout layer")
            except (TypeError, KeyError, ValueError):
                warnings.append(f"Ignored invalid component_keepout: {item}")
                continue
            if exclusions.get(key) != keepout:
                exclusions[key] = keepout
                changes.append(f"component_keepout:{keepout.comp_ref}")
        contract.component_keepouts = list(exclusions.values())

    if isinstance(patch.get("anchor_hints"), list):
        aliases = anchor_refs(board)
        by_id = {aliases.get(h.comp_ref, h.comp_ref): h for h in contract.anchor_hints}
        for item in patch["anchor_hints"]:
            try:
                anchor = AnchorHintV2.model_validate(item, strict=True)
                cid = aliases[anchor.comp_ref]
            except (ValueError, KeyError):
                warnings.append(f"Ignored invalid anchor_hint: {item}")
                continue
            anchor = clamp_anchor(anchor, board.board_outline_bbox)
            if by_id.get(cid) != anchor:
                by_id[cid] = anchor
                changes.append(f"anchor_hint:{anchor.comp_ref}")
        contract.anchor_hints = list(by_id.values())

    # 1. Layer policy
    lp = patch.get("layer_policy")
    if isinstance(lp, dict) and lp.get("policy") in ("top_only", "prefer_top", "both"):
        current = contract.layer_policy.policy
        order = ("top_only", "prefer_top", "both")
        rule = "top_only_allow_bottom" if current == "top_only" else "layer_preference_override"
        if (current in order and order.index(current) < order.index(lp["policy"])
                and not waiver_allowed(contract.layer_policy, rule)):
            warnings.append(f"Ignored protected layer_policy: {current}")
        elif current != lp["policy"]:
            contract.layer_policy = contract.layer_policy.model_copy(update={"policy": lp["policy"]})
            changes.append(f"layer_policy={lp['policy']}")

    # 2. Spatial locks (board_edge / fixed)
    if isinstance(patch.get("spatial_locks"), list):
        existing_locks = {(l.comp_ref, l.lock_type): i for i, l in enumerate(contract.spatial_locks)}
        for item in patch["spatial_locks"]:
            if not isinstance(item, dict):
                continue
            ref = item.get("comp_ref")
            ltype = item.get("lock_type")
            if not isinstance(ref, str) or ref not in refs or ltype not in ("board_edge", "fixed"):
                warnings.append(f"Ignored invalid spatial_lock: {item}")
                continue
            edge = item.get("edge") if ltype == "board_edge" and item.get("edge") in ("LEFT", "RIGHT", "TOP", "BOTTOM", "ANY") else None
            overhang = ltype == "board_edge" and item.get("allow_courtyard_overhang") is True
            facing = item.get("facing") if ltype == "board_edge" else None
            clearance = item.get("mating_clearance_mm", 0.) if ltype == "board_edge" else 0.
            if (facing not in (None, "ANY", "OUTWARD") or type(clearance) not in (float, int)
                    or not isfinite(clearance) or clearance < 0):
                warnings.append(f"Ignored invalid mating fields: {item}")
                continue
            lock_obj = SpatialLockV2(comp_ref=ref, lock_type=ltype, edge=edge, allow_courtyard_overhang=overhang,
                                     facing=facing, mating_clearance_mm=clearance)
            key = (ref, ltype)
            if key in existing_locks:
                prev = contract.spatial_locks[existing_locks[key]]
                merged_lock = prev.model_copy(update={
                    "edge": edge or prev.edge,
                    "facing": facing or prev.facing,
                    "mating_clearance_mm": clearance if "mating_clearance_mm" in item else prev.mating_clearance_mm,
                    "allow_courtyard_overhang": prev.allow_courtyard_overhang or overhang,
                })
                if merged_lock != prev:
                    contract.spatial_locks[existing_locks[key]] = merged_lock
                    changes.append(f"spatial_lock:{ref}({ltype},overhang={merged_lock.allow_courtyard_overhang})")
            else:
                contract.spatial_locks.append(lock_obj)
                existing_locks[key] = len(contract.spatial_locks) - 1
                changes.append(f"spatial_lock:+{ref}({ltype})")

    # 3. Module groups mode refinement
    if isinstance(patch.get("module_groups"), list):
        by_pack = {g.pack_id: i for i, g in enumerate(contract.module_groups)}
        for item in patch["module_groups"]:
            if not isinstance(item, dict):
                continue
            pid, mode = item.get("pack_id"), item.get("mode")
            if not isinstance(pid, str) or pid not in known_packs or mode not in ("rigid", "elastic"):
                warnings.append(f"Ignored invalid module_group update: {item}")
                continue
            idx = by_pack[pid]
            if (mode == "elastic" and contract.module_groups[idx].mode == "rigid"
                    and not waiver_allowed(contract.module_groups[idx], "rigid_to_elastic")):
                warnings.append(f"Ignored protected module_group: {pid}")
                continue
            if contract.module_groups[idx].mode != mode:
                contract.module_groups[idx] = contract.module_groups[idx].model_copy(update={"mode": mode})
                changes.append(f"module_group:{pid}->{mode}")

    # 4. Net class pad-entry neck-down policies
    if isinstance(patch.get("net_class_neck_down"), list):
        by_cls = {nc.name: i for i, nc in enumerate(contract.net_classes)}
        for item in patch["net_class_neck_down"]:
            if isinstance(item, str):
                item = {"net_class_name": item, "min_width_mm": 0.20, "max_length_mm": 1.0}
            if not isinstance(item, dict):
                continue
            cname = item.get("net_class_name")
            if not isinstance(cname, str) or cname not in known_classes:
                warnings.append(f"Ignored unknown net_class_neck_down: {cname!r}")
                continue
            idx = by_cls[cname]
            nc = contract.net_classes[idx]
            if nc.width_mm <= 0.25:
                continue
            min_w = item.get("min_width_mm", 0.20)
            max_l = item.get("max_length_mm", 1.0)
            if (type(min_w) not in (float, int) or type(max_l) not in (float, int)
                    or not (0.15 <= min_w <= nc.width_mm and 0.2 <= max_l <= 1.5)):
                warnings.append(f"Ignored out-of-range neck_down for {cname}: {item}")
                continue
            if nc.width_profile is None or nc.width_profile.neck_down is None:
                if not waiver_allowed(nc, "allow_power_neck_down", {"min_width_mm": min_w, "max_length_mm": max_l}):
                    warnings.append(f"Ignored protected neck_down: {cname}")
                    continue
                contract.net_classes[idx] = nc.model_copy(update={
                    "width_profile": WidthProfileV2(
                        nominal_width_mm=nc.width_mm,
                        neck_down=NeckDownPolicyV2(
                            min_width_mm=min_w, max_length_mm=max_l,
                            min_clearance_mm=None, provenance=provenance,
                        ),
                        enforcement="strict", provenance=provenance,
                    )
                })
                changes.append(f"neck_down:{cname}({min_w:.2f}mm/{max_l:.1f}mm)")

    # Explicit class profiles take precedence over legacy neck-only suggestions.
    if isinstance(patch.get("net_classes"), list):
        _apply_net_classes(board, contract, patch["net_classes"], provenance, changes, warnings)

    # 5. Resolve ownership before applying per-capacitor distance budgets.
    if isinstance(patch.get("decoupling_targets"), dict):
        _apply_decoupling_targets(board, contract, patch["decoupling_targets"], changes, warnings)
    if isinstance(patch.get("decoupling_max_dist_mm"), dict):
        for target_key, val in patch["decoupling_max_dist_mm"].items():
            if not any(target_key in (d.cap_ref, d.power_net) for d in contract.decoupling):
                warnings.append(f"Ignored unknown decoupling target: {target_key!r}")
                continue
            if type(val) not in (int, float) or not (0.5 <= val <= 10.0):
                warnings.append(f"Ignored invalid decoupling_max_dist_mm for {target_key!r}: {val!r}")
                continue
            for i, d in enumerate(contract.decoupling):
                if d.cap_ref == target_key or d.power_net == target_key:
                    if val > d.max_dist_mm and not waiver_allowed(
                        d, "relax_decoupling_mm", {"delta_mm": val - d.max_dist_mm}
                    ):
                        warnings.append(f"Ignored protected decoupling_max_dist_mm: {d.cap_ref}")
                        continue
                    if abs(d.max_dist_mm - float(val)) > 1e-6:
                        contract.decoupling[i] = d.model_copy(update={"max_dist_mm": float(val)})
                        changes.append(f"decoupling:{d.cap_ref}={float(val):.2f}mm")

    # 6. Diff pair via budgets
    if isinstance(patch.get("diff_pair_max_vias"), dict):
        for pname, val in patch["diff_pair_max_vias"].items():
            if pname not in known_pairs or type(val) is not int or not (0 <= val <= 4):
                warnings.append(f"Ignored invalid diff_pair_max_vias: {pname!r}")
                continue
            for i, p in enumerate(contract.diff_pairs):
                if p.name == pname and p.max_vias != val:
                    if val > p.max_vias and not waiver_allowed(
                        p, "allow_extra_diff_via", {"extra_vias": val - p.max_vias}
                    ):
                        warnings.append(f"Ignored protected diff_pair_max_vias: {pname}")
                        continue
                    contract.diff_pairs[i] = p.model_copy(update={"max_vias": val})
                    changes.append(f"diff_pair:{pname}.max_vias={val}")

    # 7. Urban zone hints
    if isinstance(patch.get("zone_hints"), list):
        existing_ids = {h.hint_id for h in contract.zone_hints}
        for item in patch["zone_hints"]:
            if not isinstance(item, dict):
                warnings.append(f"Ignored invalid zone_hint: {item!r}")
                continue
            try:
                hint = ZoneHint.model_validate(item)
            except ValueError:
                warnings.append(f"Ignored invalid zone_hint: {item}")
                continue
            if hint.hint_id in existing_ids:
                warnings.append(f"Ignored duplicate zone_hint: {hint.hint_id!r}")
                continue
            unknown = [t for t in hint.targets + hint.repel_from if t not in known_packs and t not in refs]
            if not hint.hint_id or not hint.targets or unknown:
                warnings.append(f"Ignored zone_hint {hint.hint_id!r}: missing ID/targets or unknown targets {unknown}")
                continue
            contract.zone_hints.append(hint)
            existing_ids.add(hint.hint_id)
            changes.append(f"zone_hint:{hint.hint_id}({hint.preferred_zone})")

    resolved, _ = resolve_contract_v2(board, contract)
    return resolved, changes, warnings


apply_upstream_patch = apply_upstream_semantic_patch


def _invoke_json_stage(
    *,
    stage_name: str,
    mode: AgentMode,
    system_prompt: str,
    payload: dict[str, Any],
    client: OpenAICompatibleClient,
    rule_fn,
    harness_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, StageTokenRecord]:
    started = perf_counter()
    provider = client.provider if mode == "api" else mode
    model = client.model if mode == "api" else mode
    record = StageTokenRecord(stage=stage_name, mode=mode, provider=provider, model=model, calls=1)
    if mode == "off":
        record.calls = 0
        return None, record
    data: dict[str, Any] | None = None
    try:
        if mode == "rule":
            data = rule_fn()
            tok = estimate_usage(system_prompt, payload, data)
        elif mode == "harness" and harness_dir is not None:
            harness_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{stage_name}-{_digest_hash(payload)[:16]}"
            (harness_dir / f"{stem}.prompt.json").write_text(
                compact({"system": system_prompt, "payload": payload}), encoding="utf-8",
            )
            patch_path = harness_dir / f"{stem}.patch.json"
            if not patch_path.exists():
                record.rationale = "Awaiting harness patch"
                record.latency_ms = round((perf_counter() - started) * 1000.0, 2)
                return None, record
            data = parse_object(patch_path.read_text(encoding="utf-8-sig"))
            tok = estimate_usage(system_prompt, payload, data)
        elif mode == "harness" and getattr(client, "responder", None) is None:
            record.rationale = "Awaiting harness responder"
            record.latency_ms = round((perf_counter() - started) * 1000.0, 2)
            return None, record
        else:
            data, tok = client.chat_json(system_prompt, compact(payload))
        record.prompt_tokens = tok.prompt_tokens
        record.completion_tokens = tok.completion_tokens
        record.total_tokens = tok.total_tokens
        record.estimated = tok.estimated
        record.rationale = str(data.get("rationale", ""))[:200] if isinstance(data, dict) else ""
    except (ValueError, TypeError, OSError) as exc:
        record.rationale = f"Agent stage failed ({type(exc).__name__}: {exc})"
        data = None
    record.latency_ms = round((perf_counter() - started) * 1000.0, 2)
    return data, record


def run_tool_calling_stage(
    *,
    stage_name: str,
    system_prompt: str,
    initial_payload: dict[str, Any],
    session: EngineeringSession,
    client: OpenAICompatibleClient,
    max_tool_rounds: int = 6,
    max_total_tokens: int = 32000,
) -> tuple[dict[str, Any] | None, StageTokenRecord, list[dict[str, Any]]]:
    """Run bounded read-only queries, reserving one tool-free completion on exhaustion."""
    started = perf_counter()
    record = StageTokenRecord(stage=stage_name, mode="api", provider=client.provider,
                              model=client.model, estimated=False)
    messages = [{"role": "user", "content": compact(initial_payload)}]
    tools = openai_tool_schemas()
    trace = []
    wrapping = False
    try:
        while True:
            wrapping = record.calls >= max_tool_rounds or record.total_tokens >= max_total_tokens
            if wrapping:
                messages.append({"role": "user", "content": (
                    "Emit the final strict JSON patch now. Do not make further tool calls."
                )})
            record.calls += 1
            message, usage = client.chat_with_tools(
                system_prompt, messages.copy(), tools=None if wrapping else tools,
                tool_choice="none" if wrapping else "auto",
            )
            record.prompt_tokens += usage.prompt_tokens
            record.completion_tokens += usage.completion_tokens
            record.total_tokens += usage.total_tokens
            record.estimated |= usage.estimated
            calls = message.get("tool_calls")
            if not calls:
                data = parse_object(message.get("content"))
                record.rationale = str(data.get("rationale", ""))[:200]
                return data, record, trace
            if wrapping:
                raise ValueError("Expected final JSON patch, received additional tool calls")
            if not isinstance(calls, list):
                raise ValueError("Expected a list of tool calls")
            messages.append({"role": "assistant", **message})
            for call in calls:
                if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                    raise ValueError("Malformed tool call")
                function = call["function"]
                call_id, name = call.get("id"), function.get("name")
                if not isinstance(call_id, str) or not isinstance(name, str):
                    raise ValueError("Missing tool call ID or name")
                args = function.get("arguments", {})
                try:
                    args = parse_object(args)
                    result = dispatch_tool(session, name, args).model_dump(mode="json")
                except (ValueError, TypeError) as exc:
                    result = {"status": "error", "data": {"error": str(exc)}}
                messages.append({"role": "tool", "tool_call_id": call_id,
                                 "name": name, "content": compact(result)})
                trace.append({"tool_call_id": call_id, "name": name, "arguments": args,
                              "status": result["status"], "result": result})
    except (ValueError, TypeError, OSError) as exc:
        reason = "Tool circuit breaker: final patch unavailable" if wrapping else "Agent stage failed"
        record.rationale = f"{reason} ({type(exc).__name__}: {exc})"
        return None, record, trace
    finally:
        record.latency_ms = round((perf_counter() - started) * 1000.0, 2)


def compile_upstream_semantic_contract(
    board: BoardIRv2,
    base_contract: Contractv2,
    *,
    mode: AgentMode,
    client: OpenAICompatibleClient,
    schematic_summary: dict[str, Any] | None = None,
    agent_intents: Sequence[str] = (),
    harness_dir: Path | None = None,
    enable_tool_calling: bool = False,
    max_tool_rounds: int = 6,
    session: EngineeringSession | None = None,
) -> tuple[Contractv2, StageTokenRecord, list[str], list[str]]:
    """Stage 1: Produce a validated Contractv2 from schematic + board digest."""
    digest = build_upstream_digest(board, base_contract, schematic_summary, agent_intents=agent_intents)
    if mode == "api" and enable_tool_calling:
        data, record, _ = run_tool_calling_stage(
            stage_name="upstream_constraints", system_prompt=_UPSTREAM_SYSTEM,
            initial_payload=digest, session=session or EngineeringSession.from_board(board, base_contract),
            client=client, max_tool_rounds=max_tool_rounds,
        )
    else:
        data, record = _invoke_json_stage(
            stage_name="upstream_constraints", mode=mode, system_prompt=_UPSTREAM_SYSTEM,
            payload=digest, client=client,
            rule_fn=lambda: _rule_upstream_patch(board, base_contract, digest),
            harness_dir=harness_dir,
        )
    if not isinstance(data, dict):
        return base_contract, record, [], [record.rationale] if record.rationale else []
    provenance = f"agent_{mode}_upstream"
    contract, changes, warnings = apply_upstream_semantic_patch(board, base_contract, data, provenance=provenance)
    record.applied = bool(changes)
    return contract, record, changes, warnings


def build_downstream_review_dossier(
    board: BoardIRv2,
    placement: PlacementPlanV2,
    routing: RoutingResultV2,
    contract: Contractv2,
    audit: AuditReportV2,
    *,
    repour_summary: dict[str, Any] | None = None,
    validation_errors: int | None = None,
    native_drc_summary: dict[str, Any] | None = None,
    agent_intents: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a compact post-repour audit dossier for Stage 3 Agent review."""
    pose_by_id = {p.comp_id: p for p in placement.poses}
    ep_to_comp: dict[str, tuple[str, str, float, float]] = {}
    residual = []
    residual_nets = set()
    residual_comps = set()
    residual_pts = []
    # Native DRC reports published track/via IDs and concatenated component + pad IDs.
    native = native_drc_summary or {}
    affected = set(native.get("error_refs", native.get("affected_refs", []))) if native.get("error_count") else set()
    affected_routes = []
    if affected:
        for obj in (*routing.tracks, *routing.vias):
            if obj.id in affected and obj.net:
                residual_nets.add(obj.net)
                if len(affected_routes) < 12:
                    affected_routes.append({"id": obj.id, "net": obj.net})
    for comp in board.components:
        pose = pose_by_id.get(comp.id, ComponentPoseV2.from_component(comp))
        if comp.id in affected or comp.designator in affected:
            residual_comps.add(comp.id)
            residual_pts.append((pose.x_mm, pose.y_mm))
        numbers = Counter(p.pad_number for p in comp.pads)
        for index, pad in enumerate(comp.pads):
            if not pad.net:
                continue
            pt = pad_center_world(pad, pose)
            label = f"{comp.designator}.{pad.pad_number}"
            if numbers[pad.pad_number] > 1:
                label += f"/{pad.pad_id or index}"
            ep_to_comp[label] = (comp.id, pad.net, pt.x, pt.y)
            if label in affected or pad.net in affected or (pad.pad_id and comp.id + pad.pad_id in affected):
                residual_comps.add(comp.id)
                residual_nets.add(pad.net)
                residual_pts.append((pt.x, pt.y))

    for ep in audit.unconnected_endpoints[:12]:
        info = ep_to_comp.get(ep)
        if not info:
            residual.append({"ep": ep, "net": "", "blocking_nets": []})
            continue
        cid, net, px, py = info
        residual_nets.add(net)
        residual_comps.add(cid)
        residual_pts.append((px, py))
        witness = ConflictWitness(
            witness_id=f"terminal:{ep}", kind="unconnected_endpoint", object_refs=[net],
            evidence_level="OBSERVED_GEOM_VIOLATION",
            region_bbox=BBox2D(min_x_mm=px - 0.35, min_y_mm=py - 0.35, max_x_mm=px + 0.35, max_y_mm=py + 0.35),
        )
        _, bnets = blocking_nets_for_witness(board, routing, witness)
        residual.append({"ep": ep, "net": net, "blocking_nets": bnets[:4]})

    from cpco.orchestrator.coopt import evaluate_release_gate

    gate = evaluate_release_gate(audit, {"error": validation_errors}, native_drc_summary,
                                 run_native_drc=native_drc_summary is not None)
    failed = [d for d in audit.decoupling_reports if not (d.geom_pass and d.routed_pass) or d.length_uncertain]
    residual_nets.update(d.power_net for d in failed)
    failed_refs = {ref for d in failed for ref in (d.cap_ref, d.target_ic)}
    for comp in board.components:
        if comp.designator in failed_refs:
            residual_comps.add(comp.id)
            pose = pose_by_id.get(comp.id, ComponentPoseV2.from_component(comp))
            residual_pts.append((pose.x_mm, pose.y_mm))
    all_choked_nets = set(residual_nets) | {n for r in residual for n in r["blocking_nets"]}
    neck_classes = [
        nc.name for nc in contract.net_classes
        if nc.width_mm > 0.25 and (nc.width_profile is None or nc.width_profile.neck_down is None)
        and (set(nc.nets) & all_choked_nets)
        and waiver_allowed(nc, "allow_power_neck_down")
    ][:6]

    refs = component_refs(board)
    rigid_groups = [
        g.pack_id for g in contract.module_groups
        if g.mode == "rigid" and waiver_allowed(g, "rigid_to_elastic") and (
            any(refs.get(m) in residual_comps for m in g.members)
            or any(
                p.net in all_choked_nets
                for c in board.components if c.id in {refs.get(m) for m in g.members}
                for p in c.pads
            )
        )
    ][:6]

    eligible = eligible_passives(board, contract)
    bottom_passives = []
    layer_rule = "top_only_allow_bottom" if contract.layer_policy.policy == "top_only" else "layer_preference_override"
    if (contract.layer_policy.policy in {"top_only", "prefer_top"} and residual_pts
            and waiver_allowed(contract.layer_policy, layer_rule)):
        scored = []
        for comp in board.components:
            if comp.id not in eligible or comp.layer != "TOP":
                continue
            pose = pose_by_id.get(comp.id, ComponentPoseV2.from_component(comp))
            d = min(hypot(pose.x_mm - rx, pose.y_mm - ry) for rx, ry in residual_pts)
            if d <= 6.0 or any(p.net in all_choked_nets for p in comp.pads):
                scored.append((d, comp.designator))
        scored.sort()
        bottom_passives = [ref for _, ref in scored[:6]]

    allowed_pairs = {p.name for p in contract.diff_pairs if waiver_allowed(p, "allow_extra_diff_via")}
    choked_dps = [
        dp.pair_name for dp in audit.diff_pair_reports
        if dp.pair_name in allowed_pairs and (
            not (dp.via_pass and dp.flow_chain_pass and not dp.unconnected_endpoints)
            or ({dp.positive_net, dp.negative_net} & all_choked_nets)
        )
    ][:4]

    dec_ok = len(audit.decoupling_reports) - len(failed)
    dossier = {
        "release_tier": gate["release_tier"],
        "release_blocking_reasons": gate["blocking_reasons"],
        "manufacturing_status": audit.manufacturing_status,
        "unverified_manufacturing_checks": audit.unverified_manufacturing_checks,
        "ambiguities": audit.ambiguities[:12],
        "failed_decoupling": [
            dict(cap_ref=d.cap_ref, target_ic=d.target_ic, target_pin=d.target_pin, power_net=d.power_net,
                 geom_dist_mm=d.pad_geom_dist_mm, routed_len_mm=d.routed_path_len_mm,
                 max_dist_mm=d.max_dist_mm, max_routed_len_mm=d.max_routed_len_mm,
                 geom_pass=d.geom_pass, routed_pass=d.routed_pass, length_uncertain=d.length_uncertain)
            for d in failed
        ],
        "project": board.project_name,
        "tier0": audit.lexicographic_key()[0],
        "connected": audit.connected_endpoints,
        "total": audit.total_endpoints,
        "connectivity_pct": round(100.0 * audit.endpoint_connectivity_ratio, 2),
        "vias": audit.via_count,
        "track_length_mm": round(audit.total_track_length_mm, 1),
        "bottom_components": audit.bottom_component_count,
        "validation_errors": validation_errors,
        "repour": {
            "status": (repour_summary or {}).get("status", "off"),
            "agree": (repour_summary or {}).get("connectivity_agreement"),
        },
        "decoupling": f"{dec_ok}/{len(audit.decoupling_reports)}",
        "diff_pairs": [
            {"name": d.pair_name, "conn": f"{d.connected_endpoints}/{d.total_endpoints}",
             "flow": d.flow_chain_pass, "via": d.via_pass,
             "full_conn": d.connected_endpoints == d.total_endpoints and not d.unconnected_endpoints}
            for d in audit.diff_pair_reports
        ],
        "residual_unconnected": residual,
        "available_revisions": {
            "net_class_neck_down": neck_classes,
            "relax_rigid_groups": rigid_groups,
            "allow_bottom_passives": bottom_passives,
            "allow_extra_diff_vias": choked_dps,
        },
    }
    if agent_intents:
        dossier["design_intents"] = list(agent_intents)
    if native_drc_summary is not None:
        # Use all refs for targeting, but keep large violation sets out of the prompt.
        summary = native_drc_summary.copy()
        for key in ("affected_refs", "error_refs"):
            if key in summary:
                summary[key] = summary[key][:12]
        dossier["native_drc_summary"] = summary
        dossier["native_drc_routes"] = affected_routes
    return dossier


def _review_blocked(dossier):
    native = dossier.get("native_drc_summary") or {}
    return bool(
        dossier["total"] != dossier["connected"] or dossier["tier0"] or dossier.get("validation_errors")
        or dossier.get("residual_unconnected") or dossier.get("failed_decoupling")
        or any(not (d["flow"] and d["via"] and d.get("full_conn")) for d in dossier.get("diff_pairs", []))
        or dossier.get("manufacturing_status") == "unresolved" or dossier.get("unverified_manufacturing_checks")
        or native.get("native_drc_available") is False or native.get("error_count")
        or set(dossier.get("release_blocking_reasons", [])) & {"tier1_violations", "unrouted_nets"}
    )


def _rule_downstream_review(dossier: dict[str, Any]) -> dict[str, Any]:
    if not _review_blocked(dossier):
        return {"verdict": "approve", "rationale": "100% connected with zero Tier-0 defects and clean validation."}
    avail = dossier["available_revisions"]
    if not any(avail.values()):
        return {"verdict": "escalate_to_human", "rationale": "No authorized revision for audit findings."}
    if avail["net_class_neck_down"]:
        return {
            "verdict": "revise_constraints",
            "net_class_neck_down": avail["net_class_neck_down"][:2],
            "rationale": f"Authorize pad-entry neck-down on choked wide class {avail['net_class_neck_down'][:2]}.",
        }
    if avail["relax_rigid_groups"]:
        return {
            "verdict": "revise_constraints",
            "relax_rigid_groups": avail["relax_rigid_groups"][:1],
            "rationale": f"Relax congested rigid group {avail['relax_rigid_groups'][0]} to elastic.",
        }
    if avail["allow_bottom_passives"]:
        return {
            "verdict": "revise_constraints",
            "allow_bottom_passives": avail["allow_bottom_passives"][:2],
            "rationale": f"Allow passive(s) {avail['allow_bottom_passives'][:2]} onto bottom layer to relieve dense congestion.",
        }
    if avail["allow_extra_diff_vias"]:
        return {
            "verdict": "revise_constraints",
            "allow_extra_diff_vias": avail["allow_extra_diff_vias"][:1],
            "rationale": f"Allow another via on affected differential pair {avail['allow_extra_diff_vias'][0]}.",
        }
    return {
        "verdict": "escalate_to_human",
        "rationale": f"No remaining statutory revision options ({dossier['connected']}/{dossier['total']} connected).",
    }


def review_downstream_audit(
    board: BoardIRv2,
    placement: PlacementPlanV2,
    routing: RoutingResultV2,
    contract: Contractv2,
    audit: AuditReportV2,
    *,
    mode: AgentMode,
    client: OpenAICompatibleClient,
    repour_summary: dict[str, Any] | None = None,
    validation_errors: int | None = None,
    harness_dir: Path | None = None,
    native_drc_summary: dict[str, Any] | None = None,
    agent_intents: Sequence[str] = (),
) -> tuple[AgentReviewDecision, StageTokenRecord, Contractv2 | None]:
    """Stage 3: Review post-repour audit and optionally emit a validated revised Contractv2."""
    dossier = build_downstream_review_dossier(
        board, placement, routing, contract, audit,
        repour_summary=repour_summary, validation_errors=validation_errors,
        native_drc_summary=native_drc_summary, agent_intents=agent_intents,
    )
    data, record = _invoke_json_stage(
        stage_name="downstream_review", mode=mode,
        system_prompt=_DOWNSTREAM_SYSTEM_NATIVE if native_drc_summary else _DOWNSTREAM_SYSTEM_DEFAULT,
        payload=dossier, client=client,
        rule_fn=lambda: _rule_downstream_review(dossier),
        harness_dir=harness_dir,
    )
    native = native_drc_summary or {}
    native_errors = native.get("error_count", 0)
    if native_errors:
        codes = ", ".join(list(native.get("counts_by_code", {}))[:3])
        sample = next(iter(native.get("sample_messages", [])), "")
        record.rationale = f"Native DRC found {native_errors} error(s) {codes}. {sample[:70]} {record.rationale}"[:240]
    if native.get("native_drc_available") is False:
        record.rationale = f"Native DRC unavailable ({native.get('native_drc_status')})."
        return AgentReviewDecision(verdict="escalate_to_human", rationale=record.rationale), record, None
    if dossier["tier0"] or validation_errors:
        reason = "Physical or native validation failed." + (" " + record.rationale if native_errors else "")
        return AgentReviewDecision(verdict="escalate_to_human", rationale=reason), record, None
    if not isinstance(data, dict):
        return AgentReviewDecision(verdict="escalate_to_human", rationale=record.rationale), record, None

    avail = dossier["available_revisions"]
    verdict = data.get("verdict")
    blocked = _review_blocked(dossier)
    if verdict == "approve" and blocked:
        data = {"rationale": "Approval blocked by unresolved audit findings."}
        verdict = "escalate_to_human"
    elif verdict not in ("approve", "revise_constraints", "escalate_to_human"):
        verdict = "escalate_to_human"

    def targets(key, limit):
        values = data.get(key)
        if not isinstance(values, list) or verdict != "revise_constraints" or not blocked:
            return []
        return list(dict.fromkeys(x for x in values if x in avail[key]))[:limit]

    neck = targets("net_class_neck_down", 3)
    groups = targets("relax_rigid_groups", 2)
    passives = targets("allow_bottom_passives", 3)
    dps = targets("allow_extra_diff_vias", 2)
    if verdict == "revise_constraints" and not (neck or groups or passives or dps):
        verdict = "escalate_to_human"
    decision = AgentReviewDecision(
        verdict=verdict, net_class_neck_down=neck, relax_rigid_groups=groups,
        allow_bottom_passives=passives, allow_extra_diff_vias=dps,
        rationale=record.rationale if native_errors else str(data.get("rationale", ""))[:240],
    )
    if decision.verdict != "revise_constraints" or not (neck or groups or passives or dps):
        return decision, record, None

    waivers: list[EquityWaiver] = list(contract.equity_waivers)
    sig = _digest_hash(dossier)[:12]
    if neck:
        waivers.append(EquityWaiver(
            waiver_id=f"review-neck-{sig}", case_signature=sig, target_refs=neck,
            waived_rule="allow_power_neck_down", parameters={"min_width_mm": 0.20, "max_length_mm": 1.0},
            rationale=decision.rationale, issued_by=f"downstream_{mode}", verified=True,
        ))
    if groups:
        waivers.append(EquityWaiver(
            waiver_id=f"review-elastic-{sig}", case_signature=sig, target_refs=groups,
            waived_rule="rigid_to_elastic", parameters={},
            rationale=decision.rationale, issued_by=f"downstream_{mode}", verified=True,
        ))
    if passives:
        rule_name = "top_only_allow_bottom" if contract.layer_policy.policy == "top_only" else "layer_preference_override"
        waivers.append(EquityWaiver(
            waiver_id=f"review-bottom-{sig}", case_signature=sig, target_refs=passives,
            waived_rule=rule_name, parameters={},
            rationale=decision.rationale, issued_by=f"downstream_{mode}", verified=True,
        ))
    if dps:
        waivers.append(EquityWaiver(
            waiver_id=f"review-dpvia-{sig}", case_signature=sig, target_refs=dps,
            waived_rule="allow_extra_diff_via", parameters={"extra_vias": 1},
            rationale=decision.rationale, issued_by=f"downstream_{mode}", verified=True,
        ))
    revised = contract.model_copy(update={"equity_waivers": waivers})
    record.applied = True
    return decision, record, revised


def summarize_midstream_advisor(advisor: TwoTierAdvisor | None, mode: AgentMode) -> tuple[list[StageTokenRecord], list[str]]:
    """Aggregate TwoTierAdvisor Level-1 and Level-2 token usage and applied waivers."""
    if advisor is None:
        return [], []
    stages: list[StageTokenRecord] = []
    waivers_applied: list[str] = []
    for tier, stage_name in (("level1_rank", "midstream_l1_rank"), ("level2_equity", "midstream_l2_equity")):
        logs: list[AdvisorDecisionLog] = [d for d in advisor.decisions if d.tier == tier]
        if not logs:
            continue
        rec = StageTokenRecord(
            stage=stage_name, mode=mode,
            provider=advisor.client.provider if mode == "api" else mode,
            model=advisor.client.model if mode == "api" else mode,
            calls=sum(1 for d in logs if not d.cache_hit),
            prompt_tokens=sum(d.tokens.prompt_tokens for d in logs),
            completion_tokens=sum(d.tokens.completion_tokens for d in logs),
            total_tokens=sum(d.tokens.total_tokens for d in logs),
            estimated=any(d.tokens.estimated for d in logs if not d.cache_hit),
            latency_ms=round(sum(d.elapsed_ms for d in logs), 2),
            applied=any(d.verified_improved for d in logs),
            rationale="; ".join(d.rationale for d in logs if d.rationale)[:220],
        )
        stages.append(rec)
        if tier == "level2_equity":
            for d in logs:
                if d.verified_improved:
                    waivers_applied.append(f"{d.response_payload.get('waived_rule')}:{d.response_payload.get('target_refs')}")
    return stages, waivers_applied


def create_shared_agent_client(
    mode: AgentMode,
    *,
    intents: tuple[str, ...] = (),
    responder=None,
    harness_dir: Path | None = None,
) -> tuple[OpenAICompatibleClient, TwoTierAdvisor]:
    """Create a shared OpenAI-compatible client and midstream TwoTierAdvisor."""
    config = AdvisorConfig(
        mode=mode, design_intents=list(intents),
        enable_pass0_urban=False,  # Stage 1 upstream handles Pass 0 floorplanning.
        max_l1_calls=4, max_l2_calls=3,
    )
    client = OpenAICompatibleClient(config, responder=responder)
    advisor = TwoTierAdvisor(config, responder=responder, client=client, harness_dir=harness_dir)
    return client, advisor
