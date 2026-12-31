"""Compile PCB constraints from rule syntax or a validated LLM patch."""

import json
import re
from collections import Counter
from collections.abc import Iterable
from functools import cached_property
from typing import Any, Literal
from unicodedata import normalize

from cpco.engines.geometry import component_world_bbox
from cpco.ir import BoardIR, ConstraintContract, DecouplingConstraint

from .client import LLMConfig, OpenAICompatibleClient

_LIST_KEYS = {
    "anchor_hints": ("comp_ref",),
    "component_keepouts": ("comp_ref",),
    "module_groups": ("pack_id",),
    "diff_pairs": ("name",),
    "decoupling": ("cap_ref",),
    "spatial_locks": ("comp_ref", "lock_type"),
    "net_classes": ("name",),
}
_PIN_WARNING = "Schematic pins are preserved. Pin assignment changes were ignored."
_PIN_SWAP = re.compile(
    r"(?:swap|reassign|reroute)\b[^.;\n。]{0,70}\bpins?\b|\bpin\s+swap\b|"
    r"(?:交换|对调|互换|改(?:变|动)?|重分配)[^。;\n]{0,30}(?:引脚|管脚|针脚)|"
    r"(?:引脚|管脚|针脚)[^。;\n]{0,12}(?:交换|对调|互换)", re.I,
)
_REF = r"(?<![A-Za-z0-9_])(?:[A-Za-z_]+\d+)(?![A-Za-z0-9_])"
_NET = r"[A-Za-z0-9_$][A-Za-z0-9_$.+\-]*"
_NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
_MM = rf"({_NUMBER})\s*(?:mm(?![a-zA-Z])|毫米)"
_LIMIT = r"(?:不超过|不大于|小于等于|最多|<=|≤|max(?:imum)?(?:\s+(?:of|distance(?:\s+of)?))?|within|at\s+most)"
_WIDTH = r"(?:线宽|\bwidth\b)"


def anchor_refs(board) -> dict[str, str]:
    """Resolve component IDs and unambiguous designators, preferring IDs."""
    counts = Counter(c.designator for c in board.components)
    return {c.designator: c.id for c in board.components if counts[c.designator] == 1} | {
        c.id: c.id for c in board.components
    }


def clamp_anchor(hint, outline):
    """Clamp the origin only. The placer accounts for rotation and asymmetric envelopes."""
    if outline is None:
        return hint
    return hint.model_copy(update={
        "x_mm": min(max(hint.x_mm, outline.min_x_mm), outline.max_x_mm),
        "y_mm": min(max(hint.y_mm, outline.min_y_mm), outline.max_y_mm),
    })


def _board_nets(board: BoardIR) -> set[str]:
    return {net.name for net in board.nets if net.name} | {
        pad.net for component in board.components for pad in component.pads if pad.net
    } | {
        net for pair in board.diff_pairs for net in (pair.positive_net, pair.negative_net) if net
    }


def _refs_for_entry(field: str, item: dict) -> tuple[Iterable[str], Iterable[str]]:
    if field == "module_groups":
        return [*item["members"], *item["template_offsets_mm"], *item["core_locked_members"]], []
    if field == "diff_pairs":
        return item["flow_chain"], [item["positive_net"], item["negative_net"]]
    if field == "decoupling":
        return [item["cap_ref"], item["target_ic"]], [item["power_net"]] if item["power_net"] else []
    if field in {"spatial_locks", "anchor_hints", "component_keepouts"}:
        return [item["comp_ref"]], []
    return [], item["nets"]


def _unknown_refs(
    designators: Iterable[str], nets: Iterable[str], known_designators: set[str], known_nets: set[str],
) -> list[str]:
    return [f"Unknown designator {ref!r}." for ref in sorted(set(designators) - known_designators)] + [
        f"Unknown net {net!r}." for net in sorted(set(nets) - known_nets)
    ]


def _entry_key(item: dict, fields: tuple[str, ...]) -> tuple:
    return tuple(item.get(field) for field in fields)


def apply_constraint_patch(
    board: BoardIR, patch: dict[str, Any] | ConstraintContract, base_contract: ConstraintContract | None = None,
) -> tuple[ConstraintContract, dict[str, Any]]:
    """Merge fields supplied by the patch and validate references against the board."""
    if isinstance(patch, ConstraintContract):
        patch = patch.model_dump(exclude_unset=True)
    if not isinstance(patch, dict):
        raise ValueError("Constraint patch must be a JSON object")
    warnings = [f"Unknown constraint field {field!r}." for field in sorted(patch.keys() - ConstraintContract.model_fields.keys())]
    patch = {field: value for field, value in patch.items() if field in ConstraintContract.model_fields}
    base = (base_contract or ConstraintContract()).model_dump()
    updates = base | patch
    anchors = anchor_refs(board)
    prior_items = {}
    for field, keys in _LIST_KEYS.items():
        original = {_entry_key(item, keys): item for item in base[field]}
        prior_items[field] = original
        incoming = patch.get(field, [])
        if not isinstance(incoming, list) or any(not isinstance(item, dict) for item in incoming):
            continue  # Pydantic reports the invalid structure below.
        merged = original.copy()
        for item in incoming:
            key = _entry_key(item, keys)
            if any(value is not None and not isinstance(value, str) for value in key):
                updates[field] = incoming  # Let Pydantic report the invalid key.
                break
            if field == "component_keepouts" and key[0] in anchors:
                # Preserve unspecified fields when a patch uses the other alias.
                key = next((k for k in merged if anchors.get(k[0]) == anchors[key[0]]), key)
            merged[key] = merged.get(key, {}) | item
        else:
            updates[field] = list(merged.values())
    if isinstance(layer := patch.get("layer_policy"), dict):
        updates["layer_policy"] = base["layer_policy"] | layer
        if isinstance(locks := layer.get("locked_layers"), dict):
            updates["layer_policy"]["locked_layers"] = base["layer_policy"]["locked_layers"] | locks
    if isinstance(notes := patch.get("notes"), list) and all(isinstance(note, str) for note in notes):
        updates["notes"] = list(dict.fromkeys([*base["notes"], *notes]))

    checked = ConstraintContract.model_validate(updates).model_dump()
    if not checked["preserve_schematic_pins"] or not base["preserve_schematic_pins"]:
        warnings.append(_PIN_WARNING)
    checked["preserve_schematic_pins"] = True
    designators = {component.designator for component in board.components}
    nets = _board_nets(board)
    for field, keys in _LIST_KEYS.items():
        valid = []
        known = set(anchors) if field in {"anchor_hints", "component_keepouts"} else designators
        for item in checked[field]:
            problems = _unknown_refs(*_refs_for_entry(field, item), known, nets)
            if problems:
                warnings.extend(problems)
                prior = prior_items[field].get(_entry_key(item, keys))
                if prior and not _unknown_refs(*_refs_for_entry(field, prior), known, nets):
                    valid.append(prior)
            else:
                valid.append(item)
        checked[field] = valid
    locks = checked["layer_policy"]["locked_layers"]
    warnings.extend(_unknown_refs(locks, [], designators, nets))
    checked["layer_policy"]["locked_layers"] = {ref: layer for ref, layer in locks.items() if ref in designators}
    contract = ConstraintContract.model_validate(checked)
    contract.anchor_hints = list({
        anchors[h.comp_ref]: clamp_anchor(h, board.board_outline_bbox) for h in contract.anchor_hints
    }.values())
    return contract, {"mode": "harness", "warnings": list(dict.fromkeys(warnings))}


def build_harness_prompt(board: BoardIR, text: str, base_contract: ConstraintContract | None = None) -> str:
    """Provide the board digest and contract schema for use by Harness agents."""
    def size_mm(comp):
        box = component_world_bbox(comp, comp)
        return [round(box.max_x_mm - box.min_x_mm, 2), round(box.max_y_mm - box.min_y_mm, 2)]

    digest = {
        "project_name": board.project_name,
        "bounds_mm": board.board_outline_bbox.model_dump() if board.board_outline_bbox else None,
        "components": {
            comp.designator: {
                "device": comp.device_title or comp.value or comp.package,
                "layer": comp.layer,
                "size_mm": size_mm(comp),
                "x_mm": round(comp.x_mm, 2), "y_mm": round(comp.y_mm, 2), "angle": round(comp.angle_deg, 2),
                "pads": {pad.pad_number: pad.net for pad in comp.pads if pad.net},
            } for comp in board.components
        },
        "nets": sorted(_board_nets(board)),
        "diff_pairs": [pair.model_dump(exclude_none=True) for pair in board.diff_pairs],
    }
    base = (base_contract or ConstraintContract()).model_dump()
    base["preserve_schematic_pins"] = True
    data = {"board": digest, "base_contract": base, "schema": ConstraintContract.model_json_schema(), "instruction": text}
    return (
        "Compile the user's PCB constraints into a JSON ConstraintContract patch. Return one JSON object "
        "with only the requested changes. Reuse board designator and net names exactly. Use millimeters. "
        "Always preserve schematic pin assignments with preserve_schematic_pins=true.\n"
        + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )


def _quantity(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.I)
    return float(match[1]) if match else None


def _canonical(name: str, known: Iterable[str]) -> str:
    if name in known:
        return name
    matches = [candidate for candidate in known if candidate.casefold() == name.casefold()]
    return matches[0] if len(matches) == 1 else name


def _module_matches(name: str, target: str) -> bool:
    if name == target:
        return True
    # Keep the category and anchor exact when a user omits a library part suffix.
    name_parts, target_parts = name.split("-"), target.split("-")
    return (len(name_parts) == len(target_parts) >= 3
            and name_parts[:-2] == target_parts[:-2]
            and name_parts[-1] == target_parts[-1]
            and name_parts[-2].startswith(target_parts[-2]))


def _parse_layers(text: str) -> dict:
    policy = {}
    for match in re.finditer(r"单面贴片|背面禁放|仅顶层|\btop[ -]only\b|尽量顶层|少放背面|\bprefer top\b", text, re.I):
        policy["policy"] = "prefer_top" if match[0].lower() in {"尽量顶层", "少放背面", "prefer top"} else "top_only"
    if (penalty := _quantity(rf"(?:背面惩罚|bottom penalty)\s*[:=]?\s*({_NUMBER})", text)) is not None:
        policy["bottom_penalty"] = penalty
    locks = {}
    for match in re.finditer(
        rf"({_REF})\s*(?:锁定?在?|放(?:置|在)?|(?:locked?\s+)?(?:on|to)\s+(?:the\s+)?)\s*"
        r"(顶层|顶部|底层|背面|TOP\b|BOTTOM\b)", text, re.I,
    ):
        locks[match[1]] = "TOP" if match[2].upper() in {"顶层", "顶部", "TOP"} else "BOTTOM"
    if locks:
        policy["locked_layers"] = locks
    return policy


def _parse_spatial(text: str) -> list[dict]:
    result = []
    edges = {"左": "LEFT", "右": "RIGHT", "顶": "TOP", "上": "TOP", "底": "BOTTOM", "下": "BOTTOM", "任意": "ANY"}
    for match in re.finditer(
        rf"({_REF})\s*(?:锁定?在?|贴(?:在)?|(?:locked?\s+)?(?:on|at|to)\s+(?:the\s+)?)\s*"
        r"(?:板\s*)?(左|右|顶|上|底|下|任意)(?:边|侧)|"
        rf"({_REF})\s+(?:locked?\s+)?(?:on|at|to)\s+(?:the\s+)?(left|right|top|bottom|any)\s+(?:board\s+)?edge",
        text, re.I,
    ):
        result.append({"comp_ref": match[1] or match[3], "lock_type": "board_edge",
                       "edge": edges[match[2]] if match[2] else match[4].upper()})
    for match in re.finditer(
        rf"({_REF})\s*(?:(?:锁定?在?|贴在?)\s*板?(?:左|右|顶|上|底|下|任意)(?:边|侧)[,， ]*)?"
        r"(?:接口|开口)?\s*(?:朝(?:向)?(?:外|板边)|fac(?:e|ing)\s+outwards?\b)", text, re.I,
    ):
        result.append({"comp_ref": match[1], "lock_type": "board_edge", "facing": "OUTWARD"})
    for match in re.finditer(rf"({_REF})\s*(?:固定(?:不动)?|\bfixed\b)|\bfix\s+({_REF})", text, re.I):
        result.append({"comp_ref": match[1] or match[2], "lock_type": "fixed"})
    zone_pattern = r"\[\s*" + r"\s*[,、]\s*".join(f"({_NUMBER})" for _ in range(4)) + r"\s*\]"
    for match in re.finditer(
        rf"(?:({_REF})\s*禁止(?:放置?|置)?在\s*|\bkeep\s+({_REF})\s+out of\s*){zone_pattern}", text, re.I,
    ):
        x1, y1, x2, y2 = map(float, match.groups()[2:])
        result.append({"comp_ref": match[1] or match[2], "lock_type": "forbid_zone", "zone_bbox": {
            "min_x_mm": min(x1, x2), "min_y_mm": min(y1, y2),
            "max_x_mm": max(x1, x2), "max_y_mm": max(y1, y2),
        }})
    return result


class _Rules:
    def __init__(self, board: BoardIR, text: str, base: ConstraintContract | None):
        self.board = board
        self.text = normalize("NFKC", text)
        self.base = base or ConstraintContract()
        self.components = {component.designator: component for component in board.components}
        self.nets = _board_nets(board)
        self.warnings: list[str] = []

    @cached_property
    def modules(self):
        from cpco.pack.clustering import discover_modules

        return discover_modules(self.board)

    def decoupling(self) -> list[dict]:
        base = {item.cap_ref: item for item in self.base.decoupling}
        specific = re.finditer(
            rf"({_REF})\s*(?:距离|distance\s+(?:to|from))\s*({_REF})\s*{_LIMIT}\s*{_MM}", self.text, re.I,
        )
        global_limits = re.finditer(
            rf"(?:(?P<rail>{_NET})\s*)?(?:去耦(?:电容)?(?:距离)?|\bdecoupling(?:\s+capacitors?)?)\s*"
            rf"(?:distance\s*)?{_LIMIT}\s*{_MM}", self.text, re.I,
        )
        events = sorted([(m.start(), True, m) for m in specific] + [(m.start(), False, m) for m in global_limits])
        changed = {}
        for _, explicit, match in events:
            if explicit:
                cap, target, ceiling = match.groups()
                cap, target = (_canonical(ref, self.components) for ref in (cap, target))
                if problems := _unknown_refs([cap, target], [], set(self.components), self.nets):
                    self.warnings.extend(problems)
                    continue
                if cap in base and base[cap].target_ic == target:
                    item = base[cap]
                else:
                    from cpco.pack.clustering import is_power_net, make_decoupling

                    cap_nets = {pad.net for pad in self.components[cap].pads}
                    target_nets = {pad.net for pad in self.components[target].pads}
                    common = sorted(net for net in cap_nets & target_nets if is_power_net(net))
                    item = (make_decoupling(self.components[cap], self.components[target], common[0]) if common
                            else DecouplingConstraint(cap_ref=cap, target_ic=target))
                base[cap] = changed[cap] = item.model_copy(update={"max_dist_mm": float(ceiling)})
                continue
            rail = _canonical(match["rail"], self.nets) if match["rail"] else None
            if rail and rail.lower() not in {"set", "all", "the", "for"} and rail not in self.nets:
                self.warnings.append(f"Unknown net {rail!r}.")
                continue
            if rail not in self.nets:
                rail = None
            matching = {ref: item for ref, item in base.items() if not rail or item.power_net == rail}
            if not self.base.decoupling or not matching:
                matching |= {
                    item.cap_ref: item for module in self.modules for item in module.constraints.decoupling
                    if (not rail or item.power_net == rail) and item.cap_ref not in base
                }
            if not matching:
                self.warnings.append(f"No decoupling capacitors matched{f' rail {rail!r}' if rail else ''}.")
            for cap, item in matching.items():
                base[cap] = changed[cap] = item.model_copy(update={"max_dist_mm": float(match[2])})
        return [item.model_dump() for item in changed.values()]

    def diff_pairs(self) -> list[dict]:
        marker = re.compile(
            rf"\bdiff(?:erential)?[ -]pair\s+({_NET})\s*(?:/|,|\s)\s*({_NET})|"
            rf"({_NET})\s*/\s*({_NET})\s*差分对", re.I,
        )
        result = []
        for match, tail in self.clauses(marker):
            positive, negative = (match[1], match[2]) if match[1] else (match[3], match[4])
            positive, negative = (_canonical(net, self.nets) for net in (positive, negative))
            known = next((pair for pair in [*self.base.diff_pairs, *self.board.diff_pairs]
                          if {pair.positive_net, pair.negative_net} == {positive, negative}), None)
            if known:
                name, positive, negative = known.name, known.positive_net, known.negative_net
            else:
                name = f"{positive}/{negative}"
            patch: dict[str, Any] = {"name": name, "positive_net": positive, "negative_net": negative}
            if flow := re.search(rf"(?:按|\bflow\b)\s*({_REF}(?:\s*(?:,|、|->|→|>)\s*{_REF})*)", tail, re.I):
                patch["flow_chain"] = [_canonical(ref, self.components) for ref in re.findall(_REF, flow[1])]
            if vias := re.search(r"(?:最多\s*(\d+)\s*(?:个\s*)?过孔|\bmax(?:imum)?\s+(\d+)\s+vias?\b)", tail, re.I):
                patch["max_vias"] = int(vias[1] or vias[2])
            for key, label in (("width_mm", _WIDTH), ("gap_mm", r"(?:线距|\bgap\b|\bspacing\b)")):
                if (value := _quantity(rf"{label}\s*[:=]?\s*{_MM}", tail)) is not None:
                    patch[key] = value
            result.append(patch)
        return result

    def clauses(self, marker: re.Pattern):
        for clause in re.split(r"[;。\n]|\.(?=\s|$)", self.text):
            matches = list(marker.finditer(clause))
            for index, match in enumerate(matches):
                end = matches[index + 1].start() if index + 1 < len(matches) else len(clause)
                yield match, clause[match.end():end]

    def module_groups(self) -> list[dict]:
        targets = r"所有模块|全部模块|电源模块|all modules|power modules?|[A-Za-z0-9_][A-Za-z0-9_#.-]*"
        commands = list(re.finditer(
            rf"(?<![A-Za-z0-9_#.-])({targets})\s*(?:设为|设置为|保持|改为|set to|to|remain|=)\s*(rigid|elastic)\b",
            self.text, re.I,
        ))
        tolerance = _quantity(rf"(?:边缘微调容差|edge fallback tolerance)\s*[:=]?\s*{_MM}", self.text)
        if not commands and tolerance is None:
            return []
        groups = {group.pack_id: group.model_dump() for group in self.base.module_groups}
        if not groups:
            groups = {group.pack_id: group.model_dump() for module in self.modules for group in module.constraints.module_groups}
        for command in commands:
            target = command[1].lower()
            names = [name for name in groups if name.lower() == target]
            if target in {"所有模块", "全部模块", "all modules"}:
                names = list(groups)
            elif target in {"电源模块", "power module", "power modules"}:
                names = [name for name in groups if re.match(r"power(?:\b|_)", name, re.I)]
            elif not names:
                matches = [name for name in groups if _module_matches(name.lower(), target)]
                if len(matches) > 1:
                    self.warnings.append(f"Ambiguous module {command[1]!r}: {', '.join(matches)}.")
                    continue
                names = matches
            if not names:
                self.warnings.append(f"No module matched {command[1]!r}.")
            for name in names:
                groups[name]["mode"] = command[2].lower()
        if tolerance is not None:
            for group in groups.values():
                group["edge_fallback_tolerance_mm"] = tolerance
        return list(groups.values())

    def net_classes(self) -> list[dict]:
        result = []
        marker = re.compile(r"电源网络\s*|\bnet class\s+([\w-]+)\s+nets?\s+", re.I)
        for match, tail in self.clauses(marker):
            widths = re.search(rf"{_WIDTH}\s*[:=]?\s*{_MM}", tail, re.I)
            if not widths:
                continue
            nets = [_canonical(net, self.nets) for net in re.findall(_NET, tail[:widths.start()]) if net.lower() != "and"]
            clearance = _quantity(rf"(?:间距|\bclearance\b)\s*[:=]?\s*{_MM}", tail)
            if nets and clearance is not None:
                result.append({"name": match[1] or "power", "nets": nets,
                               "width_mm": float(widths[1]), "clearance_mm": clearance})
        return result

    def compile(self) -> tuple[ConstraintContract, dict[str, Any]]:
        layers = _parse_layers(self.text)
        if "locked_layers" in layers:
            layers["locked_layers"] = {
                _canonical(ref, self.components): layer for ref, layer in layers["locked_layers"].items()
            }
        spatial_locks = _parse_spatial(self.text)
        for lock in spatial_locks:
            lock["comp_ref"] = _canonical(lock["comp_ref"], self.components)
            if lock["lock_type"] == "board_edge" and lock["comp_ref"] in self.components:
                from cpco.pack.clustering import _edge_lock, classify_component
                part = self.components[lock["comp_ref"]]
                if classify_component(part) in {"CONNECTOR", "USB_CONNECTOR", "SWITCH"}:
                    lock.setdefault("facing", "OUTWARD")
                    if self.board.board_outline_bbox and (auto := _edge_lock(part, self.board.board_outline_bbox)):
                        lock["mating_clearance_mm"] = auto.mating_clearance_mm
                        lock["allow_courtyard_overhang"] = auto.allow_courtyard_overhang
        return apply_constraint_patch(self.board, {
            "layer_policy": layers, "spatial_locks": spatial_locks, "decoupling": self.decoupling(),
            "diff_pairs": self.diff_pairs(), "module_groups": self.module_groups(), "net_classes": self.net_classes(),
        }, self.base)


def compile_constraints(
    board: BoardIR, text: str, *, base_contract: ConstraintContract | None = None,
    mode: Literal["auto", "rule", "api"] = "auto", llm_client: OpenAICompatibleClient | None = None,
) -> tuple[ConstraintContract, dict[str, Any]]:
    """Compile text with local rules or the configured JSON completion endpoint."""
    if mode not in {"auto", "rule", "api"}:
        raise ValueError(f"Unknown constraint compiler mode {mode!r}")
    warnings = [_PIN_WARNING] if _PIN_SWAP.search(normalize("NFKC", text)) else []
    if mode != "rule":
        try:
            client = llm_client or OpenAICompatibleClient(LLMConfig.from_env())
            if client.is_configured():
                patch, usage = client.chat_json(
                    "You compile PCB placement and routing constraints. Return a JSON object.",
                    build_harness_prompt(board, text, base_contract),
                )
                contract, report = apply_constraint_patch(board, patch, base_contract)
                return contract, {"mode": "api", "usage": usage.model_dump(),
                                  "warnings": list(dict.fromkeys([*warnings, *report["warnings"]]))}
            if mode == "api":
                warnings.append("The LLM API is unconfigured. Applied local rules.")
        except Exception as exc:
            warnings.append(f"LLM API compilation failed ({type(exc).__name__}). Applied local rules.")
    rules = _Rules(board, text, base_contract)
    contract, report = rules.compile()
    return contract, {"mode": "rule", "warnings": list(dict.fromkeys([*warnings, *rules.warnings, *report["warnings"]]))}
