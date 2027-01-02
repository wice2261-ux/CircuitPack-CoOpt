"""Deterministic, transactional compilation of agent edits onto a V2 contract."""

from hashlib import sha256
import json
import re

from pydantic import Field, TypeAdapter, ValidationError

from cpco.pack.clustering import is_ground_net
from ..protocol import (
    AnchorHintV2, BoardIRv2, ComponentKeepoutV2, ConfirmedStackupSpec, Contractv2, DecouplingV2Constraint,
    DiffPairV2Constraint, EquityWaiver, IntentMeta, IntentPatch, IntentPrimitive, IntentReceipt,
    LayerOperationPolicyV2, LayerPolicyV2, LengthBudgetSpec, ManufacturingProfileV2,
    MobilityPolicy, ModuleGroupV2, NetClassV2, RunPolicyV2, SpatialLockV2, ZoneHint,
)
from ..protocol.base import ProtocolModel
from ..waivers import WAIVER_DEFAULTS
from ._intent_primitives import canonical_refs, compile_primitive, primitive_id
from ._intent_rules import check_edit, check_profile, check_routing, require_waiver
from .resolve import _endpoint, resolve_contract_v2


class IntentCompileResult(ProtocolModel):
    contract: Contractv2
    resolved_v2: Contractv2
    receipts: list[IntentReceipt] = Field(default_factory=list)
    changes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


_FUTURE = {"eco_request"}
_SUPPORTED_INTENT_KINDS = (
    "spatial_relation", "symmetry_array", "region_constraint",
    "current_loop", "electrical_path", "power_branch", "return_reference",
    "copper_pour_intent", "via_pattern", "shield_boundary", "ground_domain",
    "thermal_relation", "height_region", "side_policy",
    "impedance_target", "test_access", "assembly_3d",
)
_PRIMITIVE = TypeAdapter(IntentPrimitive)
_SINGLE = {"manufacturing": ManufacturingProfileV2, "named_fab_preset": ManufacturingProfileV2,
           "layer_policy": LayerPolicyV2, "run_policy": RunPolicyV2,
           "confirmed_stackup": ConfirmedStackupSpec}
_LIST = {
    "module_groups": (ModuleGroupV2, "pack_id"), "mobility_policies": (MobilityPolicy, "comp_ref"),
    "spatial_locks": (SpatialLockV2, "comp_ref"), "diff_pairs": (DiffPairV2Constraint, "name"),
    "decoupling": (DecouplingV2Constraint, "cap_ref"), "net_classes": (NetClassV2, "name"),
    "zone_hints": (ZoneHint, "hint_id"), "layer_policies": (LayerOperationPolicyV2, "layer_id"),
    "anchor_hints": (AnchorHintV2, "comp_ref"), "component_keepouts": (ComponentKeepoutV2, "comp_ref"),
    "equity_waivers": (EquityWaiver, "waiver_id"),
}


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]


def _draft(raw, result):
    raw = dict(raw)

    def unsupported(kind, value, index):
        uid = isinstance(value, dict) and value.get("intent_id")
        result.receipts.append(IntentReceipt(intent_id=uid or f"{kind}:{index}", kind=kind,
                                             status="UNSUPPORTED", warnings=[f"Unsupported intent: {kind}"]))

    for key in sorted(_FUTURE.intersection(raw)):
        values = raw.pop(key)
        for i, value in enumerate(values if isinstance(values, list) and values else [values]):
            unsupported(key, value, i)
    if isinstance(raw.get("intents"), list):
        items = []
        for i, value in enumerate(raw["intents"]):
            kind = value.get("kind") if isinstance(value, dict) else None
            if isinstance(kind, str) and kind not in _SUPPORTED_INTENT_KINDS:
                unsupported(kind, value, i)
            else:
                items.append(value)
        raw["intents"] = items
    return raw


def _pin_order(pad):
    return tuple(int(s) if s.isdecimal() else s for s in re.split(r"(\d+)", pad.pad_number)), pad.pad_id


class _Compiler:
    def __init__(self, board, base, provenance, result):
        self.board = board
        self.contract = base.model_copy(deep=True)
        self.provenance = provenance
        self.result = result
        self.refs = canonical_refs(board)
        self.parts = {self.refs[c.id]: c for c in board.components}
        self.nets = ({n.name for n in board.nets} | {p.net for c in board.components for p in c.pads}) - {""}

    def ref(self, name):
        if not name or name not in self.refs:
            raise ValueError(f"Unknown or ambiguous component: {name!r}")
        return self.refs[name]

    def endpoints(self, source, target, source_pin, target_pin, net, receipt, *, budget=False):
        a, b = self.parts[self.ref(source)], self.parts[self.ref(target)]
        left = [p for p in a.pads if not source_pin or p.pad_number == source_pin]
        right = [p for p in b.pads if not target_pin or p.pad_number == target_pin]
        shared = ({p.net for p in left} & {p.net for p in right}) - {""}
        if not net and not budget:
            shared = {n for n in shared if not is_ground_net(n)}
        if not net and len(shared) == 1:
            net = next(iter(shared))
        if net not in shared:
            raise ValueError(f"No unique shared net for {source}.{source_pin} -> {target}.{target_pin}")
        endpoints = []
        for part, pads, role in ((a, left, "decoupling_cap_pwr"), (b, right, "ic_power_pin")):
            matches = sorted((p for p in pads if p.net == net), key=_pin_order)
            if len(matches) > 1:
                receipt.warnings.append(f"{part.designator}: multiple pads on {net}, selected {matches[0].pad_number}")
            endpoints.append(_endpoint(part, matches[0], "generic" if budget else role))
        receipt.resolved_refs = [self.ref(source), self.ref(target)]
        return endpoints

    def budget(self, data, receipt):
        spec = LengthBudgetSpec.model_validate(data)
        a, b = self.endpoints(spec.source_ref, spec.target_ref, spec.source_pin, spec.target_pin,
                              spec.net, receipt, budget=True)
        receipt.intent_id = spec.intent_id or "length_budget:" + _digest(
            [a.comp_id, a.pad_id, a.pad_number, b.comp_id, b.pad_id, b.pad_number, a.net])
        updated = self.contract.with_length_budget(
            a, b, spec.max_routed_len_mm, max_dist_mm=spec.max_dist_mm,
            intent_id=receipt.intent_id, strength=spec.strength, relax_policy=spec.relax_policy)
        return updated.decoupling[-1].model_dump()

    def prepare(self, section, data, old, receipt):
        if section == "layer_policy" and "locked_layers" in data:
            locks = {self.ref(k): v for k, v in old.locked_layers.items()}
            supplied = {self.ref(k): v for k, v in data["locked_layers"].items()}
            if len(supplied) != len(data["locked_layers"]):
                raise ValueError("Duplicate component in locked_layers")
            data["locked_layers"] = locks | supplied
            receipt.resolved_refs = list(supplied)
        if section == "diff_pairs" and old:
            if any(k in data and data[k] != getattr(old, k) for k in ("flow_chain", "positive_net", "negative_net")):
                data.setdefault("stages", [])
                data.setdefault("endpoint_refs", [])
            elif "stages" in data:
                data.setdefault("endpoint_refs", [])
        if section == "net_classes":
            data.setdefault("provenance", self.provenance)
            if not old:
                data.setdefault("clearance_mm", self.board.default_clearance_mm)
                data.setdefault("via_drill_mm", self.board.default_via_drill_mm)
                data.setdefault("via_diameter_mm", self.board.default_via_diameter_mm)
            if "neck_down" in data:
                data["width_profile"] = dict(nominal_width_mm=data.get("width_mm", getattr(old, "width_mm", None)),
                                             neck_down=data.pop("neck_down"), provenance=self.provenance)
        if section == "spatial_locks" and data.get("lock_type") == "forbid_zone":
            data.setdefault("comp_ref", "")
        if section == "decoupling" and receipt.kind != "length_budgets":
            if not old or {"target_ic", "target_pin", "power_net", "cap_ref"} & data.keys() - {"cap_ref"}:
                cap = data.get("cap_ref", getattr(old, "cap_ref", ""))
                target = data.get("target_ic", getattr(old, "target_ic", ""))
                pin = data.get("target_pin", "" if "target_ic" in data else getattr(old, "target_pin", ""))
                a, b = self.endpoints(cap, target, "", pin, data.get("power_net", getattr(old, "power_net", "")), receipt)
                data.update(cap_endpoint=a, target_endpoint=b, power_net=a.net, target_pin=b.pad_number,
                            cap_ref=a.designator, target_ic=b.designator)
        return data


    def validate(self, section, item, old, supplied, receipt):
        for key in ("zone_bbox", "region_bbox", "allowed_translation_region"):
            bbox = getattr(item, key, None)
            if bbox and (bbox.min_x_mm >= bbox.max_x_mm or bbox.min_y_mm >= bbox.max_y_mm):
                raise ValueError(f"Invalid {key} bounds")
        if section in ("manufacturing", "named_fab_preset"):
            check_profile(self.board, old, item, supplied)
            check_routing(self.board, self.contract.model_copy(update={section: item}), item)
        elif section == "layer_policy":
            if item.policy == "top_only" and "BOTTOM" in item.locked_layers.values():
                require_waiver(old, receipt, "top_only_allow_bottom")
        elif section == "module_groups":
            members = [self.ref(m) for m in item.members]
            if not members or len(set(members)) != len(members):
                raise ValueError("Expected distinct module members")
            for ref in [*item.core_locked_members, *item.template_offsets_mm, *([item.anchor_ref] if item.anchor_ref else [])]:
                if self.ref(ref) not in members:
                    raise ValueError(f"{ref!r} is not a member of {item.pack_id}")
            receipt.resolved_refs = members
        elif section == "zone_hints":
            packs = {g.pack_id for g in self.contract.module_groups}
            if not item.targets:
                raise ValueError("Zone hint requires targets")
            receipt.resolved_refs = [r if r in packs else self.ref(r) for r in item.targets + item.repel_from]
        elif section in ("spatial_locks", "component_keepouts", "mobility_policies", "anchor_hints"):
            if section == "spatial_locks" and item.lock_type == "forbid_zone":
                if not item.zone_bbox:
                    raise ValueError("forbid_zone requires zone_bbox")
                if not item.comp_ref:
                    return
            item.comp_ref = self.ref(item.comp_ref)
            receipt.resolved_refs = [item.comp_ref]
            if section == "mobility_policies":
                item.comp_id = self.parts[item.comp_ref].id
                for dep in item.electrical_dependencies:
                    if dep not in self.nets:
                        self.ref(dep)
            if section == "component_keepouts":
                item.except_refs = [self.ref(r) for r in item.except_refs]
                if not set(item.layer_ids) <= {12, *self.board.active_copper_layers}:
                    raise ValueError("Unknown keepout layer")
        elif section in ("diff_pairs", "net_classes", "layer_policies"):
            if section == "diff_pairs":
                nets = [item.positive_net, item.negative_net]
                if nets[0] == nets[1]:
                    raise ValueError("Differential nets must be distinct")
                receipt.resolved_refs = [self.ref(ref) for ref in item.flow_chain]
                resolve_contract_v2(self.board, Contractv2(diff_pairs=[item]))
            elif section == "net_classes":
                nets = item.nets
                if not nets:
                    raise ValueError("Net class requires nets")
            else:
                if item.layer_id not in self.board.active_copper_layers:
                    raise ValueError(f"Inactive layer {item.layer_id}")
                nets = item.net_filter + item.preferred_nets
            unknown = set(nets) - self.nets
            if unknown:
                raise ValueError(f"Unknown nets: {sorted(unknown)}")
            check_routing(self.board, self.contract, item)
        elif section == "equity_waivers":
            sources = [self.contract.layer_policy, *self.contract.module_groups, *self.contract.diff_pairs,
                       *self.contract.net_classes, *self.contract.decoupling]
            for source in sources:
                if source is self.contract.layer_policy:
                    if item.waived_rule not in ("top_only_allow_bottom", "layer_preference_override"):
                        continue
                elif not any(getattr(source, k, None) in item.target_refs for k in
                             ("pack_id", "name", "cap_ref", "intent_id")):
                    continue
                require_waiver(source, receipt, item.waived_rule, **item.parameters)

    def primitive(self, data, key, op, receipt):
        items = self.contract.intents
        uid = key or data.get("intent_id")
        if not uid:
            uid = primitive_id(self.board, self.contract, _PRIMITIVE.validate_python(data))
        receipt.intent_id = uid
        old = next((p for p in items if p.intent_id == uid), None)
        self.check_op(old, op)
        if old:
            receipt.kind, receipt.strength = old.kind, old.strength
        if op == "remove":
            check_edit(old, None, receipt)
            items.remove(old)
            self.contract.component_keepouts = [k for k in self.contract.component_keepouts if k.intent_id != uid]
            self.contract.net_classes = [nc for nc in self.contract.net_classes if nc.intent_id != uid]
            prov = f"intent:{uid}"
            self.contract.layer_policies = [lp for lp in self.contract.layer_policies if lp.provenance != prov]
            self.contract.intent_meta.pop(uid, None)
            return receipt
        merged = (old.model_dump() if old and op == "update" else {}) | data
        if old and merged.get("kind") != old.kind:
            raise ValueError("Cannot change primitive kind")
        p = _PRIMITIVE.validate_python(merged | {"intent_id": uid})
        receipt.kind, receipt.strength = p.kind, p.strength
        # Lower into a private list so authority is checked against canonical operands.
        trial = self.contract.model_copy(update={
            "intents": items.copy(),
            "component_keepouts": self.contract.component_keepouts.copy(),
            "net_classes": self.contract.net_classes.copy(),
            "layer_policies": self.contract.layer_policies.copy(),
        })
        compiled = compile_primitive(self.board, trial, p)
        check_edit(old, next(v for v in trial.intents if v.intent_id == uid), compiled)
        self.contract = trial
        return compiled

    @staticmethod
    def check_op(old, op):
        if op == "add" and old is not None:
            raise ValueError("Target already exists")
        if op in ("update", "remove") and old is None:
            raise ValueError("No matching target")

    def lookup(self, section, data, key, uid):
        model, field = _LIST[section]
        value = data.get(field, key)
        if field in ("comp_ref", "cap_ref"):
            value = self.refs.get(value, value)
        identity = str(value)
        if section == "spatial_locks" and "lock_type" in data:
            identity += ":" + data["lock_type"]
        if section == "layer_policies":
            identity += ":" + _digest([data.get("region_bbox"), sorted(data.get("net_filter", []))])
        items = getattr(self.contract, section)
        matches = []
        for item in items:
            if uid and uid == getattr(item, "intent_id", None):
                return model, item, uid
            current = getattr(item, field)
            if field in ("comp_ref", "cap_ref"):
                current = self.refs.get(current, current)
            if str(current) != str(value):
                continue
            if section == "spatial_locks" and data.get("lock_type", item.lock_type) != item.lock_type:
                continue
            if section == "layer_policies" and (sorted(item.net_filter) != sorted(data.get("net_filter", []))
                    or (item.region_bbox and item.region_bbox.model_dump()) != data.get("region_bbox")):
                continue
            matches.append(item)
        if len(matches) > 1:
            raise ValueError("Ambiguous target, supply intent_id")
        old = matches[0] if matches else None
        if old is None and key:
            data.setdefault(field, key)
        if not identity and section != "spatial_locks" and not old:
            raise ValueError(f"Missing {field}")
        return model, old, uid or getattr(old, "intent_id", "") or f"{section}:{identity}"

    def store(self, section, old, item, receipt):
        contract = self.contract
        if section in _SINGLE:
            setattr(contract, section, item)
            return
        items = getattr(contract, section)
        if section == "net_classes" and item:
            transfers = [nc for nc in items if nc is not old and set(nc.nets).intersection(item.nets)]
            for nc in transfers:
                require_waiver(nc, receipt, "allow_power_neck_down", min_width_mm=item.width_mm, max_length_mm=0)
            for nc in transfers:
                nc.nets = [n for n in nc.nets if n not in item.nets]
                if not nc.nets:
                    items.remove(nc)
        if old and section in ("decoupling", "diff_pairs"):
            stale = old.endpoint_refs if section == "diff_pairs" else [old.cap_endpoint, old.target_endpoint]
            contract.endpoint_refs = [e for e in contract.endpoint_refs if e not in stale]
        if not item:
            items.remove(old)
            contract.intent_meta.pop(receipt.intent_id, None)
        elif old:
            items[items.index(old)] = item
        else:
            items.append(item)


    def apply(self, section, data, receipt, op, key, uid):
        if section == "intents":
            return self.primitive(data, uid or key, op, receipt)
        if section == "intent_meta":
            meta = self.contract.intent_meta
            name = key or uid or data["intent_id"]
            receipt.intent_id = name
            old = meta.get(name)
            self.check_op(old, op)
            if op == "remove":
                check_edit(old, None, receipt)
                del meta[name]
            else:
                item = IntentMeta.model_validate((old.model_dump() if old else {"intent_id": name}) | data)
                if name != item.intent_id:
                    raise ValueError("intent_meta key and intent_id disagree")
                check_edit(old, item, receipt)
                meta[name] = item
                receipt.strength = item.strength
            return receipt
        if section == "length_budgets":
            section = "decoupling"
            if op != "remove":
                data = self.budget(data, receipt)
                uid = receipt.intent_id
        if section in _SINGLE:
            model = _SINGLE[section]
            old = getattr(self.contract, section)
            receipt.intent_id = uid or getattr(old, "intent_id", "") or section
        elif section in _LIST:
            model, old, receipt.intent_id = self.lookup(section, data, key, uid)
        else:
            raise ValueError(f"Unsupported section {section!r}")
        self.check_op(old, op)
        receipt.compiled_targets = [section]
        receipt.strength = getattr(old, "strength", "S1")
        if op == "remove":
            check_edit(old, None, receipt)
            if section in ("manufacturing", "named_fab_preset"):
                raise ValueError("H0_RULE_CONFLICT: cannot remove manufacturing limits")
            replacement = None if section == "confirmed_stackup" else (model() if section in _SINGLE else None)
            self.store(section, old, replacement, receipt)
            return receipt
        if old and getattr(old, "intent_id", "") and old.intent_id != receipt.intent_id:
            raise ValueError("Conflicting intent_id for existing record")
        data = self.prepare(section, data, old, receipt)
        if "intent_id" in model.model_fields:
            data["intent_id"] = receipt.intent_id
        if extra := data.keys() - model.model_fields.keys():
            raise ValueError(f"Unknown {section} fields: {sorted(extra)}")
        item = model.model_validate((old.model_dump() if old else {}) | data)
        receipt.strength = getattr(item, "strength", "S1")
        self.validate(section, item, old, data, receipt)
        check_edit(old, item, receipt)
        self.store(section, old, item, receipt)
        if section in ("net_classes", "diff_pairs", "layer_policies", "component_keepouts"):
            receipt.consumers = ["rust_router", "independent_auditor"]
        elif section == "confirmed_stackup":
            receipt.consumers = ["physics_plugins", "independent_auditor"]
        elif section in ("run_policy", "manufacturing", "named_fab_preset", "equity_waivers"):
            receipt.consumers = ["orchestrator"]
        else:
            receipt.consumers = ["hierarchical_seed", "cpsat_placer", "independent_auditor"]
        return receipt

    def edit(self, section, value, op="upsert", key="", uid="", kind=""):
        data = dict(value or {})
        uid = uid or data.get("intent_id", "")
        receipt = IntentReceipt(intent_id=uid or key or f"{section}:{len(self.result.receipts)}",
                                kind=kind or data.get("kind", section), status="COMPILED",
                                compiled_targets=[section])
        try:
            if value is None and op != "remove":
                raise ValueError("Operation requires value")
            if uid and data.get("intent_id", uid) != uid:
                raise ValueError("Conflicting intent_id")
            if section == "layer_policies":
                for alias, field in (("nets", "net_filter"), ("bbox", "region_bbox")):
                    if alias in data:
                        data[field] = data.pop(alias)
                if "operations" in data:
                    operations = data.pop("operations")
                    if not isinstance(operations, dict) or not operations.keys() <= {
                        "route_track", "place_via_land", "drill_through", "attach_to_copper",
                        "reserve_reference_corridor",
                    }:
                        raise ValueError("Invalid layer operations")
                    data.update(operations)
                if "layer_ids" in data:
                    layers = data.pop("layer_ids")
                    if not isinstance(layers, list) or not layers:
                        raise ValueError("Expected nonempty layer_ids")
                    for layer in layers:
                        self.edit(section, data | {"layer_id": layer}, op, key, uid)
                    return
            receipt = self.apply(section, data, receipt, op, key, uid)
            self.result.changes.append(f"{op}:{section}:{receipt.intent_id}")
            self.result.warnings.extend(receipt.warnings)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            message = f"{section} ({receipt.intent_id}): {exc}"
            receipt.status = "CONFLICTED"
            receipt.errors.append(message)
            receipt.compiled_targets = []
            self.result.errors.append(message)
        self.result.receipts.append(receipt)

    def run(self, patch):
        for operation in patch.operations:
            self.edit(operation.section, operation.value, operation.op, operation.key, operation.intent_id)
        for section in _SINGLE:
            if (value := getattr(patch, section)) is not None:
                self.edit(section, value)
        for section in _LIST:
            for value in getattr(patch, section) or []:
                self.edit(section, value)
        for name, value in (patch.diff_pair_max_vias or {}).items():
            self.edit("diff_pairs", {"max_vias": value}, "update", name, kind="diff_pair_max_vias")
        for ref, value in (patch.decoupling_targets or {}).items():
            data = value if isinstance(value, dict) else {"target_ic": value}
            self.edit("decoupling", data | {"cap_ref": ref}, kind="decoupling_targets")
        for key, value in (patch.decoupling_max_dist_mm or {}).items():
            matches = [d for d in self.contract.decoupling if d.power_net == key or
                       self.refs.get(d.cap_ref, d.cap_ref) == self.refs.get(key, key)]
            for match in matches or [None]:
                self.edit("decoupling", {"max_dist_mm": value}, "update", match.cap_ref if match else key,
                          match.intent_id if match else "", "decoupling_max_dist_mm")
        for budget in patch.length_budgets or []:
            self.edit("length_budgets", budget.model_dump())
        for neck in patch.net_class_neck_down or []:
            data = {"net_class_name": neck} if isinstance(neck, str) else dict(neck)
            name = data.pop("net_class_name", data.pop("name", ""))
            self.edit("net_classes", {"neck_down": WAIVER_DEFAULTS["allow_power_neck_down"] | data},
                      "update", name, kind="net_class_neck_down")
        for primitive in patch.intents:
            self.edit("intents", primitive.model_dump())
        for key, value in patch.intent_meta.items():
            self.edit("intent_meta", value.model_dump(), key=key)
        self.contract.schema_version = "2.1" if self.contract.intents or self.contract.intent_meta else "2.0"


def compile_intent_patch(board: BoardIRv2, base_contract: Contractv2, patch_data, *,
                         provenance="agent_intent_patch", current_revision=None, board_digest=None,
                         contract_digest=None, allow_unsupported_passthrough=False) -> IntentCompileResult:
    """Return both authored and endpoint-resolved views. Conflicts roll back the patch."""
    result = IntentCompileResult(contract=base_contract.model_copy(deep=True),
                                 resolved_v2=base_contract.model_copy(deep=True))
    try:
        if allow_unsupported_passthrough and isinstance(patch_data, dict):
            patch_data = _draft(patch_data, result)
        patch = IntentPatch.model_validate(patch_data)
        stale = [name for name, current in (("base_revision", current_revision),
                                             ("base_board_digest", board_digest),
                                             ("base_contract_digest", contract_digest))
                 if getattr(patch, name) is not None and getattr(patch, name) != current]
        if stale:
            raise ValueError(f"Stale patch: {', '.join(stale)}")
        compiler = _Compiler(board, base_contract, provenance, result)
        compiler.run(patch)
        if not result.errors:
            resolved, warnings = resolve_contract_v2(board, compiler.contract)
            result.contract = compiler.contract
            result.resolved_v2 = resolved
            result.warnings.extend(w for w in warnings if w not in base_contract.ambiguities)
    except (ValidationError, ValueError) as exc:
        result.errors.append(str(exc))
        result.receipts.append(IntentReceipt(intent_id="patch", kind="intent_patch", status="CONFLICTED",
                                             errors=[str(exc)]))
    if result.errors:
        result.changes.clear()
    return result
