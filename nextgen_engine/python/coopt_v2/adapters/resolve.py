"""Resolve legacy component references to exact PCB pad identities."""

from collections import defaultdict

from pydantic import BaseModel

from cpco.ir import BoardIR
from cpco.orchestrator.coopt import derive_default_contract

from .._geometry import pad_center_world
from ..protocol import BoardIRv2, ComponentPoseV2, Contractv2, DiffPairStageRef, TypedEndpointRef


def _legacy_board(board):
    fields = board.model_dump()
    fields["copper_layer_count"] = board.copper_layer_count
    fields["keepouts"] = [
        dict(id=region.region_id, bbox=region.bbox.model_dump(), layer_id=layer, prohibit_types=region.prohibit_types)
        for region in board.geometry_regions if region.kind == "keepout" for layer in (region.layer_ids or [12])
    ]
    return BoardIR.model_validate(fields)


def _endpoint(comp, pad, role):
    return TypedEndpointRef(comp_id=comp.id, designator=comp.designator, pad_number=pad.pad_number,
                            pad_id=pad.pad_id, net=pad.net, role=role)


def _unique_endpoints(endpoints):
    return list({(e.comp_id, e.pad_number, e.pad_id, e.net, e.role): e for e in endpoints}.values())


def resolve_contract_v2(board: BoardIRv2, legacy_contract=None) -> tuple[Contractv2, list[str]]:
    """Convert a legacy or v2 contract, retaining unresolved references as diagnostics."""
    if legacy_contract is None:
        legacy_contract = derive_default_contract(_legacy_board(board))
    if isinstance(legacy_contract, Contractv2):
        contract = legacy_contract.model_copy(deep=True)
    else:
        raw = legacy_contract.model_dump() if isinstance(legacy_contract, BaseModel) else dict(legacy_contract)
        if raw.get("schema_version", "1.0") not in ("1.0", "2.0"):
            raise ValueError(f"Unsupported contract schema version {raw['schema_version']!r}")
        contract = Contractv2.model_validate({**raw, "schema_version": "2.0"})
    warnings = list(contract.ambiguities)
    by_id = {comp.id: comp for comp in board.components}
    by_designator = defaultdict(list)
    for comp in board.components:
        by_designator[comp.designator].append(comp)

    def lookup(ref, context):
        if ref in by_id:
            return by_id[ref]
        matches = by_designator[ref]
        if len(matches) == 1:
            return matches[0]
        warnings.append(f"{context}: {ref!r} {'matches multiple components' if matches else 'has no component'}")
        return None

    def check_typed(endpoint):
        comp = by_id.get(endpoint.comp_id)
        candidates = [] if comp is None or comp.designator != endpoint.designator else [
            p for p in comp.pads if p.pad_number == endpoint.pad_number and p.net == endpoint.net
            and (not endpoint.pad_id or p.pad_id == endpoint.pad_id)
        ]
        if len(candidates) != 1:
            raise ValueError(f"Typed endpoint {endpoint.designator}.{endpoint.pad_number} on {endpoint.net!r} "
                             f"matches {len(candidates)} PCB pads")
        return _endpoint(comp, candidates[0], endpoint.role)

    for policy in contract.mobility_policies:
        comp = by_id.get(policy.comp_id) or lookup(policy.comp_ref, "Mobility policy")
        policy.comp_id = comp.id if comp else ""

    endpoints = [check_typed(e) for e in contract.endpoint_refs]
    for pair in contract.diff_pairs:
        explicit = [check_typed(e) for e in pair.endpoint_refs]
        if pair.stages:
            if pair.flow_chain:
                parts = [lookup(ref, f"Diff pair {pair.name}") for ref in pair.flow_chain]
                if [part.id for part in parts if part is not None] != [stage.comp_id for stage in pair.stages]:
                    raise ValueError(f"Typed stages for differential pair {pair.name!r} do not match flow_chain order")
            for stage in pair.stages:
                if stage.comp_id not in by_id or by_id[stage.comp_id].designator != stage.designator:
                    raise ValueError(f"Invalid differential stage component {stage.designator!r}")
                stage.endpoint_refs = [check_typed(e) for e in stage.endpoint_refs]
                if any(e.comp_id != stage.comp_id for e in stage.endpoint_refs):
                    raise ValueError(f"Differential endpoints do not belong to stage {stage.designator!r}")
        else:
            for index, ref in enumerate(pair.flow_chain):
                comp = lookup(ref, f"Diff pair {pair.name}")
                if comp is None:
                    continue
                members = [e for e in explicit if e.comp_id == comp.id]
                for polarity, net in (("pos", pair.positive_net), ("neg", pair.negative_net)):
                    if any(e.net == net for e in members):
                        continue
                    candidates = sorted((p for p in comp.pads if p.net == net),
                                        key=lambda p: (p.pad_number, p.pad_id))
                    if len(candidates) != 1:
                        labels = ", ".join(f"{p.pad_number}/{p.pad_id}" for p in candidates) or "no pads"
                        warnings.append(f"Diff pair {pair.name}: {comp.designator} on {net}: {labels}"
                                        + (" (ambiguous stage; specify typed endpoints)" if candidates else ""))
                        continue
                    if index:
                        members.append(_endpoint(comp, candidates[0], f"diff_{polarity}_in"))
                    if index < len(pair.flow_chain) - 1 or not index:
                        members.append(_endpoint(comp, candidates[0], f"diff_{polarity}_out"))
                pair.stages.append(DiffPairStageRef(comp_id=comp.id, designator=comp.designator, endpoint_refs=members))
        pair.endpoint_refs = _unique_endpoints([*explicit, *(e for stage in pair.stages for e in stage.endpoint_refs)])
        endpoints.extend(pair.endpoint_refs)

    for pair in contract.decoupling:
        context = f"Decoupling {pair.cap_ref or '?'} -> {pair.target_ic or '?'}"
        if pair.cap_endpoint:
            pair.cap_endpoint = check_typed(pair.cap_endpoint)
        if pair.target_endpoint:
            pair.target_endpoint = check_typed(pair.target_endpoint)
        cap = by_id[pair.cap_endpoint.comp_id] if pair.cap_endpoint else lookup(pair.cap_ref, context)
        target = by_id[pair.target_endpoint.comp_id] if pair.target_endpoint else lookup(pair.target_ic, context)
        if cap is None or target is None:
            continue
        target_pads = [pad for pad in target.pads if not pair.target_pin or pad.pad_number == pair.target_pin]
        explicit_nets = {e.net for e in (pair.cap_endpoint, pair.target_endpoint) if e}
        if pair.power_net:
            explicit_nets.add(pair.power_net)
        if len(explicit_nets) > 1:
            raise ValueError(f"{context}: typed endpoints disagree on the power net")
        shared_nets = {p.net for p in cap.pads} & {p.net for p in target_pads} - {""}
        if not explicit_nets and len(shared_nets) != 1:
            warnings.append(f"{context}: cannot identify a unique shared power net from {sorted(shared_nets)}")
            continue
        pair.power_net = next(iter(explicit_nets or shared_nets))
        cap_pads = [p for p in cap.pads if p.net == pair.power_net and (
            not pair.cap_endpoint or (p.pad_number, p.pad_id) == (pair.cap_endpoint.pad_number, pair.cap_endpoint.pad_id)
        )]
        target_pads = [p for p in target_pads if p.net == pair.power_net and (
            not pair.target_endpoint or (p.pad_number, p.pad_id) == (
                pair.target_endpoint.pad_number, pair.target_endpoint.pad_id
            )
        )]
        if not cap_pads or not target_pads:
            warnings.append(f"{context}: no matching capacitor/IC pad pair on {pair.power_net!r}")
            continue
        cap_pose, target_pose = ComponentPoseV2.from_component(cap), ComponentPoseV2.from_component(target)
        choices = [(pad_center_world(c, cap_pose).distance(pad_center_world(t, target_pose)), c, t)
                   for c in cap_pads for t in target_pads]
        _, c, t = min(choices, key=lambda item: (round(item[0], 9), item[1].pad_number, item[1].pad_id,
                                                item[2].pad_number, item[2].pad_id))
        if len(cap_pads) > 1 or len(target_pads) > 1:
            warnings.append(f"{context}: multiple pads share {pair.power_net!r}; candidates "
                            f"{sorted(p.pad_number for p in cap_pads)} / {sorted(p.pad_number for p in target_pads)}, "
                            f"selected nearest {c.pad_number} / {t.pad_number}")
        pair.cap_endpoint = pair.cap_endpoint or _endpoint(cap, c, "decoupling_cap_pwr")
        pair.target_endpoint = pair.target_endpoint or _endpoint(target, t, "ic_power_pin")
        pair.cap_ref, pair.target_ic = cap.designator, target.designator
        endpoints.extend((pair.cap_endpoint, pair.target_endpoint))
    contract.endpoint_refs = _unique_endpoints(endpoints)
    contract.ambiguities = list(dict.fromkeys(warnings))
    return contract, list(contract.ambiguities)
