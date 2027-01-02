"""Resolve legacy component references to exact PCB pad identities."""

from collections import defaultdict

from pydantic import BaseModel
from shapely.geometry import MultiPoint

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


def _boundary_lands(comp, adjacent, pair, candidates):
    """Order redundant lands by distance to the adjacent differential port."""
    if adjacent is None:
        return candidates
    pose = ComponentPoseV2.from_component(adjacent)
    points = [pad_center_world(p, pose) for p in adjacent.pads if p.net in (pair.positive_net, pair.negative_net)]
    if not points:
        return candidates
    center = MultiPoint(points).centroid
    pose = ComponentPoseV2.from_component(comp)
    # Stable sort preserves the pad-number / pad-ID tie break.
    return sorted(candidates, key=lambda p: round(pad_center_world(p, pose).distance(center), 9))


def _through_lands(comp, previous, following, pair):
    """Infer only a two-port pass-through with distinct, unambiguous neighbours."""
    pose = ComponentPoseV2.from_component(comp)
    ports = {}
    for net in (pair.positive_net, pair.negative_net):
        pads = [p for p in comp.pads if p.net == net]
        if len(pads) != 2:
            return {}
        costs = []
        projection = []
        x, y = (pad_center_world(p, pose) for p in pads)
        span = x.distance(y)
        if span <= 1e-6:
            return {}
        for adjacent in (previous, following):
            if adjacent is None:
                return {}
            other = ComponentPoseV2.from_component(adjacent)
            pins = [pad_center_world(p, other) for p in adjacent.pads if p.net == net]
            if not pins:
                return {}
            center = MultiPoint(pins).centroid
            a, b = (pad_center_world(p, pose).distance(center) for p in pads)
            costs.append(a - b)
            projection.append((a*a - b*b + span*span) / (2 * span*span))
        # A neighbour can lie between the two lands. Compare the two
        # one-to-one assignments instead of choosing both ports greedily.
        if min(projection) >= 1 or max(projection) <= 0 or abs(costs[0] - costs[1]) <= 1e-6:
            return {}
        ports[net] = pads if costs[0] < costs[1] else pads[::-1]
    return ports


def resolve_contract_v2(board: BoardIRv2, legacy_contract=None) -> tuple[Contractv2, list[str]]:
    """Convert a legacy or v2 contract, retaining unresolved references as diagnostics."""
    derived = legacy_contract is None
    if derived:
        legacy_contract = derive_default_contract(_legacy_board(board))
    if isinstance(legacy_contract, Contractv2):
        contract = legacy_contract.model_copy(deep=True)
    else:
        raw = legacy_contract.model_dump() if isinstance(legacy_contract, BaseModel) else dict(legacy_contract)
        if raw.get("schema_version", "1.0") not in ("1.0", "2.0", "2.1"):
            raise ValueError(f"Unsupported contract schema version {raw['schema_version']!r}")
        if raw.get("schema_version", "1.0") == "1.0":
            raw["schema_version"] = "2.0"
        contract = Contractv2.model_validate(raw)
    if contract.intents or contract.intent_meta:
        contract.schema_version = "2.1"
    if derived:
        for rule in contract.net_classes:
            rule.provenance = "legacy_derived_contract"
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

    contract.component_keepouts = [
        rule for rule in contract.component_keepouts
        if lookup(rule.comp_ref, "Component keepout") is not None
    ]

    endpoints = [check_typed(e) for e in contract.endpoint_refs]
    for pair in contract.diff_pairs:
        if derived and board.native_rules:
            native = board.native_rules
            if native.pair_width_mm is not None:
                pair.width_mm = native.pair_width_mm
            if native.pair_gap_mm is not None:
                pair.gap_mm = native.pair_gap_mm
            pair.max_skew_mm = native.pair_skew_mm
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
            parts = [lookup(ref, f"Diff pair {pair.name}") for ref in pair.flow_chain]
            for index, comp in enumerate(parts):
                if comp is None:
                    continue
                members = [e for e in explicit if e.comp_id == comp.id and e.role != "generic"]
                interior = 0 < index < len(parts) - 1
                # Only derive roles for automatically generated flow chains.
                # Preserve user-supplied ambiguity and explicit role assignments.
                through = (_through_lands(comp, parts[index - 1], parts[index + 1], pair)
                           if derived and interior and not members else {})
                for polarity, net in (("pos", pair.positive_net), ("neg", pair.negative_net)):
                    typed = {e.role for e in members if e.net == net}
                    candidates = sorted((p for p in comp.pads if p.net == net),
                                        key=lambda p: (p.pad_number, p.pad_id))
                    context = f"Diff pair {pair.name}: {comp.designator} on {net}"
                    if not candidates:
                        warnings.append(f"{context}: no pads")
                        continue
                    roles = [f"diff_{polarity}_in"] if index else []
                    if index < len(parts) - 1 or not index:
                        roles.append(f"diff_{polarity}_out")
                    if len(candidates) > 1:
                        labels = ", ".join(f"{p.pad_number}/{p.pad_id}" for p in candidates)
                        if interior:
                            if net in through:
                                members.extend(_endpoint(comp, pad, role)
                                               for pad, role in zip(through[net], roles))
                                warnings.append(f"{context}: inferred in/out by distinct adjacent stages")
                                continue
                            if not typed.issuperset(roles):
                                pair.intent_status = "ambiguous"
                                warnings.append(f"{context}: {labels} (ambiguous stage; specify typed endpoints)")
                            continue
                        if roles[0] not in typed:
                            adjacent = parts[1 if index == 0 else -2] if len(parts) > 1 else None
                            candidates = _boundary_lands(comp, adjacent, pair, candidates)
                            primary = candidates[0]
                            warnings.append(f"{context}: {labels} (ambiguous boundary, selected "
                                            f"{primary.pad_number}/{primary.pad_id} as primary)")
                        assigned = {(e.pad_number, e.pad_id) for e in members if e.role in roles and e.net == net}
                        if not assigned:
                            assigned.add((candidates[0].pad_number, candidates[0].pad_id))
                        extras = [p for p in candidates if (p.pad_number, p.pad_id) not in assigned]
                        explicit.extend(_endpoint(comp, p, "generic") for p in extras)
                    members.extend(_endpoint(comp, candidates[0], role) for role in roles if role not in typed)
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
    from ..planner.mating import resolve_edge_locks
    contract.spatial_locks = resolve_edge_locks(board, contract.spatial_locks)
    contract.ambiguities = list(dict.fromkeys(warnings))
    return contract, list(contract.ambiguities)
