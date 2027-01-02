"""Deterministic Pass 0 floorplan preferences, in board coordinates (+Y north)."""

from ..protocol import BoardIRv2, Contractv2, ZoneHint


def derive_urban_zone_hints(board: BoardIRv2, contract: Contractv2) -> list[ZoneHint]:
    """Retain explicit preferences verbatim, including hints authored for whole packs."""
    parts = {ref: c for c in board.components for ref in (c.id, c.designator)}
    packs = {g.pack_id: g.members for g in contract.module_groups}
    hints = list(contract.zone_hints)
    occupied = {h.hint_id for h in hints}
    explicit_zone, explicit_flow, explicit_repel = set(), set(), set()
    target_refs = {}

    def ids(refs):
        return {parts[m].id for ref in refs for m in packs.get(ref, [ref]) if m in parts}

    for hint in hints:
        targets = ids(hint.targets)
        # Preserve direct target spelling. Address pack members individually by
        # ID so an inferred flow never moves the entire pack into one stage.
        for ref in hint.targets:
            for cid in ids([ref]):
                target_refs[cid] = cid if ref in packs else ref
        if hint.preferred_zone or hint.zone_bbox:
            explicit_zone.update(targets)
        if hint.flow_axis:
            explicit_flow.update(targets)
        for other in ids(hint.repel_from):
            explicit_repel.update(frozenset((cid, other)) for cid in targets)

    def infer(key, components, **kwargs):
        targets = [target_refs.get(c.id, c.designator) for c in components]
        if targets:
            base, suffix = key, 1
            while key in occupied:
                key = f"{base}:{suffix}"
                suffix += 1
            hints.append(ZoneHint(hint_id=key, targets=targets, **kwargs))
            occupied.add(key)

    locks = {parts[lock.comp_ref].id: lock.edge for lock in contract.spatial_locks
             if lock.lock_type == "board_edge" and lock.comp_ref in parts}
    edges = {}
    power, sensitive = [], []
    for c in sorted(board.components, key=lambda c: c.id):
        if c.id in locks or c.designator.upper().startswith(("USB", "J", "CON")):
            edge = locks.get(c.id)
            if edge in (None, "ANY") and board.board_outline_bbox:
                l, b, r, t = board.board_outline_bbox.bounds
                gaps = dict(LEFT=abs(c.x_mm-l), RIGHT=abs(r-c.x_mm),
                            TOP=abs(t-c.y_mm), BOTTOM=abs(c.y_mm-b))
                edge = min(gaps, key=gaps.get)
            if edge and edge != "ANY":
                edges[c.id] = edge
                if c.id not in explicit_zone:
                    infer(f"edge:{c.id}", [c], preferred_zone=f"EDGE_{edge}",
                          rationale="Preserve connector access at its mounting edge.")
        label = " ".join((c.designator, c.value, c.device_title, c.package, c.group_id)).upper()
        if any(k in label for k in ("LDO", "DCDC", "DC-DC", "TPS", "HEATER", "MOSFET", "REGULATOR")):
            power.append(c)
        elif any(k in label for k in ("IMU", "LSM6", "BMP", "MMC", "ANALOG")):
            sensitive.append(c)

    for pair in contract.diff_pairs:
        refs = pair.flow_chain or [s.comp_id for s in pair.stages]
        chain = [parts[r] for r in refs if r in parts]
        if len(chain) < 2:
            continue
        a, b = chain[0], chain[-1]
        dx, dy = b.x_mm - a.x_mm, b.y_mm - a.y_mm
        axis = ("+X" if dx >= 0 else "-X") if abs(dx) >= abs(dy) else ("+Y" if dy >= 0 else "-Y")
        axis = dict(LEFT="+X", RIGHT="-X", BOTTOM="+Y", TOP="-Y").get(edges.get(a.id), axis)
        infer(f"flow:{pair.name}", [c for c in chain if c.id not in explicit_flow], flow_axis=axis,
              rationale="Order differential stages inward from the connector.")

    # Group identical remaining sets to retain one thermal hint in the common case.
    thermal = {}
    for source in power:
        remaining = tuple(c.designator for c in sensitive if frozenset((source.id, c.id)) not in explicit_repel)
        if remaining:
            thermal.setdefault(remaining, []).append(source)
    for repel_from, sources in thermal.items():
        infer("thermal:power", sources, repel_from=list(repel_from),
              min_separation_mm=6.0, rationale="Reduce sensor heating and switching noise.")
    return hints
