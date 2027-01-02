"""Read-only component, schematic and connectivity projections."""
from collections import defaultdict
from math import hypot

from cpco.pack.clustering import classify_component, is_ground_net, is_power_net

from .._geometry import courtyard_world, pad_center_world, silkscreen_world
from ..protocol.base import BBox2D
from ..protocol.constraints import resolve_mobility_policies
from ..protocol.rules import dedicated_plane_nets
from .models import COMPONENT_SECTIONS

_PASSIVES = {"CAPACITOR", "RESISTOR", "INDUCTOR", "PASSIVE"}
_ICS = {"IC", "POWER_REGULATOR", "MCU", "SENSOR", "USB_BRIDGE"}
_BOM = {"designator", "package", "value", "device_title", "symbol_title", "tags", "lcsc_part",
        "lcsc_part_name", "manufacturer_part", "manufacturer", "description", "metadata_unknowns"}
_PIN = {"pad_number", "pad_id", "pin_name", "pin_type", "pin_name_source", "net", "rel_x_mm",
        "rel_y_mm", "width_mm", "height_mm", "is_through_hole"}


def _refs(c):
    return {c.id, c.designator} - {""}


def mobility(session, comp):
    contract = session.contract
    refs = _refs(comp)
    locks = [s for s in contract.spatial_locks if s.comp_ref in refs]
    policy = resolve_mobility_policies(session.board, contract).get(comp.id)
    group = next((g for g in contract.module_groups if refs.intersection(g.members)), None)
    reasons = ["component_locked"] if comp.locked else []
    reasons.extend(f"spatial_lock:{s.lock_type}" for s in locks if s.lock_type in {"fixed", "board_edge"})
    if policy and policy.mode in {"fixed", "rigid_member"}:
        reasons.append(f"mobility_policy:{policy.mode}")
    if group and group.mode == "rigid" and (
        group.anchor_ref in refs or refs.intersection(group.core_locked_members)
        or not group.supports_elastic_shift(comp.designator, policy)
    ):
        reasons.append("rigid_group_anchor_or_fixed_member")
    return dict(movable=not reasons, locked=comp.locked, fixed_reasons=reasons,
                spatial_locks=[s.model_dump(mode="json") for s in locks],
                module_group=group.model_dump(mode="json") if group else None,
                mobility_policy=policy.model_dump(mode="json") if policy else None)


def _has_position(c):
    return c.sch_sheet and c.sch_x is not None and c.sch_y is not None


def _sch_distance(a, b):
    if _has_position(a) and _has_position(b) and a.sch_sheet == b.sch_sheet:
        return hypot(a.sch_x - b.sch_x, a.sch_y - b.sch_y)


def _schematic(c, board):
    nearby = []
    if _has_position(c):
        for note in board.schematic_text_notes:
            if note.get("sheet") == c.sch_sheet and None not in (note.get("x"), note.get("y")):
                x, y = note["x"], note["y"]
                nearby.append(dict(text=note["text"], distance=hypot(x - c.sch_x, y - c.sch_y), x=x, y=y))
    nearby.sort(key=lambda n: (n["distance"], n["text"], n["x"], n["y"]))
    return dict(sch_sheet=c.sch_sheet, sch_sheet_title=c.sch_sheet_title,
                sch_x=c.sch_x, sch_y=c.sch_y, nearest_text_notes=nearby[:3],
                same_sheet_note_count=len(nearby))


def _world_side(c, p):
    center = pad_center_world(p, c)
    x, y = center.x - c.x_mm, center.y - c.y_mm
    if hypot(x, y) < 1e-9:
        return "C"
    if abs(x) >= abs(y):
        return "E" if x > 0 else "W"
    return "N" if y > 0 else "S"


def _bom(c, role):
    silk = silkscreen_world(c, c)
    return dict(**c.model_dump(mode="json", include=_BOM), comp_id=c.id, role=role, pad_count=len(c.pads),
                pose=c.model_dump(include={"x_mm", "y_mm", "angle_deg", "layer"}),
                courtyard_bbox=BBox2D.from_bounds(courtyard_world(c, c).bounds).model_dump(),
                silkscreen_bbox=BBox2D.from_bounds(silk.bounds).model_dump() if silk is not None else None)


def _matches(c, role, f):
    search = " ".join([c.designator, c.value, c.device_title, c.lcsc_part, c.manufacturer_part,
                       c.description, *c.tags]).casefold()
    return (role == f.get("role", role).upper() and c.layer == f.get("layer", c.layer).upper()
            and c.locked == f.get("locked", c.locked)
            and ("net" not in f or any(p.net == f["net"] for p in c.pads))
            and ("tag" not in f or any(f["tag"].casefold() in t.casefold() for t in c.tags))
            and f.get("package", "").casefold() in c.package.casefold()
            and f.get("search", "").casefold() in search)


class _Connectivity:
    """Build the same index for all modes, including pads absent from native net summaries."""

    def __init__(self, session, components):
        self.board, self.contract = session.board, session.contract
        self.parts = sorted(components, key=lambda c: (c.designator, c.id))
        self.roles = {c.id: classify_component(c) for c in self.parts}
        self.native = {n.name: n for n in self.board.nets}
        self.by_net = defaultdict(list)
        self.by_part = defaultdict(set)
        for c in self.parts:
            for p in sorted(c.pads, key=lambda p: (p.pad_number, p.pad_id)):
                if p.net:
                    self.by_net[p.net].append((c, p))
                    self.by_part[c.id].add(p.net)
        self.names = sorted(self.native.keys() | self.by_net.keys())
        self.planes = dedicated_plane_nets(self.board, self.contract)
        self.power = {d.power_net for d in self.contract.decoupling if d.power_net}
        self.pairs = {name: pair for pair in [*self.board.diff_pairs, *self.contract.diff_pairs]
                      for name in (pair.positive_net, pair.negative_net)}
        self.classes = {name: nc for nc in self.contract.net_classes for name in nc.nets}

    def flags(self, net):
        kind = ((self.native[net].net_type or "") if net in self.native else "").lower()
        ground = kind == "ground" or is_ground_net(net)
        power = kind == "power" or net in self.power or is_power_net(net)
        return dict(is_power=power and not ground, is_ground=ground)

    def select(self, refs, unknowns):
        if refs is None:
            return self.parts
        remaining = set(refs)
        selected = [c for c in self.parts if remaining.intersection(_refs(c))]
        for c in selected:
            remaining.difference_update(_refs(c))
        unknowns.extend(f"unresolved_ref:{r}" for r in sorted(remaining))
        return selected

    def ownership(self, c):
        nets = sorted(n for n in self.by_part[c.id] if not self.flags(n)["is_ground"])
        candidates, shared = [], []
        for net in nets:
            targets = defaultdict(list)
            for part, pad in self.by_net[net]:
                targets[part.id].append(pad)
            for part in self.parts:
                if part.id not in targets:
                    continue
                role = self.roles[part.id]
                if self.roles[c.id] in _PASSIVES and role in _ICS:
                    pins = targets[part.id]
                    explicit = any(d.cap_ref in _refs(c) and d.target_ic in _refs(part)
                                   and (not d.power_net or d.power_net == net) for d in self.contract.decoupling)
                    candidates.append(dict(
                        net=net, target_ic=part.designator, target_role=role,
                        target_pins=[p.model_dump(include=_PIN) for p in pins],
                        pcb_dist_mm=hypot(c.x_mm - part.x_mm, c.y_mm - part.y_mm),
                        sch_dist=_sch_distance(c, part), is_explicit_decoupling_target=explicit,
                        multi_pin_ambiguous=len(pins) > 1,
                    ))
                elif self.roles[c.id] in _ICS and role in _PASSIVES:
                    shared.append(dict(net=net, designator=part.designator, comp_id=part.id, role=role))
        bound = [d.model_dump(mode="json") for d in self.contract.decoupling if d.target_ic in _refs(c)]
        return dict(non_ground_nets=nets, ownership_candidates=candidates,
                    explicit_decoupling_caps=bound, shared_rail_passives=shared)

    def summary(self, name):
        native, pair = self.native.get(name), self.pairs.get(name)
        return dict(name=name, pad_count=len(self.by_net[name]), net_type=native.net_type if native else None,
                    diff_pair_name=pair.name if pair else native.diff_pair_name if native else None,
                    **self.flags(name))

    def endpoint(self, c, p):
        point = pad_center_world(p, c)
        nc, pair = self.classes.get(p.net), self.pairs.get(p.net)
        width = nc.width_mm if nc else self.board.default_track_width_mm
        clearance = nc.clearance_mm if nc else self.board.default_clearance_mm
        if pair and hasattr(pair, "width_mm"):
            width = max(width, 2 * pair.width_mm + pair.gap_mm)
        return dict(designator=c.designator, comp_id=c.id, comp_role=self.roles[c.id],
                    **p.model_dump(include=_PIN), world_xy=[point.x, point.y],
                    estimated_corridor_width_mm=width + 2 * clearance)

    def module(self, group, unknowns):
        members = self.select(group.members, unknowns)
        refs = {ref for c in members for ref in _refs(c)}
        ids = {c.id for c in members}
        cut = [n for n in self.names if any(c.id in ids for c, _ in self.by_net[n])
               and any(c.id not in ids for c, _ in self.by_net[n])]
        internal = [d.model_dump(mode="json") for d in self.contract.decoupling
                    if d.cap_ref in refs and d.target_ic in refs]
        return dict(**group.model_dump(mode="json"), internal_decoupling=internal, external_cut_nets=cut)

    def subcircuit(self, seeds, hops, include_rails):
        distance = {c.id: 0 for c in seeds}
        frontier = set(distance)
        nets = set()
        for depth in range(1, min(max(hops, 1), 3) + 1):
            adjacent = {n for cid in frontier for n in self.by_part[cid]} - nets
            if not include_rails:
                adjacent = {n for n in adjacent if not any(self.flags(n).values()) and n not in self.planes}
            nets.update(adjacent)
            frontier = {c.id for n in adjacent for c, _ in self.by_net[n]} - distance.keys()
            distance.update(dict.fromkeys(frontier, depth))
            if not frontier:
                break
        found = [dict(comp_id=c.id, designator=c.designator, role=self.roles[c.id], hops=distance[c.id])
                 for c in self.parts if c.id in distance]
        neighbors = []
        for c in self.parts:
            if c in seeds:
                continue
            nearest = min(((d, s.designator) for s in seeds if (d := _sch_distance(s, c)) is not None),
                          default=None)
            if nearest:
                neighbors.append(dict(comp_id=c.id, designator=c.designator,
                                      distance=nearest[0], seed_ref=nearest[1]))
        neighbors.sort(key=lambda row: row["distance"])
        return dict(components=sorted(found, key=lambda row: row["hops"]),
                    connecting_nets=sorted(nets), schematic_neighbors=neighbors)


class ComponentsMixin:
    def query_components(self, refs=None, filter=None, sections=None, cursor=None, limit=20):
        sections = ["bom", "pins"] if sections is None else sections
        if not set(sections).issubset(COMPONENT_SECTIONS):
            raise ValueError("Unknown component section")
        filters = {k: v for k, v in (filter or {}).items() if v is not None}
        index = _Connectivity(self.session, self.components)
        unknowns = []
        matches = {c.id: c for c in index.select(refs, unknowns) if _matches(c, index.roles[c.id], filters)}
        assumptions = ["Component roles and rail classifications use library metadata and naming heuristics."]
        if "ownership" in sections:
            assumptions.append("Shared nets suggest ownership. PCB distances are between component origins.")
        result = self.page([dict(comp_id=c.id, designator=c.designator) for c in matches.values()],
                           cursor, limit, "components", unknowns=unknowns, assumptions=assumptions,
                           evidence_level="HEURISTIC_ESTIMATE" if "ownership" in sections else "ELECTRICAL_CONNECTIVITY")
        kb = getattr(self.session, "component_kb", None)
        for row in result.data["components"]:
            c = matches[row["comp_id"]]
            if "bom" in sections:
                bom_row = _bom(c, index.roles[c.id])
                if kb is not None:
                    bom_row["kb_enrichment"] = kb.enrich_component_facts(c)
                row["bom"] = bom_row
            if "pins" in sections:
                row["pins"] = [dict(**p.model_dump(include=_PIN), world_side=_world_side(c, p),
                                    **index.flags(p.net))
                               for p in sorted(c.pads, key=lambda p: (p.pad_number, p.pad_id))]
            if "schematic" in sections:
                row["schematic"] = _schematic(c, index.board)
                if not _has_position(c):
                    result.unknowns.append(f"no_schematic_position:{c.designator}")
            if "ownership" in sections:
                row["ownership"] = index.ownership(c)
            if "mobility" in sections:
                row["mobility"] = mobility(self.session, c)
        if result.unknowns:
            result.status = "partial"
        return result

    def query_topology(self, mode, net=None, module_id=None, seed_refs=None, hops=1,
                       include_rails=False, comp_ref=None, pin_or_net=None, cursor=None, limit=20):
        index = _Connectivity(self.session, self.components)
        unknowns = []
        options = dict(evidence_level="ELECTRICAL_CONNECTIVITY", unknowns=unknowns)
        if mode == "module":
            groups = sorted(index.contract.module_groups, key=lambda g: g.pack_id)
            if module_id is None:
                return self.page([g.model_dump(mode="json") for g in groups], cursor, limit, "modules", **options)
            group = next((g for g in groups if g.pack_id == module_id), None)
            if group is None:
                raise ValueError(f"Unknown module: {module_id}")
            return self.result({"module": index.module(group, unknowns)}, **options)

        if mode == "subcircuit":
            if not seed_refs:
                raise ValueError("subcircuit requires seed_refs")
            seeds = index.select(seed_refs, unknowns)
            unknowns.extend(f"no_schematic_position:{c.designator}" for c in seeds if not _has_position(c))
            data = index.subcircuit(seeds, hops, include_rails)
            return self.group_page(data, list(data), cursor, limit, **options)

        if mode == "net" and net is None:
            return self.page([index.summary(n) for n in index.names], cursor, limit, "nets", **options)

        options["assumptions"] = [
            "Estimated corridor is the trace or pair width plus clearance on each side, without obstacle checks."
        ]
        if mode == "net":
            if net not in index.names:
                raise ValueError(f"Unknown net: {net}")
            nc, pair = index.classes.get(net), index.pairs.get(net)
            data = index.native[net].model_dump(mode="json") if net in index.native else {}
            data.update(index.summary(net), net_class=nc.model_dump(mode="json") if nc else None,
                        diff_pair=pair.model_dump(mode="json") if pair else None,
                        dedicated_plane=net in index.planes)
            endpoints = [index.endpoint(c, p) for c, p in index.by_net[net]]
            return self.page(endpoints, cursor, limit, "endpoints", data=data, **options)

        if mode == "resolve_endpoint":
            if not comp_ref or not pin_or_net:
                raise ValueError("resolve_endpoint requires comp_ref and pin_or_net")
            candidates = [index.endpoint(c, p) for c in index.select([comp_ref], unknowns)
                          for p in sorted(c.pads, key=lambda p: (p.pad_number, p.pad_id))
                          if pin_or_net in (p.pad_number, p.pad_id, p.net)
                          or p.pin_name.casefold() == pin_or_net.casefold()]
            if len(candidates) != 1:
                reason = "ambiguous" if candidates else "unresolved"
                unknowns.append(f"{reason}_endpoint:{comp_ref}:{pin_or_net}")
            data = dict(ambiguous=len(candidates) > 1, resolved=candidates[0] if len(candidates) == 1 else None)
            return self.page(candidates, cursor, limit, "candidates", data=data, **options)
        raise ValueError(f"Unknown topology mode: {mode}")
