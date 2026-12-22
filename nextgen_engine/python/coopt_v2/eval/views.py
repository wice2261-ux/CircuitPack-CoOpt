"""Independent views of one immutable, physically clipped copper inventory."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256
from itertools import pairwise

from shapely.ops import unary_union

from .copper import CONTACT_TOL_MM, CopperGraph, conductive_parts, contact_evidence, nearby_copper


def _edge_id(a, b, layer):
    x, y = sorted((a.fingerprint, b.fingerprint))
    return sha256(f"{layer}:{x}:{y}".encode()).hexdigest()


class ElectricalConnectivityView:
    """One spatial pass supplies strict acceptance and historical diagnostics."""

    def __init__(self, copper, baseline_copper=()):
        objects = list(conductive_parts(list(copper)))
        self.evidence = []
        self._ambiguous = set()
        certain, inherited = set(), set()
        original = None
        radius = max(CONTACT_TOL_MM, 2 * max((obj.uncertainty_mm for obj in objects), default=0))
        for i, j, layer in nearby_copper(objects, radius + 1e-12, same_net_only=True):
            a, b = objects[i], objects[j]
            # A preview cannot certify a land merely grazing an island edge.
            if any(fill.pose_key == ("conservative_preview",) and land.kind in {"VIA", "PAD"}
                   and not fill.geometry.contains(land.center) for fill, land in ((a, b), (b, a))):
                continue
            evidence = contact_evidence(a, b, layer, measure_width=False, max_gap=radius + 1e-12)
            if evidence is None:
                continue
            if evidence.physical_state == "certain_contact":
                certain.add((i, j))
            elif evidence.physical_state == "numerically_ambiguous":
                self._ambiguous.add((i, j))
                # An edge is fully determined by its two physical primitive
                # fingerprints and layer, including the original pad poses.
                if original is None:
                    base = objects if baseline_copper is copper else conductive_parts(list(baseline_copper))
                    original = {obj.fingerprint for obj in base}
                if a.fingerprint in original and b.fingerprint in original:
                    evidence = evidence.model_copy(update={"baseline_contact_id": _edge_id(a, b, layer)})
                    inherited.add((i, j))
            self.evidence.append(evidence)
        self.certain = CopperGraph(objects, sorted(certain))
        self.compat = CopperGraph(objects, sorted(certain | inherited))

    def electrical_partition(self):
        return self.certain.electrical_partition()

    @cached_property
    def _island_indices(self):
        groups = defaultdict(lambda: defaultdict(list))
        for i, obj in enumerate(self.certain.copper):
            if obj.net and obj.layers:
                groups[obj.net][self.certain.root(i)].append(i)
        return groups

    def _islands_by(self, key):
        return {net: sorted(sorted(key(self.certain.copper[i]) for i in group) for group in islands.values())
                for net, islands in self._island_indices.items()}

    @cached_property
    def physical_islands(self):
        return self._islands_by(lambda obj: (obj.ref, obj.layers))

    @cached_property
    def islands(self):
        """Canonical component/pin identifiers shared with Rust inspect()."""
        return self._islands_by(lambda obj: ":".join(obj.endpoint[:3]) if obj.endpoint else obj.ref)

    @cached_property
    def _possible(self):
        """Only for diagnosing unresolved lengths, never a witness of a valid path."""
        return CopperGraph(self.certain.copper, sorted(set(self.certain.contacts) | self._ambiguous))


@dataclass(frozen=True)
class LengthMeasurement:
    length_mm: float | None
    uncertain: bool


class RoutedLengthView:
    """Trace centreline lengths between projected contacts, with zero via height."""

    def __init__(self, electrical):
        self.electrical = electrical

    def measure(self, source, dest):
        distance = self.electrical.certain.routed_distance(source, dest)
        uncertain = (distance is None and bool(self.electrical._ambiguous)
                     and self.electrical._possible.routed_distance(source, dest) is not None)
        return LengthMeasurement(distance, uncertain)


def _remove_stages(graph, net, excluded):
    """Cut only the real stage contact footprint, leaving distant branches intact."""
    forbidden = {i for stage in excluded for ref in stage.endpoint_refs if ref.net == net
                 for i in graph.endpoint_indices(ref)}
    if not forbidden:
        return graph
    masks = defaultdict(list)
    for index in forbidden:
        pad = graph.copper[index]
        for layer in pad.layers:
            masks[layer].append(pad.geometry)
    cutters = {layer: unary_union(shapes) for layer, shapes in masks.items()}
    remaining = []
    for i, obj in enumerate(graph.copper):
        if obj.net != net or i in forbidden:
            continue
        cuts = [cutters[layer] for layer in obj.layers if layer in cutters
                and obj.geometry.intersects(cutters[layer])]
        if not cuts:
            remaining.append(obj)
            continue
        # A stage lying on a through-going track cuts that track even when
        # its width exceeds the pad diameter. No whole-track deletion.
        cut = unary_union(cuts)
        if obj.centerline is not None:
            cut = cut.buffer(obj.geometry.boundary.distance(obj.centerline))
        clipped = obj.geometry.difference(cut)
        for part in getattr(clipped, "geoms", [clipped]):
            if part.area:
                remaining.append(replace(obj, geometry=part, cavity=None))
    return ElectricalConnectivityView(remaining).certain


def _connected(graph, a, b):
    if a.net != b.net:
        return False
    roots = {graph.root(i) for i in graph.endpoint_indices(a)}
    return any(graph.root(j) in roots for j in graph.endpoint_indices(b))


class IntendedTopologyView:
    """Differential polarity follows the typed roles, independent of XY projection."""

    def __init__(self, electrical):
        self.graph = electrical.certain
        self.pin_nets = defaultdict(set)
        for comp, number, pad_id, net in self.graph.endpoints:
            self.pin_nets[comp, number, pad_id].add(net)
            self.pin_nets[comp, number, ""].add(net)

    def check(self, pair):
        stages = pair.stages
        passed = not pair.flow_chain or (
            len(stages) == len(pair.flow_chain)
            and all(ref in (s.comp_id, s.designator) for ref, s in zip(pair.flow_chain, stages))
        )
        crossings, bypasses = set(), []
        for polarity, net in (("pos", pair.positive_net), ("neg", pair.negative_net)):
            roles = []
            for i, stage in enumerate(stages):
                pins = {}
                for direction in ("in", "out"):
                    pins[direction] = [e for e in stage.endpoint_refs if e.role == f"diff_{polarity}_{direction}"]
                    required = i > 0 if direction == "in" else i + 1 < len(stages)
                    if required and not pins[direction]:
                        passed = False
                    for ref in pins[direction]:
                        if ref.comp_id != stage.comp_id or not self.graph.endpoint_indices(ref):
                            passed = False
                        nets = self.pin_nets.get((ref.comp_id, ref.pad_number, ref.pad_id), set())
                        opposite = pair.negative_net if polarity == "pos" else pair.positive_net
                        if ref.net == opposite or nets == {opposite}:
                            other = i - 1 if direction == "in" else i + 1
                            other = min(max(other, 0), len(stages) - 1)
                            crossings.add((stages[min(i, other)].designator, stages[max(i, other)].designator))
                        if ref.net != net:
                            passed = False
                roles.append(pins)
            for i, (src, dst) in enumerate(pairwise(roles)):
                graph = _remove_stages(self.graph, net, stages[:i] + stages[i + 2:])
                # All explicitly declared repeated terminals must merge on
                # the permitted segment. Unresolved repeated pads never infer roles.
                pins = src["out"] + dst["in"]
                if not all(_connected(graph, a, b) for a, b in pairwise(pins)):
                    passed = False
            for i in range(1, len(stages) - 1):
                graph = _remove_stages(self.graph, net, stages[:i] + stages[i + 1:])
                pins = roles[i]["in"] + roles[i]["out"]
                if not all(_connected(graph, a, b) for a, b in pairwise(pins)):
                    passed = False
                graph = _remove_stages(self.graph, net, [stages[i]])
                upstream = [e for source in roles[:i] for e in source["out"]]
                downstream = [e for target in roles[i + 1:] for e in target["in"]]
                if any(_connected(graph, a, b) for a in upstream for b in downstream):
                    passed = False
                    bypasses.append(dict(stage=stages[i].designator, net=net, polarity=polarity))
        return passed, sorted(crossings), bypasses


@dataclass(frozen=True)
class RemovalImpact:
    explicit_users: frozenset[str]
    physical_dependents: frozenset[str]
    affected_constraints: frozenset[str]


class ResourceDependencyView:
    """Direct physical dependencies and the constraints that consume their islands."""

    def __init__(self, electrical, contract=None, explicit_users=None):
        graph = electrical.certain
        self.explicit_users = {k: frozenset(v) for k, v in (explicit_users or {}).items()}
        self.physical_dependents = defaultdict(set)
        self.affected_constraints = defaultdict(set)
        for i, j in graph.contacts:
            a, b = graph.copper[i].ref, graph.copper[j].ref
            if a != b:
                self.physical_dependents[a].add(b)
                self.physical_dependents[b].add(a)
        if contract is None:
            return
        by_net, by_island = defaultdict(set), defaultdict(set)
        for rule in contract.net_classes:
            for net in rule.nets:
                by_net[net].add(f"net_class:{rule.name}")
        for pair in contract.diff_pairs:
            nets = {pair.positive_net, pair.negative_net}
            nets.update(ref.net for stage in pair.stages for ref in stage.endpoint_refs)
            for net in nets:
                by_net[net].add(f"diff_pair:{pair.name}")
        for i, dec in enumerate(contract.decoupling):
            key = f"decoupling:{i}"
            if dec.cap_endpoint is None or dec.target_endpoint is None:
                by_net[dec.power_net].add(key)
            for ref in (dec.cap_endpoint, dec.target_endpoint):
                if ref is not None:
                    for index in graph.endpoint_indices(ref):
                        by_island[graph.root(index)].add(key)
        for i, obj in enumerate(graph.copper):
            self.affected_constraints[obj.ref].add(f"connectivity:{obj.net}")
            self.affected_constraints[obj.ref].update(by_net[obj.net] | by_island[graph.root(i)])

    def removal_impact(self, ref):
        return RemovalImpact(self.explicit_users.get(ref, frozenset()),
                             frozenset(self.physical_dependents.get(ref, ())),
                             frozenset(self.affected_constraints.get(ref, ())))
