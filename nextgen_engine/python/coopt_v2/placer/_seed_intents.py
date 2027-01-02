"""Vectorized placement guidance against the already installed neighbourhood."""
from collections import defaultdict
from itertools import pairwise, product

import numpy as np

from .._geometry import courtyard_world
from ..intent_geometry import direction, facing_vector
from .objective import _pad_offsets
from .packing import component_gaps, keepins


def _gap(a, b):
    return tuple(np.maximum(a[d]-b[d+2], b[d]-a[d+2]) for d in range(2))


def _overflow(rect, bounds):
    return sum(np.maximum(0., bounds[d]-rect[d]) + np.maximum(0., rect[d+2]-bounds[d+2])
               for d in range(2))


class SeedGuide:
    def __init__(self, contract, components, original, refs, layers, seed, turns):
        self.components = components
        self.poses = {i: p.model_copy(update=dict(layer=layers[i], x_mm=0., y_mm=0.))
                      for i, p in original.items()}
        self.seed, self.turns = seed, turns
        self.gaps = component_gaps(contract, refs, layers)
        self.regions = {i: list(keepins(contract, refs, i, side)) for i, side in layers.items()}
        self.relations = defaultdict(list)
        for rule in contract.spatial_relations:
            subjects = [refs[r] for r in rule.subject_refs]
            objects = [refs[r] for r in rule.object_refs]
            if rule.relation == "ordered_path":
                groups = pairwise(subjects)
            elif rule.relation == "align":
                groups = ((subjects[0], b) for b in subjects[1:] + objects)
            elif rule.relation in ("between", "opposite_side"):
                groups = ((a, *objects[:2]) for a in subjects)
            elif rule.relation in ("inside", "outside"):
                groups = ((a,) for a in subjects)
            else:
                groups = product(subjects, objects)
            for group in groups:
                for i in group:
                    self.relations[i].append((rule, group))
        self.protected = (self.gaps.keys() | self.relations.keys() |
                          {i for i, rules in self.regions.items() if rules})
        self.courts = {}

    def bounds(self, i, k, xy):
        if (i, k) not in self.courts:
            p = self.poses[i]
            pose = p.model_copy(update={"angle_deg": (p.angle_deg + 90*k) % 360})
            self.courts[i, k] = courtyard_world(self.components[i], pose).bounds
        return tuple(v + xy[d % 2] for d, v in enumerate(self.courts[i, k]))

    def cost(self, i, k, x, y):
        if i not in self.protected:
            return 0.
        rect = self.bounds(i, k, (x, y))
        cost = np.zeros(np.broadcast(x, y).shape)
        for rule, bounds in self.regions[i]:
            excess = _overflow(rect, bounds)
            if rule.strength.startswith("H"):
                cost += np.where(excess > 1e-9, np.inf, 0.)
            else:
                cost += (400 if rule.strength == "S1" else 120) * excess
        for other, gap in self.gaps.get(i, {}).items():
            if other in self.seed:
                peer = self.bounds(other, self.turns[other], self.seed[other])
                cost += np.where(np.maximum(*_gap(rect, peer)) < gap-1e-9, np.inf, 0.)
        for rule, group in self.relations.get(i, ()):
            if all(j == i or j in self.seed for j in group):
                xy = [(x, y) if j == i else self.seed[j] for j in group]
                turns = [k if j == i else self.turns[j] for j in group]
                value = self._relation(rule, group, xy, turns)
                cost += {"H0": 2000, "H1": 1000, "S1": 400, "S2": 120}[rule.strength] * value
        return cost

    def _relation(self, rule, ids, xy, turns):
        kind = rule.relation
        axis, sign = direction(rule.axis)
        step = rule.min_dist_mm if rule.min_dist_mm is not None else .1
        a = xy[0]
        if kind in ("inside", "outside"):
            rect = self.bounds(ids[0], turns[0], a)
            region = rule.region_bbox.bounds
            return (_overflow(rect, region) if kind == "inside"
                    else np.maximum(0., -np.maximum(*_gap(rect, region))))
        if len(xy) < 2:
            return 0.
        b = xy[1]
        dx, dy = b[0]-a[0], b[1]-a[1]
        if kind == "align":  # X means equal X coordinates, Y means equal Y.
            return np.maximum(0., abs(a[axis]-b[axis])-rule.tolerance_mm)
        if kind in ("side_of", "ordered_path") or kind == "opposite_side" and len(xy) == 2:
            advance = sign*(a[axis]-b[axis])
            return np.maximum(0., step - (advance if kind == "side_of" else -advance))
        if kind == "face_towards":
            p = self.poses[ids[0]]
            u, v = facing_vector(self.components[ids[0]], p.angle_deg + turns[0]*90, p.layer)
            return np.maximum(0., np.maximum(.001, abs(u*dy-v*dx)) - (u*dx+v*dy))
        if kind in ("between", "opposite_side"):
            c = xy[2]

            def along(d):
                if kind == "opposite_side":
                    return np.maximum(np.maximum(0., .001-abs(c[d]-b[d])),
                                      step - np.where(c[d] >= b[d], b[d]-a[d], a[d]-b[d]))
                return (np.maximum(0., np.minimum(b[d], c[d])-a[d]) +
                        np.maximum(0., a[d]-np.maximum(b[d], c[d])) +
                        .01*abs(a[1-d]-(b[1-d]+c[1-d])*.5))

            return (along(axis) if rule.axis else
                    np.where(abs(b[0]-c[0]) >= abs(b[1]-c[1]), along(0), along(1)))

        def distance(u, v):
            if kind == "separate" or rule.metric.startswith("linf"):
                return np.maximum(abs(u), abs(v))
            if "euclidean" in rule.metric:
                return np.maximum(abs(u), abs(v)) + .415*np.minimum(abs(u), abs(v))
            return abs(u)+abs(v)

        if rule.metric.startswith("pad_to_pad") or rule.subject_pin or rule.object_pin:
            offsets = []
            for j, turn, pin in zip(ids, turns, (rule.subject_pin, rule.object_pin)):
                if not pin and not rule.metric.startswith("pad_to_pad"):
                    offsets.append([(0., 0.)])
                    continue
                offsets.append([np.array(_pad_offsets(pad, self.poses[j], 1000)[turn])/1000
                                for pad in self.components[j].pads
                                if (not pin or pin in (pad.pad_number, pad.pad_id))
                                and (not rule.net or pad.net == rule.net)]
                               or [(0., 0.)])
            dist = np.inf
            for u, v in product(*offsets):
                dist = np.minimum(dist, distance(dx+v[0]-u[0], dy+v[1]-u[1]))
        elif rule.metric.endswith("_edge"):
            gaps = _gap(*(self.bounds(j, t, pos) for j, t, pos in zip(ids, turns, xy)))
            dist = distance(*(np.maximum(0., gap) for gap in gaps))
        else:
            dist = distance(dx, dy)
        limit = rule.max_dist_mm if rule.max_dist_mm is not None else 2.5
        return np.maximum(0., step-dist if kind == "separate" else dist-limit)
