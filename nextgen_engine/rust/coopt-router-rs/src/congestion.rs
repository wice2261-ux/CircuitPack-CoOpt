//! Negotiation resources are estimates only. Capacity probes use a frozen
//! geometry snapshot. Nothing here participates in clearance or connectivity.
use crate::{
    clearance::{World, EPS},
    feedback::Metrics,
    geometry::{segment_sq, track_points, Bounds, Pt, Shape},
    protocol::{f, preserved, rule, s, via_land, xy, Rule},
    smooth::{distance, Vertex},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{Arc, OnceLock},
};

struct Grid {
    bounds: Bounds,
    pitch: f64,
    nx: usize,
    ny: usize,
    layers: Vec<i64>,
    track_pitch: f64,
    via_pitch: f64,
    nominal: Rule,
    geometry: World,
    capacities: Vec<OnceLock<f64>>,
}

impl Grid {
    fn index(&self, p: Pt, layer: Option<i64>) -> Option<usize> {
        if !self.bounds.covers(Bounds(p, p)) {
            return None;
        }
        let Bounds((x, y), _) = self.bounds;
        let ix = (((p.0 - x) / self.pitch) as usize).min(self.nx - 1);
        let iy = (((p.1 - y) / self.pitch) as usize).min(self.ny - 1);
        let plane = match layer {
            Some(l) => self.layers.iter().position(|&id| id == l)?,
            None => self.layers.len(),
        };
        Some((plane * self.ny + iy) * self.nx + ix)
    }

    // Split at grid crossings, including segments entering a local window
    // from outside. Midpoints visit even short diagonal corner passages.
    fn walk(&self, a: Pt, b: Pt, mut visit: impl FnMut(Pt)) {
        let Bounds((x, y), (u, v)) = self.bounds;
        let mut cuts = vec![0., 1.];
        for (from, to, lo, hi, n) in [(a.0, b.0, x, u, self.nx), (a.1, b.1, y, v, self.ny)] {
            if from == to {
                continue;
            }
            let start = (((from.min(to) - lo) / self.pitch).ceil() as usize).min(n);
            for i in start..=n {
                let edge = (lo + i as f64 * self.pitch).min(hi);
                if edge >= from.max(to) {
                    break;
                }
                if edge > from.min(to) {
                    cuts.push((edge - from) / (to - from));
                }
            }
        }
        cuts.sort_unstable_by(f64::total_cmp);
        visit(a);
        for t in cuts.windows(2) {
            let t = (t[0] + t[1]) * 0.5;
            visit((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
        }
        visit(b);
    }

    fn capacity(&self, idx: usize) -> f64 {
        *self.capacities[idx].get_or_init(|| {
            let layer = self.layers.get(idx / self.nx / self.ny);
            let Bounds((x, y), _) = self.bounds;
            let world = &self.geometry;
            let probe = world.bind("");
            let r = self.nominal;
            let mut free = 0.;
            // Sample swept footprints, including margin to pads and drills.
            for i in 0..3 {
                for j in 0..3 {
                    let p = (
                        x + ((idx % self.nx) as f64 + (i as f64 + 0.5) / 3.) * self.pitch,
                        y + ((idx / self.nx % self.ny) as f64 + (j as f64 + 0.5) / 3.) * self.pitch,
                    );
                    if !self.bounds.covers(Bounds(p, p)) {
                        continue;
                    }
                    match layer {
                        Some(&l)
                            if world.route_layer("", l)
                                && world.validate_track(probe, l, p, p, r.width) =>
                        {
                            free += 1. / world.cost(probe, l, p, p, r.width).max(1.);
                        }
                        None if world.validate_via(probe, p, r.diameter, r.drill) => free += 1.,
                        _ => {}
                    }
                }
            }
            let spacing = if layer.is_some() {
                self.track_pitch
            } else {
                self.via_pitch
            };
            if free == 0. {
                0.
            } else {
                (free * self.pitch / (9. * spacing)).max(0.25)
            }
        })
    }
}

#[derive(Clone)]
struct Demand {
    total: Vec<f64>,
    by_net: HashMap<String, HashMap<usize, f64>>,
}

impl Demand {
    fn new(size: usize) -> Self {
        Self {
            total: vec![0.; size],
            by_net: HashMap::new(),
        }
    }

    fn insert(&mut self, i: usize, net: &str, amount: f64, additive: bool) {
        let own = self
            .by_net
            .entry(net.to_owned())
            .or_default()
            .entry(i)
            .or_default();
        // Tracks count once per net, drilled holes count individually.
        let delta = if additive {
            amount
        } else {
            (amount - *own).max(0.)
        };
        self.total[i] += delta;
        *own += delta;
    }

    fn remove(&mut self, net: &str) {
        if let Some(load) = self.by_net.remove(net) {
            for (i, amount) in load {
                self.total[i] = (self.total[i] - amount).max(0.);
            }
        }
    }
}

#[derive(Clone)]
struct EscapeSlot {
    center: Pt,
    layer: i64,
    beneficiary_net: String,
    price: f64,
    demand: usize,
}

impl EscapeSlot {
    fn matches(&self, net: &str, (p, l): Vertex) -> bool {
        self.layer == l && self.beneficiary_net == net && distance(self.center, p) <= 0.6
    }
}

#[derive(Clone)]
pub(crate) struct CongestionMap {
    grid: Arc<Grid>,
    historical: bool,
    flat: bool,
    history: Vec<f64>,
    conflicts: BTreeSet<usize>,
    corridors: Vec<(String, Pt, Pt, Option<i64>, f64)>,
    committed: Demand,
    failed: Demand,
    failed_escape_slots: Vec<EscapeSlot>,
    escape_slots: Vec<EscapeSlot>,
    slot_masks: Vec<u128>,
}

pub(crate) struct NetPenalty<'a> {
    map: &'a CongestionMap,
    values: Vec<f64>,
    foreign: u128,
}

impl NetPenalty<'_> {
    pub(crate) fn samples(&self, length: f64) -> usize {
        self.map.samples(length)
    }

    pub(crate) fn penalty_fast(&self, p: Pt, layer: Option<i64>) -> f64 {
        let Some(i) = self.map.grid.index(p, layer) else {
            return 0.;
        };
        let mut price = self.values[i];
        if self.foreign != 0 && layer.is_some() {
            // Only test boxes intersecting this cell. Keep exact subcell boundaries.
            let mut hits = self.map.slot_masks[i] & self.foreign;
            while hits != 0 {
                let slot = &self.map.escape_slots[hits.trailing_zeros() as usize];
                hits &= hits - 1;
                if (slot.center.0 - p.0).abs() <= 0.8 && (slot.center.1 - p.1).abs() <= 0.8 {
                    price += slot.price;
                }
            }
        }
        price.min(2.5)
    }
}

impl CongestionMap {
    pub(crate) fn samples(&self, length: f64) -> usize {
        ((2. * length / self.grid.pitch).ceil() as usize).clamp(1, 256)
    }
    pub(crate) fn new(req: &Value, world: &World, layers: &[i64]) -> Option<Arc<Self>> {
        if req["negotiation_mode"] == "off" {
            return None;
        }
        let bounds = world.pricing_bounds()?;
        let Bounds((x, y), (u, v)) = bounds;
        if u <= x || v <= y {
            return None;
        }
        let pitch = ((u - x).max(v - y) / 80.).max(1.5);
        let nx = (((u - x) / pitch).ceil() as usize).clamp(1, 80);
        let ny = (((v - y) / pitch).ceil() as usize).clamp(1, 80);
        let nominal = rule(req, "");
        let mut geometry = world.clone();
        geometry.congestion = None;
        let grid = Grid {
            bounds,
            pitch,
            nx,
            ny,
            layers: layers.to_vec(),
            nominal,
            geometry,
            track_pitch: (nominal.width + world.clearance("")).max(0.01),
            via_pitch: (nominal.diameter + world.clearance(""))
                .max(nominal.drill + world.hole_copper())
                .max(0.01),
            capacities: vec![OnceLock::new(); nx * ny * (layers.len() + 1)],
        };
        Some(Arc::new(Self {
            grid: Arc::new(grid),
            flat: req["ablation"]["ablate_shadow_price"] == true,
            historical: req["negotiation_mode"] != "present_only"
                && req["ablation"]["ablate_shadow_price"] != true,
            history: vec![0.; nx * ny * (layers.len() + 1)],
            conflicts: BTreeSet::new(),
            corridors: vec![],
            committed: Demand::new(nx * ny * (layers.len() + 1)),
            failed: Demand::new(nx * ny * (layers.len() + 1)),
            failed_escape_slots: vec![],
            escape_slots: vec![],
            slot_masks: vec![],
        }))
    }

    pub(crate) fn prepare_net(&self, net: &str) -> NetPenalty<'_> {
        // A foreign capacity probe can report zero even for a legal pad exit.
        let mut values = self.history.clone();
        let own_failed = self.failed.by_net.get(net);
        let own_committed = self.committed.by_net.get(net);
        for (i, &failed) in self.failed.total.iter().enumerate() {
            if failed <= 0. {
                continue;
            }
            let other_failed = failed - own_failed.and_then(|m| m.get(&i)).copied().unwrap_or(0.);
            if other_failed > 0. {
                let own = own_committed.and_then(|m| m.get(&i)).copied().unwrap_or(0.);
                let demand = self.committed.total[i] - own + other_failed;
                let c = self.grid.capacity(i);
                values[i] += if self.flat {
                    0.35
                } else {
                    0.35 * ((demand - c).max(0.) / c.max(0.25)).min(4.)
                };
            }
        }
        let mut foreign = 0;
        for (i, slot) in self.escape_slots.iter().enumerate() {
            if slot.beneficiary_net != net {
                foreign |= 1u128 << i;
            }
        }
        NetPenalty {
            map: self,
            values,
            foreign,
        }
    }

    #[cfg(test)]
    fn penalty(&self, net: &str, p: Pt, layer: Option<i64>) -> f64 {
        self.prepare_net(net).penalty_fast(p, layer)
    }

    fn index_slots(&self) -> Vec<u128> {
        if self.escape_slots.is_empty() {
            return vec![];
        }
        let grid = &self.grid;
        let Bounds((x, y), (u, v)) = grid.bounds;
        let mut masks = vec![0; self.history.len()];
        for (bit, slot) in self.escape_slots.iter().enumerate() {
            let (a, b) = slot.center;
            let low = grid.index(((a - 0.8).max(x), (b - 0.8).max(y)), Some(slot.layer));
            let high = grid.index(((a + 0.8).min(u), (b + 0.8).min(v)), Some(slot.layer));
            if let (Some(lo), Some(hi)) = (low, high) {
                for row in lo / grid.nx..=hi / grid.nx {
                    for col in lo % grid.nx..=hi % grid.nx {
                        masks[row * grid.nx + col] |= 1u128 << bit;
                    }
                }
            }
        }
        masks
    }
}

#[derive(Default)]
pub(crate) struct ConflictReport {
    pub pairs: BTreeSet<(String, String)>,
    pub blockers: BTreeMap<String, f64>,
}

impl World {
    /// Price only resources actually traversed by a relaxed path, including
    /// through-hole sites. This is guidance, never a connectivity certificate.
    pub(crate) fn contested_path(&mut self, net: &str, path: &[Vertex], r: Rule) {
        let clearance = self.clearance(net);
        let Some(map) = &mut self.congestion else {
            return;
        };
        let map = Arc::make_mut(map);
        let grid = &map.grid;
        for edge in path.windows(2) {
            let [(a, l), (b, k)] = [edge[0], edge[1]];
            if l == k {
                map.corridors
                    .push((net.into(), a, b, Some(l), 0.5 * r.width));
                grid.walk(a, b, |p| {
                    if let Some(i) = grid.index(p, Some(l)) {
                        map.failed
                            .insert(i, net, (r.width + clearance) / grid.track_pitch, false);
                    }
                });
            } else if let Some(i) = grid.index(a, None) {
                map.failed
                    .insert(i, net, (r.diameter + clearance) / grid.via_pitch, false);
                map.corridors
                    .push((net.into(), a, a, None, 0.5 * r.diameter));
            }
        }
    }

    /// Enumerate real clearance violations with the world's copper index,
    /// independent of grid resolution and whether shadow pricing is enabled.
    pub(crate) fn price_conflicts(
        &mut self,
        tracks: &[Value],
        vias: &[Value],
        targets: &BTreeSet<String>,
    ) -> ConflictReport {
        let mut result = ConflictReport::default();
        let movable = |v: &&Value| !preserved(v) && targets.contains(s(&v["net"]));
        let ids: HashSet<_> = tracks
            .iter()
            .chain(vias)
            .filter(movable)
            .map(|v| s(&v["id"]))
            .collect();
        let map = self.congestion.as_deref();
        let mut cells = BTreeSet::new();
        let mut inspect = |item: &Value, layer, a: Pt, b: Pt, radius: f64| {
            let net = s(&item["net"]);
            let clearance = self
                .certified_necks
                .get(s(&item["id"]))
                .copied()
                .unwrap_or_else(|| self.clearance(net));
            let area = Bounds::around(a, b, radius + clearance + EPS);
            for (id, other, shape, r, c, routed) in self.local_copper(layer, area) {
                if !routed || net == other || !ids.contains(id) {
                    continue;
                }
                let Shape::Segment(u, v) = *shape else {
                    continue;
                };
                let threshold = r + (radius + (clearance.max(c) - EPS).max(EPS));
                if segment_sq(a, b, u, v) > threshold * threshold {
                    continue;
                }
                if net < other {
                    result.pairs.insert((net.into(), other.into()));
                } else {
                    result.pairs.insert((other.into(), net.into()));
                }
                let Some(map) = map else { continue };
                // Bisect long segments to charge the crossing instead of the
                // entire length of both traces. Both sides are visited.
                let mut pieces = vec![(a, b)];
                while let Some((p, q)) = pieces.pop() {
                    let mid = ((p.0 + q.0) * 0.5, (p.1 + q.1) * 0.5);
                    if distance(p, q) <= map.grid.pitch * 0.25 {
                        cells.extend(map.grid.index(mid, Some(layer)));
                        if a == b {
                            cells.extend(map.grid.index(mid, None));
                        }
                    } else {
                        for (x, y) in [(p, mid), (mid, q)] {
                            if segment_sq(x, y, u, v) <= threshold * threshold {
                                pieces.push((x, y));
                            }
                        }
                    }
                }
            }
        };
        for t in tracks.iter().filter(movable) {
            for e in track_points(t).windows(2) {
                inspect(
                    t,
                    t["layer_id"].as_i64().unwrap_or(1),
                    e[0],
                    e[1],
                    f(&t["width_mm"]) * 0.5,
                );
            }
        }
        for v in vias.iter().filter(movable) {
            for l in self.layer_ids().filter(|&l| via_land(v, l)) {
                inspect(v, l, xy(v), xy(v), f(&v["diameter_mm"]) * 0.5);
            }
        }
        let mut slot_load = vec![];
        if let Some(map) = map.filter(|m| m.historical) {
            // A site has capacity one. Count each distinct incumbent net once
            // per site, even if several pieces of its fanout touch that site.
            let mut charge =
                |net: &str, p: Pt, q: Pt, layer: Option<i64>, radius: f64, rent: f64| {
                    let clearance = self.clearance(net);
                    let area = Bounds::around(p, q, radius + clearance);
                    let mut seen = HashSet::new();
                    for l in self.layer_ids().filter(|&l| layer.is_none_or(|id| id == l)) {
                        for (id, other, shape, r, c, routed) in self.local_copper(l, area) {
                            if !routed || net == other || !ids.contains(id) {
                                continue;
                            }
                            let Shape::Segment(u, v) = *shape else {
                                continue;
                            };
                            let threshold = r + (radius + (clearance.max(c) - EPS).max(EPS));
                            if segment_sq(p, q, u, v) <= threshold * threshold && seen.insert(other)
                            {
                                *result.blockers.entry(other.into()).or_default() += rent;
                                cells.extend(map.grid.index(p, layer));
                                cells.extend(map.grid.index(p, Some(l)));
                            }
                        }
                    }
                    seen.len()
                };
            for slot in &map.failed_escape_slots {
                let prior = map
                    .escape_slots
                    .iter()
                    .find(|s| s.matches(&slot.beneficiary_net, (slot.center, slot.layer)));
                let incumbents = charge(
                    &slot.beneficiary_net,
                    slot.center,
                    slot.center,
                    Some(slot.layer),
                    map.grid.nominal.diameter * 0.5,
                    slot.price + prior.map_or(0., |s| s.price),
                );
                slot_load.push(1 + incumbents);
            }
            for (net, a, b, layer, radius) in &map.corridors {
                // Limit the charge to the part of a long U path touching a blocker.
                let n = map.samples(distance(*a, *b));
                let point = |i: usize| {
                    let t = i as f64 / n as f64;
                    (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
                };
                for i in 0..n {
                    let p = point(i);
                    if let Some(idx) = map.grid.index(p, *layer) {
                        charge(
                            net,
                            p,
                            point(i + 1),
                            *layer,
                            *radius,
                            0.75 + map.history[idx],
                        );
                    }
                }
            }
            result.blockers.retain(|_, rent| *rent >= 0.75);
        }
        if let Some(map) = &mut self.congestion {
            let map = Arc::make_mut(map);
            map.conflicts = cells;
            for (slot, load) in map.failed_escape_slots.iter_mut().zip(slot_load) {
                slot.demand = load;
            }
        }
        result
    }

    pub(crate) fn record_demand(&mut self, item: &Value, via: bool) {
        if self.congestion.is_none() || preserved(item) {
            return;
        }
        let net = s(&item["net"]);
        let clearance = self.clearance(net);
        let map = Arc::make_mut(self.congestion.as_mut().unwrap());
        let grid = &map.grid;
        if via {
            if let Some(i) = grid.index(xy(item), None) {
                map.committed.insert(
                    i,
                    net,
                    (f(&item["diameter_mm"]) + clearance) / grid.via_pitch,
                    true,
                );
            }
        } else if let Some(layer) = item["layer_id"].as_i64() {
            let amount = (f(&item["width_mm"]) + clearance) / grid.track_pitch;
            for e in track_points(item).windows(2) {
                grid.walk(e[0], e[1], |p| {
                    if let Some(i) = grid.index(p, Some(layer)) {
                        map.committed.insert(i, net, amount, false);
                    }
                });
            }
        }
    }
    pub(crate) fn seed_demand(&mut self, tracks: &[Value], vias: &[Value]) {
        let Some(map) = &mut self.congestion else {
            return;
        };
        let demand = &mut Arc::make_mut(map).committed;
        demand.total.fill(0.);
        demand.by_net.clear();
        for t in tracks {
            self.record_demand(t, false);
        }
        for v in vias {
            self.record_demand(v, true);
        }
    }
    pub(crate) fn failed_demand(
        &mut self,
        net: &str,
        a: &[Vertex],
        b: &[Vertex],
        r: Rule,
        chokes: impl IntoIterator<Item = Vertex>,
    ) {
        let Some(map) = &self.congestion else {
            return;
        };
        // Both groups have already been filtered to routable contacts.
        let Some((&(from, l), &(to, k))) = a
            .iter()
            .flat_map(|p| b.iter().map(move |q| (p, q)))
            .min_by(|(p, q), (u, v)| {
                (p.1 != q.1)
                    .cmp(&(u.1 != v.1))
                    .then_with(|| distance(p.0, q.0).total_cmp(&distance(u.0, v.0)))
            })
        else {
            return;
        };
        let layers: Vec<_> = map
            .grid
            .layers
            .iter()
            .copied()
            .filter(|&layer| (l != k || layer == l) && self.route_layer(net, layer))
            .collect();
        let clearance = self.clearance(net);
        let map = Arc::make_mut(self.congestion.as_mut().unwrap());
        let grid = &map.grid;
        let amount = (r.width + clearance) / grid.track_pitch;
        let mut chokes = chokes.into_iter().peekable();
        if l == k || chokes.peek().is_none() {
            grid.walk(from, to, |p| {
                for &layer in &layers {
                    if let Some(i) = grid.index(p, Some(layer)) {
                        map.failed.insert(i, net, amount, false);
                    }
                }
            });
        }
        if l != k {
            let site = chokes
                .peek()
                .map(|v| v.0)
                .unwrap_or(((from.0 + to.0) * 0.5, (from.1 + to.1) * 0.5));
            if let Some(i) = grid.index(site, None) {
                let via_amount = (r.diameter + clearance) / grid.via_pitch;
                map.failed.insert(i, net, via_amount, false);
            }
        }
        for (p, layer) in chokes {
            if let Some(i) = grid.index(p, Some(layer)) {
                map.failed.insert(i, net, 1.5 * amount, false);
            }
        }
    }
    pub(crate) fn failed_escape(&mut self, net: &str, site: Vertex) {
        let Some(map) = self.congestion.as_mut().filter(|m| m.historical) else {
            return;
        };
        let pending = &mut Arc::make_mut(map).failed_escape_slots;
        if pending.len() < 128 && !pending.iter().any(|s| s.matches(net, site)) {
            pending.push(EscapeSlot {
                center: site.0,
                layer: site.1,
                beneficiary_net: net.into(),
                price: 0.45,
                demand: 1,
            });
        }
    }

    pub(crate) fn clear_failed(&mut self, net: &str) {
        if let Some(map) = &mut self.congestion {
            let map = Arc::make_mut(map);
            map.failed.remove(net);
            map.corridors.retain(|(n, ..)| n != net);
            map.failed_escape_slots.retain(|s| s.beneficiary_net != net);
        }
    }

    pub(crate) fn finish_pass(&self, metrics: &mut Metrics) -> Option<Arc<CongestionMap>> {
        let map = self.congestion.as_ref()?;
        let mut history = map.history.clone();
        let mut overused = 0;
        // A foreign capacity probe can underestimate pad exits. Only contested
        // resources receive a dual update (including actual conflicts in roomy cells).
        let mut owners = vec![0usize; history.len()];
        for load in map.committed.by_net.values() {
            for &i in load.keys() {
                owners[i] += 1;
            }
        }
        for (i, h) in history.iter_mut().enumerate() {
            let demand = map.committed.total[i] + map.failed.total[i];
            let conflict = map.conflicts.contains(&i);
            if !conflict && owners[i] < 2 && map.failed.total[i] <= 0. {
                continue;
            }
            let excess = demand - map.grid.capacity(i);
            if excess > 0. || conflict {
                overused += 1;
                if map.historical {
                    let bump = if conflict { 0.75 } else { 0. };
                    *h = (*h + 0.25 * excess.max(0.) + bump).clamp(0., 2.);
                    metrics.congestion_history_updates += 1;
                }
            }
        }
        metrics.congestion_overused_cells_peak =
            metrics.congestion_overused_cells_peak.max(overused);
        let mut slots = map.escape_slots.clone();
        if map.historical {
            for slot in &map.failed_escape_slots {
                // Each slot admits one escape. Add a failure bump and a
                // dual increment for each extra claimant on this site.
                let increment = slot.price + 0.25 * slot.demand.saturating_sub(1) as f64;
                if let Some(old) = slots
                    .iter_mut()
                    .find(|s| s.matches(&slot.beneficiary_net, (slot.center, slot.layer)))
                {
                    old.price = (old.price + increment).min(1.5);
                    old.demand = slot.demand;
                } else if slots.len() < 128 {
                    slots.push(EscapeSlot {
                        price: increment.min(1.5),
                        ..slot.clone()
                    });
                } else {
                    continue;
                }
                metrics.congestion_history_updates += 1;
            }
        }
        let mut next = CongestionMap {
            grid: map.grid.clone(),
            historical: map.historical,
            flat: map.flat,
            conflicts: BTreeSet::new(),
            corridors: vec![],
            committed: Demand::new(history.len()),
            failed: Demand::new(history.len()),
            history,
            escape_slots: slots,
            failed_escape_slots: vec![],
            slot_masks: vec![],
        };
        next.slot_masks = next.index_slots();
        Some(Arc::new(next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn crossing_is_priced_even_below_capacity_and_detected_under_ablation() {
        for ablate in [false, true] {
            let req = json!({"ablation":{"ablate_shadow_price":ablate},"board":{"active_copper_layers":[1,2],
                "board_outline_bbox":{"min_x_mm":0,"min_y_mm":0,"max_x_mm":12,"max_y_mm":9}}});
            let mut w = World::new(&req);
            w.congestion = CongestionMap::new(&req, &w, &[1, 2]);
            let tracks = [
                json!({"net":"A","id":"a","layer_id":1,"width_mm":0.1,
                "start_x_mm":1,"start_y_mm":4,"end_x_mm":11,"end_y_mm":4}),
                json!({"net":"B","id":"b","layer_id":1,"width_mm":0.1,
                "start_x_mm":5,"start_y_mm":1,"end_x_mm":5,"end_y_mm":8}),
            ];
            for t in &tracks {
                w.add_track(t);
            }
            let report = w.price_conflicts(&tracks, &[], &BTreeSet::from(["A".into(), "B".into()]));
            assert_eq!(report.pairs, BTreeSet::from([("A".into(), "B".into())]));
            let next = w.finish_pass(&mut Metrics::default()).unwrap();
            assert_eq!(next.penalty("A", (5., 4.), Some(1)) > 0., !ablate);
            assert_eq!(next.penalty("A", (1., 4.), Some(1)), 0.);
        }
    }

    #[test]
    fn relaxed_via_site_charges_only_the_incumbent() {
        let req = json!({"board":{"active_copper_layers":[1,2],
            "board_outline_bbox":{"min_x_mm":0,"min_y_mm":0,"max_x_mm":12,"max_y_mm":9}}});
        let mut w = World::new(&req);
        w.congestion = CongestionMap::new(&req, &w, &[1, 2]);
        let tracks = [
            json!({"net":"A","id":"a","layer_id":1,"width_mm":0.1,
            "start_x_mm":1,"start_y_mm":4,"end_x_mm":11,"end_y_mm":4}),
            json!({"net":"B","id":"b","layer_id":2,"width_mm":0.1,
            "start_x_mm":8,"start_y_mm":1,"end_x_mm":8,"end_y_mm":8}),
        ];
        for t in &tracks {
            w.add_track(t);
        }
        w.contested_path("C", &[((5., 4.), 1), ((5., 4.), 2)], rule(&req, "C"));
        let report = w.price_conflicts(&tracks, &[], &BTreeSet::from(["A".into(), "B".into()]));
        assert!(report.pairs.is_empty());
        assert_eq!(report.blockers, BTreeMap::from([("A".into(), 0.75)]));
        let next = w.finish_pass(&mut Metrics::default()).unwrap();
        assert!(next.penalty("A", (5., 4.), None) > 0.);
    }

    #[test]
    fn failed_corridor_prices_are_net_exclusive_and_only_full_retains_history() {
        for mode in ["off", "present_only", "full"] {
            let req = json!({"negotiation_mode":mode, "board":{"active_copper_layers":[1,2],
                "board_outline_bbox":{"min_x_mm":0,"min_y_mm":0,"max_x_mm":9,"max_y_mm":6}}});
            let mut w = World::new(&req);
            w.congestion = CongestionMap::new(&req, &w, &[1, 2]);
            if mode == "off" {
                assert!(w.congestion.is_none());
                continue;
            }
            let mid = (4.5, 2.);
            w.failed_demand("N", &[((1., 2.), 1)], &[((8., 2.), 2)], rule(&req, "N"), []);
            let map = w.congestion.as_ref().unwrap();
            assert_eq!(map.penalty("other", mid, Some(1)), 0.);
            let via_plane = map.grid.layers.len() * map.grid.nx * map.grid.ny;
            assert_eq!(
                map.failed.total[via_plane..]
                    .iter()
                    .filter(|&&d| d > 0.)
                    .count(),
                1
            );
            let mut wide = rule(&req, "N");
            wide.width = map.grid.track_pitch * 32.;
            wide.diameter = map.grid.via_pitch * 32.;
            w.failed_demand("N", &[((1., 2.), 1)], &[((8., 2.), 2)], wide, []);
            let map = w.congestion.as_ref().unwrap();
            for layer in [Some(1), Some(2), None] {
                assert_eq!(map.penalty("N", mid, layer), 0.);
                assert_eq!(map.penalty("other", mid, layer), 1.4);
            }
            let mut metrics = Metrics::default();
            let next = w.finish_pass(&mut metrics).unwrap();
            assert!(next.failed.by_net.is_empty() && next.committed.by_net.is_empty());
            assert!(metrics.congestion_overused_cells_peak > 0);
            assert_eq!(metrics.congestion_history_updates > 0, mode == "full");
            let expected_history = if mode == "full" { 2. } else { 0. };
            assert_eq!(next.penalty("other", mid, None), expected_history);
            w.clear_failed("N");
            assert_eq!(w.congestion.unwrap().penalty("other", mid, None), 0.);
        }
    }

    #[test]
    fn escape_slots_are_local_deferred_and_exempt_the_victim() {
        for mode in ["full", "present_only"] {
            let req = json!({"negotiation_mode":mode, "board":{"active_copper_layers":[1,2],
                "board_outline_bbox":{"min_x_mm":0,"min_y_mm":0,"max_x_mm":9,"max_y_mm":6}}});
            let mut w = World::new(&req);
            w.congestion = CongestionMap::new(&req, &w, &[1, 2]);
            let mut metrics = Metrics::default();
            let site = ((3., 3.), 1);
            w.failed_escape("A", site);
            w.clear_failed("A");
            w.congestion = w.finish_pass(&mut metrics);
            assert_eq!(metrics.congestion_history_updates, 0);
            for pass in 1..=5 {
                w.failed_escape("A", site);
                w.failed_escape("A", ((3.2, 3.), 1));
                w.congestion = w.finish_pass(&mut metrics);
                let m = w.congestion.as_ref().unwrap();
                let expected = if mode == "full" {
                    (0.45 * pass as f64).min(1.5)
                } else {
                    0.
                };
                assert_eq!(m.penalty("B", (2.3, 3.), Some(1)), expected);
                assert_eq!(m.penalty("A", site.0, Some(1)), 0.);
                assert_eq!(m.penalty("B", site.0, Some(2)), 0.);
                assert_eq!(m.penalty("B", site.0, None), 0.);
                assert_eq!(m.penalty("B", (3.9, 3.), Some(1)), 0.);
            }
        }
    }

    #[test]
    fn shared_layer_and_choke_prices_are_local() {
        let req = json!({"board":{"active_copper_layers":[1,2],
            "board_outline_bbox":{"min_x_mm":0,"min_y_mm":0,"max_x_mm":9,"max_y_mm":6}}});
        let mut w = World::new(&req);
        w.congestion = CongestionMap::new(&req, &w, &[1, 2]);
        let a = [((1., 2.), 1), ((1., 2.), 2)];
        let b = [((8., 2.), 2)];
        let choke = (5., 2.);
        w.failed_demand("N", &a, &b, rule(&req, "N"), [(choke, 1)]);
        let map = w.congestion.as_ref().unwrap();
        let load = |p, l| {
            let index = map.grid.index(p, l).unwrap();
            map.failed.total[index]
        };
        assert_eq!(load(choke, None), 0.);
        assert_eq!(load(choke, Some(2)), 1.);
        assert_eq!(load(choke, Some(1)), 1.5);
        assert_eq!(load((2., 2.), Some(1)), 0.);

        w.clear_failed("N");
        w.failed_demand("N", &a[..1], &b, rule(&req, "N"), [(choke, 1)]);
        let map = w.congestion.as_ref().unwrap();
        let cells = &map.failed.by_net["N"];
        assert_eq!(cells.len(), 2);
        assert!(cells.contains_key(&map.grid.index(choke, None).unwrap()));
        assert!(cells.contains_key(&map.grid.index(choke, Some(1)).unwrap()));
    }

    #[test]
    fn legal_copper_without_failed_demand_is_free_even_at_zero_capacity() {
        let req = json!({"negotiation_mode":"full","board":{"active_copper_layers":[1],
            "board_outline_bbox":{"min_x_mm":0,"min_y_mm":0,"max_x_mm":9,"max_y_mm":6},
            "components":[{"id":"U","x_mm":3.75,"y_mm":2.25,"pads":[
                {"pad_id":"P","net":"A","layer_id":1,"width_mm":2.,"height_mm":2.}]}]}});
        let mut w = World::new(&req);
        w.congestion = CongestionMap::new(&req, &w, &[1]);
        let p = (3.75, 2.25);
        assert!(w.validate_track(w.bind("A"), 1, p, (6., 2.25), 0.2));
        w.record_demand(
            &json!({"net":"A","layer_id":1,"width_mm":0.2,
            "start_x_mm":3.75,"start_y_mm":2.25,"end_x_mm":6,"end_y_mm":2.25}),
            false,
        );
        let map = w.congestion.as_ref().unwrap();
        let i = map.grid.index(p, Some(1)).unwrap();
        assert_eq!(map.grid.capacity(i), 0.);
        assert!(map.committed.total[i] > 0.);
        assert!(map.failed.total.iter().all(|&d| d == 0.));
        assert_eq!(map.penalty("B", p, Some(1)), 0.);
        let mut metrics = Metrics::default();
        let next = w.finish_pass(&mut metrics).unwrap();
        assert_eq!(metrics.congestion_overused_cells_peak, 0);
        assert_eq!(metrics.congestion_history_updates, 0);
        assert_eq!(next.penalty("B", p, Some(1)), 0.);
    }

    #[test]
    fn committed_passage_reseed_replaces_old_demand() {
        let req = json!({"board":{"active_copper_layers":[1,2],
            "board_outline_bbox":{"min_x_mm":0,"min_y_mm":0,"max_x_mm":9,"max_y_mm":6}}});
        let mut w = World::new(&req);
        w.congestion = CongestionMap::new(&req, &w, &[1, 2]);
        let track = json!({"net":"A","layer_id":1,"width_mm":0.2,
            "start_x_mm":-1,"start_y_mm":2,"end_x_mm":12,"end_y_mm":2});
        w.seed_demand(&[track], &[]);
        let map = w.congestion.as_ref().unwrap();
        assert_eq!(map.committed.by_net["A"].len(), 6);
        for (&i, &own) in &map.committed.by_net["A"] {
            assert!(own > 0. && map.committed.total[i] == own);
        }
        w.seed_demand(&[], &[]);
        assert!(w.congestion.unwrap().committed.by_net.is_empty());
    }
}
