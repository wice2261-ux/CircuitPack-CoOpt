//! Negotiation resources are estimates only. Capacity probes use a frozen
//! geometry snapshot. Nothing here participates in clearance or connectivity.
use crate::{
    clearance::World,
    feedback::Metrics,
    geometry::{track_points, Bounds, Pt},
    protocol::{f, preserved, rule, s, xy, Rule},
    smooth::{distance, Vertex},
};
use serde_json::Value;
use std::{
    collections::HashMap,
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
        Self { total: vec![0.; size], by_net: HashMap::new() }
    }

    fn insert(&mut self, i: usize, net: &str, amount: f64, additive: bool) {
        let own = self.by_net.entry(net.to_owned()).or_default().entry(i).or_default();
        // Tracks count once per net, drilled holes count individually.
        let delta = if additive { amount } else { (amount - *own).max(0.) };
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
    history: Vec<f64>,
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
        let Some(i) = self.map.grid.index(p, layer) else { return 0. };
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
            historical: req["negotiation_mode"] != "present_only",
            history: vec![0.; nx * ny * (layers.len() + 1)],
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
                values[i] += 0.35 * ((demand - c).max(0.) / c.max(0.25)).min(4.);
            }
        }
        let mut foreign = 0;
        for (i, slot) in self.escape_slots.iter().enumerate() {
            if slot.beneficiary_net != net {
                foreign |= 1u128 << i;
            }
        }
        NetPenalty { map: self, values, foreign }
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

impl World {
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
        let Some(map) = self.congestion.as_mut().filter(|m| m.historical) else { return };
        let pending = &mut Arc::make_mut(map).failed_escape_slots;
        if pending.len() < 128 && !pending.iter().any(|s| s.matches(net, site)) {
            pending.push(EscapeSlot {
                center: site.0,
                layer: site.1,
                beneficiary_net: net.into(),
                price: 0.45,
            });
        }
    }

    pub(crate) fn clear_failed(&mut self, net: &str) {
        if let Some(map) = &mut self.congestion {
            let map = Arc::make_mut(map);
            map.failed.remove(net);
            map.failed_escape_slots.retain(|s| s.beneficiary_net != net);
        }
    }

    pub(crate) fn finish_pass(&self, metrics: &mut Metrics) -> Option<Arc<CongestionMap>> {
        let map = self.congestion.as_ref()?;
        let mut history = map.history.clone();
        let mut overused = 0;
        for (i, h) in history.iter_mut().enumerate() {
            let demand = map.committed.total[i] + map.failed.total[i];
            if map.failed.total[i] <= 0. {
                continue;
            }
            let excess = demand - map.grid.capacity(i);
            if excess > 0. {
                overused += 1;
                if map.historical {
                    *h = (*h + 0.25 * excess).min(2.);
                    metrics.congestion_history_updates += 1;
                }
            }
        }
        metrics.congestion_overused_cells_peak =
            metrics.congestion_overused_cells_peak.max(overused);
        let mut slots = map.escape_slots.clone();
        if map.historical {
            for slot in &map.failed_escape_slots {
                if let Some(old) = slots.iter_mut().find(|s| {
                    s.matches(&slot.beneficiary_net, (slot.center, slot.layer))
                }) {
                    old.price = (old.price + slot.price).min(1.5);
                } else if slots.len() < 128 {
                    slots.push(slot.clone());
                } else {
                    continue;
                }
                metrics.congestion_history_updates += 1;
            }
        }
        let mut next = CongestionMap {
            grid: map.grid.clone(),
            historical: map.historical,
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
            assert_eq!(map.failed.total[via_plane..].iter().filter(|&&d| d > 0.).count(), 1);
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
                let expected = if mode == "full" { (0.45 * pass as f64).min(1.5) } else { 0. };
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
        w.record_demand(&json!({"net":"A","layer_id":1,"width_mm":0.2,
            "start_x_mm":3.75,"start_y_mm":2.25,"end_x_mm":6,"end_y_mm":2.25}), false);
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
