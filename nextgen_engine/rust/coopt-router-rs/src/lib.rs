mod clearance;
mod connectivity;
mod diff_pair;
mod feedback;
mod geometry;
mod pathfinder;
pub mod protocol;
mod signature;
mod smooth;
pub mod transaction;
pub mod views;
use clearance::World;
use geometry::{Pad, Pt};
use pathfinder::Search;
use protocol::*;
pub use protocol::{describe, Request};
use serde_json::{json, Value};
use smooth::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

type Group = Vec<Vertex>;
fn terminal(p: &Pad) -> Group {
    p.layers.iter().map(|&l| (p.p, l)).collect()
}
// A wide power trace may not fit between adjacent lands at the pad centre.
// Move its contact along the land, keeping positive copper overlap and full width.
fn contact(p: &Pad, w: &World, rule: Rule, plane: bool) -> Pad {
    let mut result = p.clone();
    let net = w.bind(&p.net);
    if p.layers
        .iter()
        .any(|&l| w.validate_track(net, l, p.p, p.p, rule.width))
    {
        return result;
    }
    for i in 1..=40 {
        for d in 0..16 {
            let theta = d as f64 * std::f64::consts::PI / 8.;
            let a = (
                p.p.0 + i as f64 * 0.05 * theta.cos(),
                p.p.1 + i as f64 * 0.05 * theta.sin(),
            );
            let reach = rule.width * 0.44;
            let hits = match &p.shape {
                geometry::Shape::Segment(c, b) => {
                    geometry::segment_distance(*c, *b, a, a) < p.radius + reach
                }
                geometry::Shape::Area(poly) => poly.touches(a, a, reach),
            };
            if hits
                && p.layers
                    .iter()
                    .any(|&l| w.validate_track(net, l, a, a, rule.width))
            {
                if !plane {
                    result.p = a;
                    return result;
                }
                // Check both ends of a fine-pitch land before committing
                // to an escape direction that may have no space for a via.
                if result.p == p.p {
                    result.p = a
                }
                for step in 1..=10 {
                    let dist = step as f64 * 0.15;
                    let b = (a.0 + dist * theta.cos(), a.1 + dist * theta.sin());
                    if w.validate_via(net, b, rule.diameter, rule.drill)
                        && p.layers
                            .iter()
                            .any(|&l| w.validate_track(net, l, a, b, rule.width))
                    {
                        result.p = a;
                        return result;
                    }
                }
            }
        }
    }
    result
}
fn sample(group: &mut Group, a: Pt, b: Pt, l: i64) {
    let n = (distance(a, b) / 0.32).ceil().max(1.) as usize;
    for i in 0..=n {
        let u = i as f64 / n as f64;
        group.push(((a.0 + (b.0 - a.0) * u, a.1 + (b.1 - a.1) * u), l))
    }
}
fn attach(groups: &mut Vec<Group>, mut g: Group) {
    for i in (0..groups.len()).rev() {
        if groups[i]
            .iter()
            .any(|&(a, l)| g.iter().any(|&(b, k)| l == k && distance(a, b) < 1e-6))
        {
            g.extend(groups.swap_remove(i))
        }
    }
    groups.push(g)
}
struct Session<'a> {
    req: &'a Value,
    world: World,
    tracks: Vec<Value>,
    vias: Vec<Value>,
    layers: Vec<i64>,
    pitch: f64,
    deadline: Instant,
    prices: Vec<([f64; 4], f64)>,
    ids: BTreeSet<String>,
}
impl Session<'_> {
    fn add(&mut self, mut v: Value, via: bool) {
        let mut i = self.ids.len();
        while !self.ids.insert(s(&v["id"]).to_string()) {
            i += 1;
            v["id"] = json!(format!("rs{i:014x}"))
        }
        if via {
            self.world.add_via(&v);
            self.vias.push(v)
        } else {
            self.world.add_track(&v);
            self.tracks.push(v)
        }
    }
    fn generated(&mut self, mut item: Value, via: bool) {
        self.world.generated(&mut item, via);
        self.add(item, via)
    }
    fn emit(&mut self, n: &str, path: &[Vertex], rule: Rule) {
        for edge in path.windows(2) {
            let ((a, l), (b, k)) = (edge[0], edge[1]);
            let id = format!("c0{:014x}", self.ids.len());
            if l != k {
                self.generated(json!({"id":id,"net":n,"x_mm":a.0,"y_mm":a.1,"drill_mm":rule.drill,"diameter_mm":rule.diameter}),true)
            } else if distance(a, b) > 1e-8 {
                self.generated(json!({"id":id,"net":n,"layer_id":l,"start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1,"width_mm":rule.width}),false)
            }
        }
    }
    fn wire(
        &mut self,
        n: &str,
        a: &Group,
        b: &Group,
        rule: Rule,
        limit: usize,
    ) -> Option<Vec<Vertex>> {
        if Instant::now() >= self.deadline {
            return None;
        }
        let layers: Vec<_> = self
            .layers
            .iter()
            .copied()
            .filter(|&l| self.world.route_layer(n, l))
            .collect();
        let search = Search {
            world: &self.world,
            net: n,
            rule,
            layers: &layers,
            pitch: self.pitch,
            deadline: self.deadline,
            prices: &self.prices,
            hint: self.req["layer_hints"][n].as_i64(),
            via_limit: limit,
        };
        let allowed = |v: &&Vertex| layers.contains(&v.1);
        let a: Group = a.iter().filter(allowed).copied().collect();
        let b: Group = b.iter().filter(allowed).copied().collect();
        if a.is_empty() || b.is_empty() {
            return None;
        }
        let path = if a.len() >= b.len() {
            search.wire(&a, &b)
        } else {
            search.wire(&b, &a)
        }?;
        self.emit(n, &path, rule);
        Some(path)
    }
    // Reserve access to tight lands before broad plane trunks take the
    // escape corridor. A legal straight stub ends on a possible via site.
    fn escape(&mut self, p: &Pad, rule: Rule) {
        let n = &p.net;
        let net = self.world.bind(n);
        if self.world.validate_via(net, p.p, rule.diameter, rule.drill) {
            return;
        }
        for i in 1..=10 {
            for d in 0..8 {
                let theta = d as f64 * std::f64::consts::FRAC_PI_4;
                let a = (
                    p.p.0 + theta.cos() * 0.15 * i as f64,
                    p.p.1 + theta.sin() * 0.15 * i as f64,
                );
                if !self.world.validate_via(net, a, rule.diameter, rule.drill) {
                    continue;
                }
                for &l in &p.layers {
                    if self.world.validate_track(net, l, p.p, a, rule.width) {
                        self.emit(n, &[(p.p, l), (a, l)], rule);
                        return;
                    }
                }
            }
        }
    }
    fn fanout(&mut self, n: &str, pads: &[&Pad], plane: i64, rule: Rule) {
        let net = self.world.bind(n);
        for p in pads {
            if p.layers
                .iter()
                .any(|&l| self.world.zone(n, l, p.p).is_some())
                || p.layers.contains(&plane)
                || self
                    .vias
                    .iter()
                    .any(|v| v["net"] == n && distance(xy(v), p.p) < 0.01)
            {
                continue;
            }
            'near: for radius in 0..=10 {
                for d in 0..16 {
                    let angle = d as f64 * std::f64::consts::PI / 8.;
                    let r = radius as f64 * 0.15;
                    let b = (p.p.0 + r * angle.cos(), p.p.1 + r * angle.sin());
                    if !self.world.validate_via(net, b, rule.diameter, rule.drill) {
                        continue;
                    }
                    for &l in &p.layers {
                        if self.world.validate_track(net, l, p.p, b, rule.width) {
                            self.emit(n, &[(p.p, l), (b, l), (b, plane)], rule);
                            break 'near;
                        }
                    }
                }
            }
        }
    }
    fn branch(&mut self, n: &str, pads: &[&Pad]) -> Vec<Pt> {
        let mut rule = rule(self.req, n);
        let pair = arr(&self.req["contract"]["diff_pairs"])
            .iter()
            .find(|p| p["positive_net"] == n || p["negative_net"] == n);
        if let Some(p) = pair {
            rule.width = p["width_mm"].as_f64().unwrap_or(0.15)
        }
        let plane = self
            .layers
            .iter()
            .find(|l| {
                self.world.legacy_planes
                    && self.req["board"]["plane_layer_nets"][l.to_string()] == n
            })
            .copied();
        if let Some(l) = plane {
            self.fanout(n, pads, l, rule)
        }
        let mut groups: Vec<Group> = pads.iter().map(|p| terminal(p)).collect();
        for t in self.tracks.iter().filter(|t| t["net"] == n) {
            let mut g = vec![];
            for e in geometry::track_points(t).windows(2) {
                sample(&mut g, e[0], e[1], t["layer_id"].as_i64().unwrap())
            }
            if self.req["local_window"].is_object() {
                g.retain(|v| inside(v.0, bbox(&self.req["local_window"])))
            }
            if !g.is_empty() {
                attach(&mut groups, g)
            }
        }
        for v in self.vias.iter().filter(|v| v["net"] == n) {
            if self.req["local_window"].is_object()
                && !inside(xy(v), bbox(&self.req["local_window"]))
            {
                continue;
            }
            attach(
                &mut groups,
                self.layers
                    .iter()
                    .filter(|&&l| via_land(v, l))
                    .map(|&l| (xy(v), l))
                    .collect(),
            )
        }
        if let Some(l) = plane {
            // A single branch can join several pours. Merge their samples
            // transitively rather than attaching the first matching pour.
            let mut zones: Vec<(BTreeSet<usize>, Group)> = vec![];
            for g in &mut groups {
                let mut ids: BTreeSet<_> = g
                    .iter()
                    .filter(|v| v.1 == l)
                    .flat_map(|&(a, _)| self.world.zones(n, l, a, a, 0.))
                    .collect();
                if ids.is_empty() {
                    continue;
                }
                for i in (0..zones.len()).rev() {
                    if !ids.is_disjoint(&zones[i].0) {
                        let (other, samples) = zones.swap_remove(i);
                        ids.extend(other);
                        g.extend(samples);
                    }
                }
                zones.push((ids, std::mem::take(g)));
            }
            groups.extend(zones.into_iter().map(|(_, samples)| samples));
        }
        if let Some(l) = plane {
            for g in &mut groups {
                if g.iter().any(|v| v.1 == l) {
                    g.retain(|v| v.1 == l)
                }
            }
        }
        groups.retain(|g| !g.is_empty());
        let mut failed = vec![];
        // Prim growth with every sampled branch available as a source.
        groups.sort_by_key(Vec::len);
        let Some(mut tree) = groups.pop() else {
            return vec![];
        };
        while !groups.is_empty() {
            let idx = groups
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    let d = g
                        .iter()
                        .flat_map(|&(a, l)| {
                            tree.iter()
                                .map(move |&(b, k)| distance(a, b) + if l == k { 0. } else { 1.5 })
                        })
                        .fold(f64::INFINITY, f64::min);
                    (i, d)
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .0;
            let g = groups.swap_remove(idx);
            let limit = pair.map_or(5, |p| {
                (p["max_vias"].as_u64().unwrap_or(2) as usize)
                    .saturating_sub(self.vias.iter().filter(|v| v["net"] == n).count())
            });
            if let Some(path) = self.wire(n, &tree, &g, rule, limit) {
                tree.extend(g);
                for w in path.windows(2) {
                    if w[0].1 == w[1].1 {
                        sample(&mut tree, w[0].0, w[1].0, w[0].1)
                    } else {
                        tree.extend(self.layers.iter().map(|&l| (w[0].0, l)))
                    }
                }
            } else {
                failed.push(g[0].0)
            }
        }
        if !failed.is_empty() {
            failed.push(tree[0].0)
        }
        failed
    }
}

pub fn inspect(request: Request) -> Value {
    let req = request.into_json();
    let copper = if req["previous_routing"].is_object() {
        &req["previous_routing"]
    } else {
        &req["board"]
    };
    views::inspect(&req, arr(&copper["tracks"]), arr(&copper["vias"]))
}

pub fn route(request: Request) -> Result<Value, &'static str> {
    let started = Instant::now();
    let mut req = request.into_json();
    if req["contract"]
        .get("length_metric")
        .is_some_and(|m| m != "trace_centerline_2d")
    {
        return Err("unsupported length_metric");
    }
    let deadline = started
        + Duration::from_secs_f64(
            req["time_budget_s"]
                .as_f64()
                .unwrap_or(30.)
                .clamp(0., 3600.),
        );
    let all = geometry::pads(&req);
    if !req["board"].is_object() || !req["contract"].is_object() || !req["placement"].is_object() {
        return Err("expected board, placement and contract objects");
    }
    if !req["resolved_rules"].is_object()
        && (req["board"]["native_rules"].is_object()
            || req["contract"]["named_fab_preset"].is_object())
    {
        return Err("native rules and fabrication presets require resolved_rules");
    }
    let mut targets: BTreeSet<String> = if req["target_nets"].is_array() {
        arr(&req["target_nets"])
            .iter()
            .map(|n| s(n).to_owned())
            .collect()
    } else {
        all.iter().map(|p| p.net.clone()).collect()
    };
    targets.remove("");
    if let Some(pairs) = req["contract"]["diff_pairs"].as_array_mut() {
        pairs.retain(|p| {
            ["positive_net", "negative_net"]
                .iter()
                .all(|k| targets.contains(s(&p[k])))
        });
    }
    let window = req["local_window"]
        .as_object()
        .map(|_| bbox(&req["local_window"]));
    let refs = arr(&req["target_endpoints"]);
    let pads: Vec<_> = all
        .iter()
        .filter(|p| {
            targets.contains(&p.net)
                && !p.layers.is_empty()
                && window.is_none_or(|b| inside(p.p, b))
                && (!refs.iter().any(|r| r["net"] == p.net) || refs.iter().any(|r| matches(p, r)))
        })
        .cloned()
        .collect();
    let mut nets: BTreeMap<&str, Vec<&Pad>> = BTreeMap::new();
    for p in &pads {
        nets.entry(&p.net).or_default().push(p)
    }
    let board = &req["board"];
    let prev = if req["previous_routing"].is_object() {
        &req["previous_routing"]
    } else {
        board
    };
    let mut layers: Vec<_> = arr(&board["active_copper_layers"])
        .iter()
        .filter_map(Value::as_i64)
        .collect();
    if layers.is_empty() {
        layers = vec![1, 2]
    }
    let mut base = Session {
        req: &req,
        world: World::new(&req),
        tracks: vec![],
        vias: vec![],
        layers,
        pitch: 0.15,
        deadline,
        prices: pathfinder::prices(&req),
        ids: BTreeSet::new(),
    };
    let preserve_all = req["contract"]["run_policy"]["routing_retention"] == "preserve_existing";
    for (key, via) in [("tracks", false), ("vias", true)] {
        for v in arr(&board[key])
            .iter()
            .filter(|v| preserve_all || preserved(v))
            .chain(arr(&prev[key]))
        {
            if base.ids.contains(s(&v["id"])) {
                continue;
            }
            if preserved(v)
                || preserve_all
                || !nets.contains_key(s(&v["net"]))
                || window.is_some_and(|b| {
                    if via {
                        !inside(xy(v), b)
                    } else {
                        geometry::track_points(v).iter().any(|&p| !inside(p, b))
                    }
                })
            {
                base.add(v.clone(), via)
            }
        }
    }
    let world_build_ms = started.elapsed().as_secs_f64() * 1000.;
    let mut connectivity_ms = 0.;
    let contacts: Vec<_> = pads
        .iter()
        .map(|p| {
            contact(
                p,
                &base.world,
                rule(&req, &p.net),
                base.world.legacy_planes
                    && base
                        .layers
                        .iter()
                        .any(|l| board["plane_layer_nets"][l.to_string()] == p.net),
            )
        })
        .collect();
    let endpoints = nets;
    let mut nets: BTreeMap<&str, Vec<&Pad>> = BTreeMap::new();
    for p in &contacts {
        nets.entry(&p.net).or_default().push(p)
    }
    for d in arr(&req["contract"]["decoupling"]) {
        let find = |key: &str| contacts.iter().find(|p| matches(p, &d[key]));
        if let (Some(a), Some(b)) = (find("cap_endpoint"), find("target_endpoint")) {
            base.wire(&a.net, &terminal(a), &terminal(b), rule(&req, &a.net), 1);
        }
    }
    let (tracks, vias) = diff_pair::route(
        &req,
        &base.world,
        &pads,
        &base.vias,
        deadline.min(Instant::now() + Duration::from_secs(1)),
    );
    for t in tracks {
        base.add(t, false)
    }
    for v in vias {
        base.add(v, true)
    }
    let mut best: Option<(Session<'_>, BTreeMap<&str, Vec<Pt>>)> = None;
    let mut score = (usize::MAX, usize::MAX, usize::MAX, usize::MAX, usize::MAX);
    let mut priority = BTreeSet::new();
    let mut passes = 0;
    for pitch in [0.15, 0.125, 0.18, 0.1, 0.16, 0.12, 0.09, 0.075] {
        passes += 1;
        let mut run = Session {
            pitch,
            world: base.world.clone(),
            tracks: base.tracks.clone(),
            vias: base.vias.clone(),
            ids: base.ids.clone(),
            layers: base.layers.clone(),
            prices: base.prices.clone(),
            ..base
        };
        if matches!(passes, 2 | 4 | 6) && run.layers.len() >= 4 && nets.len() > 10 {
            for p in &contacts {
                if nets[p.net.as_str()].len() < 2
                    || p.layers.len() != 1
                    || Instant::now() >= deadline
                {
                    continue;
                }
                if arr(&req["contract"]["diff_pairs"])
                    .iter()
                    .any(|d| d["positive_net"] == p.net || d["negative_net"] == p.net)
                {
                    continue;
                }
                let rule = rule(&req, &p.net);
                if rule.width <= 0.2
                    && contacts
                        .iter()
                        .any(|q| q.net != p.net && q.comp == p.comp && distance(p.p, q.p) < 0.75)
                {
                    run.escape(p, rule);
                }
            }
        }
        let mut order: Vec<_> = nets.keys().copied().collect();
        // Alternate global negotiation with focused retries. Keep successful
        // nets and rip up only the unresolved ones on the last two passes.
        if passes > 6 {
            let (winner, unresolved) = best.as_ref().unwrap();
            order.retain(|n| unresolved.contains_key(n));
            for (items, via) in [(&winner.tracks, false), (&winner.vias, true)] {
                for item in items {
                    if !base.ids.contains(s(&item["id"]))
                        && !unresolved.contains_key(s(&item["net"]))
                    {
                        run.add(item.clone(), via)
                    }
                }
            }
        }
        order.sort_by_key(|&n| {
            (
                !priority.contains(n),
                !arr(&req["contract"]["diff_pairs"])
                    .iter()
                    .any(|p| p["positive_net"] == n || p["negative_net"] == n),
                std::cmp::Reverse(nets[n].len()),
            )
        });

        for n in order {
            let failed = run.branch(n, &nets[n]);
            if !failed.is_empty() {
                for &(x, y) in &failed {
                    base.prices
                        .push(([x - 0.8, y - 0.8, x + 0.8, y + 0.8], 0.65))
                }
            }
        }
        let check = Instant::now();
        let (errors, failed_constraints) = connectivity::disconnected(&mut run, false, &endpoints);
        connectivity_ms += check.elapsed().as_secs_f64() * 1000.;
        priority = errors.keys().copied().collect();
        let key = (
            errors
                .iter()
                .filter(|(n, _)| {
                    run.world.legacy_planes
                        && run
                            .layers
                            .iter()
                            .any(|l| board["plane_layer_nets"][l.to_string()] == **n)
                })
                .map(|(_, p)| p.len())
                .sum(),
            errors.values().map(Vec::len).sum(),
            errors.len(),
            failed_constraints,
            run.vias.len(),
        );
        if key < score {
            score = key;
            best = Some((run, errors))
        }
        if (priority.is_empty() && failed_constraints == 0) || Instant::now() >= deadline {
            break;
        }
    }
    let (mut run, mut errors) = best.unwrap();
    let mut failed_constraints = score.3;
    if !errors.is_empty() && Instant::now() < deadline {
        let pitch = run.pitch;
        run.pitch = 0.1;
        let check = Instant::now();
        (errors, failed_constraints) = connectivity::disconnected(&mut run, true, &endpoints);
        connectivity_ms += check.elapsed().as_secs_f64() * 1000.;
        run.pitch = pitch;
    }
    let routing_search_ms =
        started.elapsed().as_secs_f64() * 1000. - world_build_ms - connectivity_ms;
    let mut feedback = feedback::make(
        &req,
        &all,
        &errors,
        &run.layers,
        Instant::now() >= deadline,
        &endpoints,
    );
    let converged = errors.is_empty() && failed_constraints == 0;
    feedback["converged"] = json!(converged);
    // Only a reloaded and independently verified result can be promoted.
    feedback["solve_status"] = json!(if converged {
        SolveStatus::Unverified
    } else if Instant::now() >= deadline {
        SolveStatus::BudgetExhausted
    } else {
        SolveStatus::SearchExhausted
    });
    Ok(
        json!({"result":{"engine_name":"coopt-router-rs","tracks":run.tracks,"vias":run.vias,"metrics":{"rust_parse_ms":0.,"world_build_ms":world_build_ms,"routing_search_ms":routing_search_ms,"connectivity_ms":connectivity_ms,"elapsed_ms":started.elapsed().as_secs_f64()*1000.,"ripup_passes":passes-1,"grid_pitch_mm":run.pitch,"routed_nets":nets.len()-errors.len()}},"feedback":feedback}),
    )
}
