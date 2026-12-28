pub mod boundary;
mod cleanup;
mod clearance;
mod congestion;
mod connectivity;
mod contact;
mod corners;
mod density;
mod diff_pair;
mod escape;
mod feedback;
mod geometry;
mod hygiene;
#[cfg(test)]
mod joint_pose_tests;
mod length_budget;
#[cfg(test)]
mod m6_escape_tests;
#[cfg(test)]
mod m6_pour_tests;
mod overlay;
mod pathfinder;
mod pour;
pub mod protocol;
pub mod ripup;
mod shove;
mod signature;
mod smooth;
mod swap;
mod tighten;
mod topology;
pub mod transaction;
pub mod views;
#[cfg(test)]
mod wave1_tests;
#[cfg(test)]
mod wave2_tests;
use clearance::World;
use geometry::{Pad, Pt};
use pathfinder::{FailureCode, Search};
use protocol::*;
pub use protocol::{describe, Request};
use serde_json::{json, Value};
use smooth::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

type Group = Vec<Vertex>;
fn terminal(p: &Pad, world: &World, rule: Rule) -> Group {
    let net = world.bind(&p.net);
    let mut group = Vec::new();
    for q in contact::contacts(p, world, rule) {
        for &layer in &p.layers {
            if world.validate_track(net, layer, q, q, rule.width) {
                group.push((q, layer));
            }
        }
    }
    group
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
#[derive(Clone)]
struct Session<'a> {
    req: &'a Value,
    world: World,
    tracks: Vec<Value>,
    vias: Vec<Value>,
    layers: Vec<i64>,
    pitch: f64,
    deadline: Instant,
    prices: Vec<pathfinder::Price>,
    escapes: escape::Ledger,
    failures: Vec<Value>,
    metrics: feedback::Metrics,
    telemetry: feedback::Telemetry,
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
    fn emit(&mut self, n: &str, path: &[Vertex], rule: Rule) {
        for (mut v, via) in self.path_objects(n, path, rule) {
            self.world.generated(&mut v, via);
            self.add(v, via);
        }
    }
    fn path_objects(&self, n: &str, path: &[Vertex], rule: Rule) -> Vec<(Value, bool)> {
        let mut index = self.ids.len();
        path.windows(2).filter_map(|edge| {
            let ((a,l),(b,k))=(edge[0],edge[1]);
            let id=loop {
                let id=format!("c0{index:014x}");
                index+=1;
                if !self.ids.contains(&id){break id;}
            };
            if l!=k {
                Some((json!({"id":id,"net":n,"x_mm":a.0,"y_mm":a.1,"drill_mm":rule.drill,"diameter_mm":rule.diameter}),true))
            } else if distance(a,b)>1e-8 {
                Some((json!({"id":id,"net":n,"layer_id":l,"start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1,"width_mm":rule.width}),false))
            } else { None }
        }).collect()
    }
    fn search<'s>(&'s self, n: &'s str, rule: Rule, layers: &'s [i64], limit: usize) -> Search<'s> {
        Search {
            world: &self.world,
            net: n,
            rule,
            layers,
            pitch: self.pitch,
            deadline: self.deadline,
            prices: &self.prices,
            hint: self.req["layer_hints"][n].as_i64(),
            via_limit: limit,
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
            self.failure(n, FailureCode::Deadline);
            return None;
        }
        let layers: Vec<_> = self
            .layers
            .iter()
            .copied()
            .filter(|&l| self.world.route_layer(n, l))
            .collect();
        // Unresolved stages may use single-lane search, but their per-lane
        // via cap still applies across all branches and existing copper.
        let limit = arr(&self.req["contract"]["diff_pairs"])
            .iter()
            .filter(|p| p["positive_net"] == n || p["negative_net"] == n)
            .map(|p| {
                (p["max_vias"].as_u64().unwrap_or(2) as usize)
                    .saturating_sub(self.vias.iter().filter(|v| v["net"] == n).count())
            })
            .fold(limit, usize::min);
        let search = self.search(n, rule, &layers, limit);
        let allowed = |v: &&Vertex| layers.contains(&v.1);
        let a: Group = a.iter().filter(allowed).copied().collect();
        let b: Group = b.iter().filter(allowed).copied().collect();
        let result = if a.len() >= b.len() {
            search.wire(&a, &b)
        } else {
            search.wire(&b, &a)
        };
        let path = match result {
            Ok(route) => {
                self.metrics.observe(route.metrics);
                if length_budget::constrained(self.req, n) {
                    return length_budget::branch(self, n, rule, route);
                }
                route.vertices
            }
            Err(err) => {
                self.metrics.observe(err.metrics);
                if !matches!(
                    err.code,
                    FailureCode::NoLegalContact | FailureCode::LayerPolicyBlocked
                ) {
                    if matches!(
                        err.code,
                        FailureCode::NodeLimit
                            | FailureCode::OpenSetExhausted
                            | FailureCode::ViaSiteBlocked
                            | FailureCode::ViaBudgetExhausted
                    ) {
                        // b is the unattached group even when search direction is reversed.
                        if let Some(&site) = b.iter().min_by(|u, v| {
                            let cost =
                                |p: &Vertex| err.closest_probe.map_or(0., |q| distance(p.0, q.0));
                            cost(u).total_cmp(&cost(v))
                        }) {
                            self.world.failed_escape(n, site);
                        }
                    }
                    let chokes = err
                        .closest_probe
                        .into_iter()
                        .chain(err.top_blockers.iter().map(|hit| (hit.point, hit.layer_id)));
                    self.world.failed_demand(n, &a, &b, rule, chokes);
                }
                self.failures.push(json!(err));
                return None;
            }
        };
        if !escape::permit_path(self, n, &path, rule) {
            self.failure(n, FailureCode::ReservationConflict);
            return None;
        }
        self.emit(n, &path, rule);
        Some(path)
    }
    fn failure(&mut self, n: &str, code: FailureCode) {
        self.failures
            .push(json!({"net":n,"code":code,"solve_status":code.status(),
            "expanded_nodes":0,"closest_dist_mm":null,"min_margin_mm":null,"top_blockers":[]}));
    }
    fn allocate(
        &mut self,
        pads: &[&Pad],
        plane: Option<i64>,
        dense: &BTreeSet<String>,
        deadline: Instant,
    ) {
        if pads.is_empty() || Instant::now() >= self.deadline {
            return;
        }
        let stats = escape::allocate(self, pads, plane, dense, deadline);
        self.metrics.joint_escape_clusters += stats.joint_escape_clusters;
        self.metrics.joint_escape_commits += stats.joint_escape_commits;
        self.metrics.joint_escape_backtracks += stats.joint_escape_backtracks;
        self.metrics.joint_escape_pins_escaped += stats.joint_escape_pins_escaped;
        self.metrics.escape_commits += stats.commits;
        self.metrics.escape_rollbacks += stats.rollbacks;
        for net in stats.conflicts {
            self.failure(&net, FailureCode::ReservationConflict)
        }
    }
    fn branch<'p>(&mut self, n: &str, pads: &[&'p Pad], verified: bool) -> Vec<&'p Pad> {
        let mut missing = Vec::new();
        let rule = rule(self.req, n);
        // A narrow landing cannot seed a nominal-width search on its own.
        // Stage the stub and trunk together before declaring a blocked pad.
        let mut landings: Vec<_> = pads
            .iter()
            .map(|p| terminal(p, &self.world, rule))
            .collect();
        let blocked: Vec<_> = pads
            .iter()
            .copied()
            .zip(&landings)
            .filter_map(|(p, g)| {
                (rule.neck_width.is_some()
                    && pads.len() > 1
                    && p.layers.iter().any(|&l| self.world.route_layer(n, l))
                    && g.is_empty())
                .then_some(p)
            })
            .collect();
        if !blocked.is_empty() {
            let prior = self.failures.len();
            let tracks = self.tracks.len();
            let connected = escape::recover_pad_entries(self, n, pads, &blocked, rule, true);
            self.failures.truncate(prior);
            if connected {
                self.world.clear_failed(n);
                return missing;
            }
            if self.tracks.len() != tracks {
                landings = pads
                    .iter()
                    .map(|p| terminal(p, &self.world, rule))
                    .collect();
            }
        }
        let plane = self
            .layers
            .iter()
            .find(|l| {
                self.world.legacy_planes
                    && self.req["board"]["plane_layer_nets"][l.to_string()] == n
            })
            .copied();
        let mut groups = Vec::new();
        // An off-grid tap or midspan contact need not coincide with a sample.
        // Grow from the certified islands when a pre-routed trunk is present.
        let certified = (verified
            || !blocked.is_empty()
            || length_budget::constrained(self.req, n)
            || self.req["local_window"].is_object())
        .then(|| {
            let base = transaction::ImmutableBase::from_routing(self.req, &self.tracks, &self.vias);
            let view = views::ElectricalConnectivityView::on_net(&base.view(), n);
            (view.terminals(), view.taps(n))
        });
        let mut grouped = BTreeMap::new();
        for (p, g) in pads.iter().zip(landings) {
            if g.is_empty() && !blocked.is_empty() {
                if let Some((roots, _)) = &certified {
                    let root = roots[&views::pad_key(p)];
                    if pads
                        .iter()
                        .any(|q| !std::ptr::eq(*p, *q) && roots[&views::pad_key(q)] == root)
                    {
                        grouped.entry(root).or_insert_with(Vec::new);
                        continue;
                    }
                }
            }
            if g.is_empty() && pads.len() > 1 {
                if p.layers.iter().all(|&l| !self.world.route_layer(n, l)) {
                    self.failure(n, FailureCode::LayerPolicyBlocked);
                } else {
                    missing.push(*p);
                    let probes: Group = p.layers.iter().map(|&l| (p.p, l)).collect();
                    let failure = self.search(n, rule, &p.layers, 0).blocked_contact(&probes);
                    self.failures.push(json!(failure));
                }
            } else if let Some((roots, _)) = &certified {
                grouped
                    .entry(roots[&views::pad_key(p)])
                    .or_insert_with(Vec::new)
                    .extend(g);
            } else if !g.is_empty() {
                groups.push(g);
            }
        }
        if let Some((_, mut taps)) = certified {
            if verified {
                self.metrics.plane_fanout_fallbacks += grouped.len().saturating_sub(1);
            }
            let window = self.req["local_window"]
                .as_object()
                .map(|_| bbox(&self.req["local_window"]));
            for (root, mut g) in grouped {
                g.extend(taps.remove(&root).into_iter().flatten().filter(|v| {
                    (!verified || self.world.route_layer(n, v.1))
                        && window.is_none_or(|b| inside(v.0, b))
                }));
                groups.push(g);
            }
            // A frozen crossing can carry a terminal outside this window.
            // Its in-window portion remains an attachment target.
            if let Some(bounds) = window {
                for mut g in taps.into_values() {
                    g.retain(|v| inside(v.0, bounds));
                    groups.push(g);
                }
            }
        } else {
            for t in self.tracks.iter().filter(|t| t["net"] == n) {
                let mut g = vec![];
                for e in geometry::track_points(t).windows(2) {
                    sample(&mut g, e[0], e[1], t["layer_id"].as_i64().unwrap())
                }
                if !g.is_empty() {
                    attach(&mut groups, g)
                }
            }
            for v in self.vias.iter().filter(|v| v["net"] == n) {
                attach(
                    &mut groups,
                    self.layers
                        .iter()
                        .filter(|&&l| via_land(v, l))
                        .map(|&l| (xy(v), l))
                        .collect(),
                )
            }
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
        // Prim growth with every sampled branch available as a source.
        groups.sort_by_key(Vec::len);
        let Some(mut tree) = groups.pop() else {
            return missing;
        };
        while !groups.is_empty() {
            if Instant::now() >= self.deadline {
                self.failure(n, FailureCode::Deadline);
                break;
            }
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
            if let Some(path) = self.wire(n, &tree, &g, rule, 5) {
                tree.extend(g);
                for w in path.windows(2) {
                    if w[0].1 == w[1].1 {
                        sample(&mut tree, w[0].0, w[1].0, w[0].1)
                    } else {
                        tree.extend(self.layers.iter().map(|&l| (w[0].0, l)))
                    }
                }
            }
        }
        missing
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

// Negotiation prices only movable pairs. Replay the whole incumbent strictly
// before optimizing, including retained copper and drill-to-drill distances.
fn legal_incumbent(run: &Session) -> bool {
    let mut world = World::new(run.req);
    world.certified_necks.clone_from(&run.world.certified_necks);
    for t in &run.tracks {
        let name = s(&t["net"]);
        let gap = world
            .certified_necks
            .get(s(&t["id"]))
            .copied()
            .unwrap_or_else(|| world.clearance(name));
        if Instant::now() >= run.deadline
            || !geometry::track_points(t).windows(2).all(|p| {
                world.validate_track_with_clearance(
                    world.bind(name),
                    t["layer_id"].as_i64().unwrap_or(1),
                    p[0],
                    p[1],
                    geometry::swept_width(t),
                    gap,
                )
            })
        {
            return false;
        }
        world.add_track(t);
    }
    for v in &run.vias {
        if Instant::now() >= run.deadline
            || !world.validate_via(
                world.bind(s(&v["net"])),
                xy(v),
                f(&v["diameter_mm"]),
                f(&v["drill_mm"]),
            )
        {
            return false;
        }
        world.add_via(v);
    }
    true
}

pub fn route(request: Request) -> Result<Value, &'static str> {
    pathfinder::take_s2_invocations();
    pathfinder::take_budget_escalations();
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
    // One-sided requests must never rip up half a differential chain.
    for p in arr(&req["contract"]["diff_pairs"]) {
        let names = [s(&p["positive_net"]), s(&p["negative_net"])];
        if !names.iter().all(|n| targets.contains(*n)) {
            for n in names {
                targets.remove(n);
            }
        }
    }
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
        metrics: Default::default(),
        telemetry: Default::default(),
        failures: vec![],
        escapes: Default::default(),
    };
    let preserve_all = req["contract"]["run_policy"]["routing_retention"] == "preserve_existing";
    // A local winner may never have received a whole-board cleanup. Resume
    // the winning copper without asking negotiated routing to replace it.
    if req["cleanup_only"] == true {
        if !req["previous_routing"].is_object() || window.is_some() || !refs.is_empty() {
            return Err("cleanup requires a complete routing snapshot");
        }
        for (name, via) in [("tracks", false), ("vias", true)] {
            for item in arr(&prev[name]) {
                base.add(item.clone(), via);
            }
        }
        if !preserve_all {
            if legal_incumbent(&base) {
                tighten::optimize(&mut base, &targets);
            }
            cleanup::optimize(&mut base, &targets);
        }
        return Ok(
            json!({"result":{"engine_name":"coopt-router-rs","tracks":base.tracks,
            "vias":base.vias,"metrics":{}},"feedback":{}}),
        );
    }
    let total_budget = deadline.duration_since(started);
    let short_budget = total_budget <= Duration::from_secs(10);
    let strict_reserve = if short_budget {
        total_budget.mul_f64(0.30)
    } else {
        total_budget.mul_f64(0.15).min(Duration::from_secs(15))
    };
    // Even a short run needs a chance to remove blocking copper after
    // exhausting bounded searches against the unchanged world.
    let repair_reserve = if !preserve_all && total_budget >= Duration::from_secs(1) {
        if window.is_some() {
            (total_budget / 2).min(Duration::from_secs(3))
        } else {
            total_budget.mul_f64(0.20).min(Duration::from_secs(6))
        }
    } else {
        Duration::ZERO
    };
    let pass_deadline = deadline - repair_reserve;
    base.deadline = pass_deadline;
    let moved_nets: BTreeSet<String> = if window.is_some() && !preserve_all {
        let poses: BTreeMap<_, _> = arr(&req["placement"]["poses"])
            .iter()
            .map(|p| (s(&p["comp_id"]), p))
            .collect();
        arr(&board["components"])
            .iter()
            .filter(|c| {
                poses.get(s(&c["id"])).is_some_and(|p| {
                    ["x_mm", "y_mm", "angle_deg"]
                        .iter()
                        .any(|&k| (f(&c[k]) - f(&p[k])).abs() > 1e-6)
                        || s(&c["layer"]) != s(&p["layer"])
                })
            })
            .flat_map(|c| arr(&c["pads"]).iter().map(|p| s(&p["net"]).to_owned()))
            .filter(|n| !n.is_empty())
            .collect()
    } else {
        BTreeSet::new()
    };
    let interior = |v: &Value, via: bool, b: [f64; 4]| {
        if via {
            inside(xy(v), b)
        } else {
            geometry::track_points(v).iter().all(|&p| inside(p, b))
        }
    };
    let legal_in_world = |w: &World, v: &Value, via: bool| {
        let net = w.bind(s(&v["net"]));
        if via {
            w.validate_via_global(net, xy(v), f(&v["diameter_mm"]), f(&v["drill_mm"]))
        } else {
            let layer = v["layer_id"].as_i64().unwrap_or(1);
            let width = geometry::swept_width(v);
            geometry::track_points(v)
                .windows(2)
                .all(|e| w.validate_track_global(net, layer, e[0], e[1], width))
        }
    };
    let mut invalid_interior_nets: BTreeSet<String> = BTreeSet::new();
    let mut full_rip_nets: BTreeSet<String> = BTreeSet::new();
    if let Some(b) = window.filter(|_| !preserve_all) {
        for (key, via) in [("tracks", false), ("vias", true)] {
            for v in arr(&prev[key]) {
                let net = s(&v["net"]);
                if !preserved(v) && nets.contains_key(net) && !legal_in_world(&base.world, v, via) {
                    invalid_interior_nets.insert(net.to_owned());
                    if !interior(v, via, b) {
                        full_rip_nets.insert(net.to_owned());
                    }
                }
            }
        }
    }
    for (key, via) in [("tracks", false), ("vias", true)] {
        for v in arr(&board[key])
            .iter()
            .filter(|v| preserve_all || preserved(v))
            .chain(arr(&prev[key]))
        {
            if base.ids.contains(s(&v["id"])) {
                continue;
            }
            let net = s(&v["net"]);
            let keep_in_window = window.is_some_and(|b| {
                !full_rip_nets.contains(net)
                    && (!interior(v, via, b)
                        || (!moved_nets.contains(net) && !invalid_interior_nets.contains(net)))
            });
            if preserved(v) || preserve_all || !nets.contains_key(net) || keep_in_window {
                base.add(v.clone(), via)
            }
        }
    }
    if base.tracks.iter().any(|t| {
        let r = rule(&req, s(&t["net"]));
        r.neck_width.is_some() && f(&t["width_mm"]) < r.width
    }) {
        base.world = transaction::ImmutableBase::from_routing(&req, &base.tracks, &base.vias)
            .view()
            .routing_world();
    }
    let world_build_ms = started.elapsed().as_secs_f64() * 1000.;
    let mut connectivity_ms = 0.;
    let endpoints = &nets;
    let paired: BTreeSet<_> = arr(&req["contract"]["diff_pairs"])
        .iter()
        .flat_map(|p| [s(&p["positive_net"]), s(&p["negative_net"])])
        .collect();
    if window.is_some() && !preserve_all {
        ripup::repair_window(&mut base, &targets, &paired);
    }
    length_budget::route(&mut base, &pads, &paired);
    let ablation: Ablation = serde_json::from_value(req["ablation"].clone()).unwrap_or_default();
    let mut best: Option<(Session<'_>, BTreeMap<&str, Vec<Pt>>)> = None;
    let mut score = (usize::MAX, usize::MAX, usize::MAX, usize::MAX);
    let mut priority = BTreeSet::new();
    let mut fail_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut totals = base.metrics;
    base.world.congestion = congestion::CongestionMap::new(&req, &base.world, &base.layers);
    base.world.begin_negotiation(&targets);
    let dense = escape::dense_pads(&base, &all);
    let mut passes = 0usize;
    let mut stalled_strict = 0;
    let mut retry = targets.clone();
    let mut rents = BTreeMap::<String, f64>::new();
    let mut conflicts = BTreeMap::<String, usize>::new();
    let mut previous: Option<Session> = None;
    let mut dp_cap = Duration::ZERO;
    let mut peak_conflicts = 0;
    let mut u_paths = 0;
    let mut reachable = BTreeSet::new();
    let mut blocker_retries = 0;
    let pairs = arr(&req["contract"]["diff_pairs"]);
    let couple = |selected: &mut BTreeSet<String>| {
        for p in pairs {
            let names = [s(&p["positive_net"]), s(&p["negative_net"])];
            if names.iter().any(|n| selected.contains(*n)) {
                selected.extend(names.map(str::to_owned));
            }
        }
    };
    // Rebuild the spatial index from the immutable baseline plus survivors.
    // A selected lane always travels with its mate.
    let survivors = |prior: &Session, removed: &BTreeSet<String>| {
        let mut next = base.clone();
        next.world
            .certified_necks
            .clone_from(&prior.world.certified_necks);
        for (items, via) in [(&prior.tracks, false), (&prior.vias, true)] {
            for v in items {
                if !base.ids.contains(s(&v["id"])) && !removed.contains(s(&v["net"])) {
                    next.add(v.clone(), via);
                }
            }
        }
        next
    };
    let mut ledger = base.world.congestion.clone();
    let mut telemetry = base.telemetry.clone();
    loop {
        passes += 1;
        // Keep completed pairs together while repricing other nets.
        if let Some(old) = &previous {
            for p in pairs {
                let names = [s(&p["positive_net"]), s(&p["negative_net"])];
                if names
                    .iter()
                    .all(|n| !priority.contains(n) && old.tracks.iter().any(|v| v["net"] == *n))
                {
                    for n in names {
                        retry.remove(n);
                    }
                }
            }
        }
        couple(&mut retry);
        let mut run = previous
            .take()
            .map_or_else(|| base.clone(), |old| survivors(&old, &retry));
        run.metrics = Default::default();
        run.world.congestion = ledger.take();
        run.world.seed_demand(&run.tracks, &run.vias);
        // Refine only persistent failures. Extremely fine grids exhaust
        // the node budget before long trunks can reach their destination.
        let depth = fail_counts.values().copied().max().unwrap_or(0);
        run.pitch = base.pitch / (1. + 0.12 * (depth % 6) as f64);
        let refine_pitch = run.pitch;
        let remaining = pass_deadline.saturating_duration_since(Instant::now());
        let present = (0.35 * 6.0_f64.powi(passes.min(8) as i32 - 1)).min(512.);
        let strict = ablation.ablate_negotiation
            || run.world.congestion.is_none()
            || remaining < strict_reserve
            || present >= 512.;
        if !strict {
            run.world.present_factor = Some(present);
        }
        let mut order: Vec<_> = nets
            .keys()
            .copied()
            .filter(|n| retry.contains(*n))
            .collect();
        // A skipped ambiguous pair routes as single nets for this pass only.
        // Retrying it must reproduce the intent diagnostics in the new session.
        let mut paired = paired.clone();
        if order.iter().any(|n| paired.contains(n)) {
            // Redundant, interleaved pair lands can close both exits of
            // neighbouring wide pads. Reserve constrained escapes first.
            let mut adjacent = vec![];
            let mut local = dense.clone();
            let launches: Vec<_> = pads
                .iter()
                .filter(|q| {
                    paired.contains(q.net.as_str())
                        && pads
                            .iter()
                            .any(|r| r.comp == q.comp && r.net == q.net && r.p != q.p)
                })
                .collect();
            for &n in &order {
                if paired.contains(n) || nets[n].len() < 2 {
                    continue;
                }
                let r = rule(&req, n);
                for &p in &nets[n] {
                    if p.layers.len() != 1
                        || adjacent
                            .iter()
                            .any(|q: &&Pad| q.net == p.net && smooth::distance(q.p, p.p) < r.width)
                    {
                        continue;
                    }
                    if launches.iter().any(|q| {
                        smooth::distance(q.p, p.p) < 3. * r.diameter
                            && r.width > rule(&req, &q.net).width
                    }) {
                        local.insert(escape::key(p));
                        adjacent.push(p);
                    }
                }
            }
            run.allocate(&adjacent, None, &local, pass_deadline);
            let dp_start = Instant::now();
            let slice = if order.iter().all(|n| paired.contains(n)) {
                remaining
            } else {
                remaining / 4
            };
            dp_cap = dp_cap.max(slice);
            let mut request = req.clone();
            request["contract"]["diff_pairs"] = json!(pairs
                .iter()
                .filter(|p| retry.contains(s(&p["positive_net"])))
                .collect::<Vec<_>>());
            let output = diff_pair::route(
                &request,
                &run.world,
                &pads,
                &run.tracks,
                &run.vias,
                dp_start + slice,
            );
            run.metrics.dp_backtrack_attempts += output.dp_backtrack_attempts;
            run.metrics.dp_backtrack_commits += output.dp_backtrack_commits;
            telemetry.dp_elapsed_ms += dp_start.elapsed().as_secs_f64() * 1000.;
            telemetry.dp_diagnostics = output.dp_diagnostics;
            run.failures.extend(output.dp_failures);
            for names in output.skipped_ambiguous_pairs {
                for n in names {
                    if !pairs.iter().any(|p| {
                        p["intent_status"] != "ambiguous"
                            && (p["positive_net"] == n || p["negative_net"] == n)
                    }) {
                        paired.remove(n.as_str());
                    }
                }
            }
            for t in output.tracks {
                run.add(t, false)
            }
            for v in output.vias {
                run.add(v, true)
            }
        }
        order.retain(|n| !paired.contains(n));
        // The pass deadline protects plane fanout. Signal locks have a separate job cap.
        let mut planes: BTreeMap<i64, Vec<&Pad>> = BTreeMap::new();
        let eligible = pour::plane_pours(run.req, &run.world, &run.layers);
        let mut constrained = Vec::new();
        for &n in &order {
            if nets[n].len() < 2 {
                continue;
            }
            if eligible.iter().any(|p| p.net == n) {
                // Commit each net before building the next plane's antipads.
                for p in eligible.iter().filter(|p| p.net == n) {
                    let before = run.vias.len();
                    run.allocate(&nets[n], Some(p.layer), &dense, pass_deadline);
                    run.metrics.plane_fanout_vias += run.vias.len() - before;
                }
            } else if let Some(&l) = run
                .layers
                .iter()
                .find(|l| run.world.legacy_planes && board["plane_layer_nets"][l.to_string()] == n)
            {
                planes.entry(l).or_default().extend(nets[n].iter().copied());
            } else if passes % 2 == 0 {
                constrained.extend(nets[n].iter().copied().filter(|p| p.layers.len() == 1));
            } else if passes == 1 && !dense.is_empty() {
                constrained.extend(nets[n].iter().copied().filter(|p| {
                    p.layers.len() == 1
                        && dense.contains(&escape::key(p))
                        && nets[n].iter().any(|q| !q.layers.contains(&p.layers[0]))
                }));
            }
        }
        run.allocate(&constrained, None, &dense, pass_deadline);
        for (layer, lands) in planes {
            run.allocate(&lands, Some(layer), &dense, pass_deadline);
        }
        order.sort_by_key(|&n| {
            use std::cmp::Reverse;
            (
                !priority.contains(n),
                Reverse(conflicts.get(n).copied().unwrap_or(0)),
                Reverse(fail_counts.get(n).copied().unwrap_or(0)),
                Reverse(
                    nets[n]
                        .iter()
                        .filter(|p| dense.contains(&escape::key(p)))
                        .count(),
                ),
                Reverse(nets[n].len()),
                rents.get(n).copied().unwrap_or_default().to_bits(),
            )
        });

        let count = order.len();
        for (index, n) in order.into_iter().enumerate() {
            if Instant::now() >= pass_deadline {
                if nets[n].len() > 1 {
                    run.failure(n, FailureCode::Deadline)
                }
                escape::release(&mut run, n);
                continue;
            }
            // Large budgets rely on deterministic node tiers so trajectories stay
            // stable across budget levels; tight trial budgets still reserve a fair
            // share so one slow net cannot starve pending nets in the same pass.
            if short_budget {
                let now = Instant::now();
                let available = pass_deadline.saturating_duration_since(now);
                let share = available / (count - index) as u32;
                run.deadline = now + (share * 2).min((available + share) / 2);
            }
            let prior_failures = run.failures.len();
            // On a node-limited search, coarsen before refining: halving
            // the pitch would quadruple the states for the same corridor.
            run.pitch = if fail_counts.get(n).is_some_and(|k| k % 3 == 1)
                && best.as_ref().is_some_and(|(winner, _)| {
                    winner
                        .failures
                        .iter()
                        .any(|f| f["net"] == n && f["code"] == "NodeLimit")
                }) {
                base.pitch * 1.2
            } else {
                refine_pitch
            };
            let missing = run.branch(n, &nets[n], eligible.iter().any(|p| p.net == n));
            let r = rule(run.req, n);
            if r.neck_width.is_some()
                && (!missing.is_empty() || run.failures.len() > prior_failures)
                && escape::recover_pad_entries(&mut run, n, &nets[n], &missing, r, false)
            {
                run.world.clear_failed(n);
                run.failures.truncate(prior_failures);
            }
            escape::release(&mut run, n);
            run.deadline = pass_deadline;
        }
        let check = Instant::now();
        let (mut errors, mut failed_constraints) =
            connectivity::disconnected(&mut run, false, endpoints);
        connectivity_ms += check.elapsed().as_secs_f64() * 1000.;
        priority = errors.keys().copied().collect();
        retry = priority.iter().map(|n| n.to_string()).collect();
        for &net in &priority {
            *fail_counts.entry(net).or_default() += 1;
        }
        // U is constructive only. A failed bounded probe cannot certify a cut.
        if !ablation.ablate_ul_proof && !errors.is_empty() && Instant::now() < pass_deadline {
            let relaxed = run.world.relaxed();
            for (&n, missing) in &errors {
                if Instant::now() >= pass_deadline {
                    break;
                }
                let r = rule(&req, n);
                let Some(p) = nets[n].iter().find(|p| missing.contains(&p.p)) else {
                    continue;
                };
                // For longer runs let wire_fast's node limit bound the probe.
                let until = if short_budget {
                    let u_cap = (total_budget / 20)
                        .clamp(Duration::from_millis(25), Duration::from_millis(500));
                    pass_deadline.min(Instant::now() + u_cap)
                } else {
                    pass_deadline
                };
                let contacts = |pad: &Pad| {
                    let mut points = terminal(pad, &relaxed, r);
                    if let Some(width) = r.neck_width.filter(|_| points.is_empty()) {
                        let clearance = r.neck_clearance.unwrap_or_else(|| relaxed.clearance(n));
                        points.extend(
                            escape::transitions(&relaxed, until, pad, r, width, clearance)
                                .into_iter()
                                .map(|entry| entry.transition),
                        );
                    }
                    points
                };
                let from = contacts(p);
                let to: Group = nets[n]
                    .iter()
                    .filter(|q| {
                        q.p != p.p && (!missing.contains(&q.p) || missing.len() == nets[n].len())
                    })
                    .flat_map(|q| contacts(q))
                    .collect();
                let layers: Vec<_> = run
                    .layers
                    .iter()
                    .copied()
                    .filter(|&l| relaxed.route_layer(n, l))
                    .collect();
                let search = Search {
                    world: &relaxed,
                    prices: &[],
                    deadline: until,
                    ..run.search(n, r, &layers, usize::MAX)
                };
                if let Ok(route) = search.wire_fast(&from, &to) {
                    run.world.contested_path(n, &route.vertices, r);
                    u_paths += 1;
                    reachable.insert(n);
                }
            }
        }
        run.world.seed_demand(&run.tracks, &run.vias);
        let report = run.world.price_conflicts(&run.tracks, &run.vias, &targets);
        peak_conflicts = peak_conflicts.max(report.pairs.len());
        conflicts.clear();
        for (a, b) in &report.pairs {
            for n in [a, b] {
                retry.insert(n.clone());
                *conflicts.entry(n.clone()).or_default() += 1;
            }
        }
        blocker_retries += report.blockers.len();
        rents = report.blockers;
        retry.extend(rents.keys().cloned());
        ledger = run.world.finish_pass(&mut run.metrics);
        totals.merge(run.metrics);
        // Project each speculative pass onto a legal independent set. Prefer
        // keeping larger trees and paired lanes when choosing a vertex cover.
        if !report.pairs.is_empty() {
            let mut remove = BTreeSet::new();
            for (a, b) in report.pairs {
                if remove.contains(&a) || remove.contains(&b) {
                    continue;
                }
                let cost = |n: &String| {
                    (
                        paired.contains(n.as_str()),
                        nets.get(n.as_str()).map_or(0, Vec::len),
                        std::cmp::Reverse(conflicts[n]),
                    )
                };
                remove.insert(if cost(&a) < cost(&b) { a } else { b });
            }
            couple(&mut remove);
            let mut clean = survivors(&run, &remove);
            clean.metrics = run.metrics;
            clean.pitch = run.pitch;
            clean.failures = run.failures;
            run = clean;
            (errors, failed_constraints) = connectivity::disconnected(&mut run, false, endpoints);
        }
        run.world.present_factor = None;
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
        );
        let improved = key < score;
        if improved {
            score = key;
            best = Some((run.clone(), errors.clone()));
        }
        if errors.is_empty() || Instant::now() >= pass_deadline || retry.is_empty() {
            break;
        }
        // Frozen window crossings can only be split by the transactional
        // repair stage. Replaying the same immutable world cannot free them.
        if (window.is_some() && run.ids == base.ids)
            || (passes >= 3 && targets.len() == 1)
            || (!ablation.ablate_ul_proof
                && errors.iter().any(|(n, points)| {
                    nets[n]
                        .iter()
                        .any(|p| points.contains(&p.p) && feedback::sealed(&req, p, &all))
                })
                && errors.len() == 1)
        {
            break;
        }
        if strict && !improved {
            // A complete pitch cycle with no connectivity gain is a good
            // point to switch to the reserved shove and local rip-up search.
            // This bounds retry work only and provides no infeasibility evidence.
            stalled_strict += 1;
            if stalled_strict >= 6 {
                break;
            }
            // Do not compound a failed displacement. Reprice and retry
            // from the incumbent, keeping unrelated successful trees.
            let (winner, opens) = best.as_ref().unwrap();
            priority = opens.keys().copied().collect();
            retry = priority.iter().map(|n| n.to_string()).collect();
            retry.extend(rents.keys().cloned());
            previous = Some(winner.clone());
        } else {
            stalled_strict = 0;
            previous = Some(run);
        }
    }
    let (mut run, mut errors) = best.unwrap();
    run.deadline = deadline;
    run.world.congestion = ledger;
    run.world.seed_demand(&run.tracks, &run.vias);
    // Report the winning copper, not speculative vias from discarded passes.
    totals.plane_fanout_vias = run.metrics.plane_fanout_vias;
    totals.plane_islands_verified = run.metrics.plane_islands_verified;
    totals.plane_fanout_fallbacks = run.metrics.plane_fanout_fallbacks;
    run.metrics = totals;
    run.telemetry = telemetry;
    let mut failed_constraints = score.3;
    let mut shove_commits = 0;
    if !errors.is_empty()
        && !preserve_all
        && !ablation.ablate_continuous_shove
        && Instant::now() < deadline
    {
        shove_commits = shove::repair(&mut run, &errors, endpoints, &targets);
        if shove_commits > 0 {
            (errors, failed_constraints) = connectivity::disconnected(&mut run, false, endpoints);
        }
    }
    if !errors.is_empty()
        && !preserve_all
        && Instant::now() < deadline
        && ripup::repair_blocked_endpoints(&mut run, &errors, endpoints, &targets)
    {
        (errors, failed_constraints) = connectivity::disconnected(&mut run, false, endpoints);
    }
    if !errors.is_empty()
        && !preserve_all
        && !ablation.ablate_swap_chains
        && Instant::now() < deadline
        && swap::repair(&mut run, &errors, endpoints, &targets)
    {
        (errors, failed_constraints) = connectivity::disconnected(&mut run, false, endpoints);
    }
    if !errors.is_empty() && Instant::now() < deadline {
        let pitch = run.pitch;
        run.pitch = 0.1;
        let check = Instant::now();
        (errors, failed_constraints) = connectivity::disconnected(&mut run, true, endpoints);
        connectivity_ms += check.elapsed().as_secs_f64() * 1000.;
        run.pitch = pitch;
    }
    // The last negotiated pass may differ from the selected incumbent.
    // Recheck the winning copper after all feasibility repairs.
    let (vias_removed, length_saved) = if errors.is_empty()
        && failed_constraints == 0
        && !preserve_all
        && !ablation.ablate_phase2_tighten
        && window.is_none()
        && refs.is_empty()
        && deadline.saturating_duration_since(Instant::now()) >= Duration::from_millis(15)
        && run
            .world
            .price_conflicts(&run.tracks, &run.vias, &targets)
            .pairs
            .is_empty()
        && legal_incumbent(&run)
    {
        tighten::optimize(&mut run, &targets)
    } else {
        (0, 0.)
    };
    if !preserve_all && window.is_none() && refs.is_empty() {
        cleanup::optimize(&mut run, &targets);
    }
    if Instant::now() >= deadline {
        for &net in errors.keys() {
            if !run
                .failures
                .iter()
                .any(|f| f["net"] == net && f["code"] == "Deadline")
            {
                run.failure(net, FailureCode::Deadline);
            }
        }
    }
    if !arr(&req["resolved_rules"]["unverified_rules"]).is_empty() {
        for &net in errors.keys() {
            if !run.failures.iter().any(|f| f["net"] == net) {
                run.failure(net, FailureCode::UnknownRule);
            }
        }
    }
    for failure in &mut run.failures {
        if reachable.contains(s(&failure["net"])) {
            failure["u_path_found"] = json!(true);
        }
    }
    let routing_search_ms =
        started.elapsed().as_secs_f64() * 1000. - world_build_ms - connectivity_ms;
    run.metrics.s2_invocations = pathfinder::take_s2_invocations();
    run.telemetry.budget_escalations = pathfinder::take_budget_escalations();
    let mut feedback = feedback::make(
        &req,
        &all,
        &errors,
        &run.layers,
        Instant::now() >= deadline,
        endpoints,
        &run.failures,
        run.metrics,
        &run.telemetry,
    );
    feedback::detours(&mut feedback, &run, &all);
    feedback["force_pushes"] = if ablation.ablate_force_push || errors.is_empty() {
        json!([])
    } else {
        feedback::force_pushes(&run, &all, &errors, endpoints)
    };
    feedback["shove_commits"] = json!(shove_commits);
    feedback["swap_chain_commits"] = json!(run.telemetry.swap_chain_commits);
    feedback["density_anchors_injected"] = json!(base.world.density_anchors_injected());
    feedback["phase2_vias_removed"] = json!(vias_removed);
    feedback["phase2_length_saved_mm"] = json!(length_saved);
    let converged = errors.is_empty() && failed_constraints == 0;
    feedback["converged"] = json!(converged);
    // Only a reloaded and independently verified result can be promoted.
    feedback["solve_status"] = json!(if converged {
        SolveStatus::Unverified
    } else if Instant::now() >= deadline
        || run
            .failures
            .iter()
            .any(|f| f["solve_status"] == "budget_exhausted" && errors.contains_key(s(&f["net"])))
    {
        SolveStatus::BudgetExhausted
    } else {
        SolveStatus::CandidateTruncated
    });
    Ok(
        json!({"result":{"engine_name":"coopt-router-rs","tracks":run.tracks,"vias":run.vias,"metrics":{"overlap_pairs_peak":peak_conflicts,"u_paths":u_paths,"blocker_retries":blocker_retries,"shadow_enabled":(!ablation.ablate_shadow_price) as u8,"dp_budget_ms":dp_cap.as_secs_f64()*1000.,"dp_elapsed_ms":run.telemetry.dp_elapsed_ms,"rust_parse_ms":0.,"world_build_ms":world_build_ms,"routing_search_ms":routing_search_ms,"connectivity_ms":connectivity_ms,"elapsed_ms":started.elapsed().as_secs_f64()*1000.,"ripup_passes":passes-1,"grid_pitch_mm":run.pitch,"routed_nets":nets.len()-errors.len()}},"feedback":feedback}),
    )
}
