//! Paired A* on a centreline lattice. A state lies halfway between two
//! possible corners so both offset miters have room, even on successive turns.
use crate::{
    clearance::{Net, World},
    geometry::{segment_distance, Pad, Pt},
    pathfinder::Search,
    protocol::Rule,
    transaction::{ImmutableBase, ObjectKind, Rejection, Transaction},
    views::{pad_key, ElectricalConnectivityView, IntendedTopologyView},
};
use serde_json::{json, Value};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    time::{Duration, Instant},
};

const DIR: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
type Lanes = [[Pt; 3]; 2];
type Ports<'a> = [&'a Pad; 2];
const MIN_TRACK: f64 = 1e-4;

#[derive(Clone, Copy)]
enum Escape {
    Launch(usize),
    Arrival(usize),
    Direct,
}

fn delta(a: Pt, b: Pt) -> Pt {
    (b.0 - a.0, b.1 - a.1)
}

fn turn_ok(u: Pt, v: Pt, min_cos: f64) -> bool {
    u.0 * v.0 + u.1 * v.1 >= min_cos * u.0.hypot(u.1) * v.0.hypot(v.1)
}

impl Escape {
    fn accepts(self, path: [Pt; 3], min_cos: f64, gap: f64) -> bool {
        let [a, p, b] = path;
        let u = (dist(a, p) >= MIN_TRACK).then(|| delta(a, p));
        let v = (dist(p, b) >= MIN_TRACK).then(|| delta(p, b));
        if u.zip(v).is_some_and(|(x, y)| !turn_ok(x, y, min_cos)) {
            return false;
        }
        let (leg, h) = match self {
            Self::Launch(h) => (v.or(u), h),
            Self::Arrival(h) => (u.or(v), h),
            Self::Direct => return true,
        };
        let Some(leg) = leg else {
            return true;
        };
        // A short transverse leg between two corners is already too close
        // to the trunk at the tip. Try the other elbow before consuming
        // one of the bounded launch slots with a dead end.
        turn_ok(leg, dir(h), min_cos)
            && (leg.0.hypot(leg.1) + 1e-6 >= gap
                || turn_ok(leg, dir(h), 1. - 1e-12)
                || u.zip(v).is_none_or(|(x, y)| turn_ok(x, y, 1. - 1e-12)))
    }
}

// Keep the same coalesced geometry for search, final validation and emission.
// Extending a straight run must recheck its full length against older spans.
#[derive(Clone, Default)]
struct Lane(Vec<(i64, Pt, Pt)>);

impl Lane {
    fn push(&mut self, layer: i64, mut a: Pt, b: Pt, gap: f64) -> bool {
        if dist(a, b) < MIN_TRACK {
            return true;
        }
        let mut prior = self.0.len();
        if let Some(&(l, x, y)) = self.0.last() {
            if layer == l && dist(y, a) < MIN_TRACK {
                let (u, v) = (delta(x, y), delta(a, b));
                if !turn_ok(u, v, 91f64.to_radians().cos()) {
                    return false;
                }
                if turn_ok(u, v, 1. - 1e-12) && dist(y, a) < 1e-9 {
                    self.0.pop();
                    a = x;
                    prior = self.0.len();
                }
                prior = prior.saturating_sub(1);
            }
        }
        if self.0[..prior]
            .iter()
            .any(|&(l, x, y)| layer == l && segment_distance(x, y, a, b) + 1e-6 < gap)
        {
            return false;
        }
        self.0.push((layer, a, b));
        true
    }

    fn extend(&mut self, a: i64, b: i64, path: [Pt; 3], gap: f64) -> bool {
        self.push(a, path[0], path[1], gap)
            && self.push(a, path[1], path[2], gap)
            && (a == b || self.push(b, path[2], path[0], gap))
    }
}

// A single-ended grid search can bevel a corner with a one-cell diagonal.
// Enlarge that bevel along its incident lines, or replace the local dogleg
// with an octilinear shortcut. Keep layer changes and contact points fixed.
fn fit_join(
    path: &[crate::smooth::Vertex],
    gap: f64,
    legal: &impl Fn(i64, Pt, Pt) -> bool,
    remaining: &mut usize,
) -> Option<Lane> {
    if *remaining == 0 {
        return None;
    }
    *remaining -= 1;
    let mut lane = Lane::default();
    for (i, edge) in path.windows(2).enumerate() {
        let ((a, l), (b, k)) = (edge[0], edge[1]);
        if l != k || lane.push(l, a, b, gap) {
            continue;
        }
        for start in (i.saturating_sub(3)..i).rev() {
            if path[start..=i].iter().any(|v| v.1 != l) {
                break;
            }
            let u = path[start].0;
            let mut options = vec![];
            if i - start == 2 {
                let v = path[i - 1].0;
                let (x, y) = (delta(v, u), delta(a, b));
                let (r, s) = (dist(v, u), dist(a, b));
                if r > MIN_TRACK && s > MIN_TRACK && (x.0 * y.0 + x.1 * y.1).abs() < 1e-8 * r * s {
                    let t = (gap + 0.001 - dist(v, a)) / 2f64.sqrt();
                    if t > 0.
                        && t < r
                        && t < s
                        && turn_ok(delta(v, a), add(mul(y, 1. / s), mul(x, -1. / r)), 1. - 1e-9)
                    {
                        options.push(vec![add(v, mul(x, t / r)), add(a, mul(y, t / s))]);
                        options.push(vec![add(v, mul(x, -dist(v, a) / (r * 2f64.sqrt())))]);
                    }
                }
            }
            for p in crate::smooth::shortcuts(u, b) {
                options.push(if dist(u, p).min(dist(p, b)) < MIN_TRACK {
                    vec![]
                } else {
                    vec![p]
                });
            }
            for mid in options {
                let mut trial = path[..=start].to_vec();
                trial.extend(mid.iter().map(|&p| (p, l)));
                trial.extend_from_slice(&path[i + 1..]);
                if trial[start..=start + mid.len() + 1]
                    .windows(2)
                    .all(|e| legal(l, e[0].0, e[1].0))
                {
                    let mut prefix = Lane::default();
                    if !trial[..=start + mid.len() + 1]
                        .windows(2)
                        .all(|e| e[0].1 != e[1].1 || prefix.push(e[0].1, e[0].0, e[1].0, gap))
                    {
                        continue;
                    }
                    if let Some(ok) = fit_join(&trial, gap, legal, remaining) {
                        return Some(ok);
                    }
                }
            }
        }
        return None;
    }
    Some(lane)
}
#[derive(Clone, Copy, Hash, Eq, PartialEq, Ord, PartialOrd)]
struct State {
    x: i32,
    y: i32,
    layer: i64,
    h: usize,
    side: usize,
    vias: usize,
}

fn add(a: Pt, b: Pt) -> Pt {
    (a.0 + b.0, a.1 + b.1)
}
fn mul(a: Pt, k: f64) -> Pt {
    (a.0 * k, a.1 * k)
}
fn dist(a: Pt, b: Pt) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}
fn mid(p: Ports) -> Pt {
    mul(add(p[0].p, p[1].p), 0.5)
}
fn dir(h: usize) -> Pt {
    (DIR[h].0 as f64, DIR[h].1 as f64)
}
fn unit(h: usize) -> Pt {
    let v = dir(h);
    mul(v, 1. / v.0.hypot(v.1))
}
fn offset(h: usize, lane: usize, r: f64) -> Pt {
    let (x, y) = unit(h);
    mul((-y, x), if lane == 0 { r } else { -r })
}
fn common(p: Ports, l: i64) -> bool {
    p.iter().all(|a| a.layers.contains(&l))
}

#[derive(Default)]
pub(crate) struct RouteOutput {
    pub dp_backtrack_attempts: usize,
    pub dp_backtrack_commits: usize,
    pub tracks: Vec<Value>,
    pub vias: Vec<Value>,
    pub dp_diagnostics: Vec<Value>,
    pub dp_failures: Vec<Value>,
    pub skipped_ambiguous_pairs: Vec<[String; 2]>,
}

#[derive(Default)]
struct Stats {
    expanded: usize,
    paired_expanded: usize,
    rejected: std::collections::BTreeMap<&'static str, usize>,
    blockers: Vec<Value>,
    probes: [Vec<(Pt, Pt, i64)>; 2],
}
impl Stats {
    fn reject(&mut self, reason: &'static str) {
        *self.rejected.entry(reason).or_default() += 1;
    }
    fn sample(&mut self, layer: i64, paths: Lanes) {
        for (probes, path) in self.probes.iter_mut().zip(paths) {
            if probes.len() < 32 {
                probes.extend(path.windows(2).map(|edge| (edge[0], edge[1], layer)));
            }
        }
    }
}
struct Trace<'a> {
    pair_id: String,
    nets: [&'a str; 2],
    deadline: Instant,
    template: Option<usize>,
    rows: Vec<Value>,
}
impl Trace<'_> {
    fn record(
        &mut self,
        start: Instant,
        index: usize,
        kind: &str,
        launch: &[&Pad],
        before: [usize; 2],
        after: [usize; 2],
        stats: Stats,
        reason: Option<&str>,
    ) {
        let outcome = match reason {
            Some("already_complete" | "ambiguous_intent" | "via_limit_pre_exceeded") => "skipped",
            Some(_) => "failed",
            None => "partial_candidate",
        };
        let now = Instant::now();
        self.rows.push(json!({
            "pair_id": self.pair_id, "nets": self.nets, "template_id": self.template,
            "launch_pad_ids": launch.iter().map(|p| pad_key(p)).collect::<Vec<_>>(),
            "link_index": index, "link_kind": kind, "expanded_nodes": stats.expanded,
            "paired_expanded_nodes": stats.paired_expanded,
            "elapsed_ms": now.duration_since(start).as_secs_f64()*1000.,
            "deadline_remaining_ms": self.deadline.saturating_duration_since(now).as_secs_f64()*1000.,
            "via_budget_before": before, "via_budget_after": after,
            "rejected_transition_counts": stats.rejected, "top_blockers": stats.blockers,
            "failure_reason": reason, "topology_rejection_reason": reason.filter(|s| s.starts_with("topology_")),
            "outcome": outcome
        }));
    }
    fn finish(self, output: &mut RouteOutput, winner: Option<Vec<usize>>, complete: bool) {
        for (index, mut row) in self.rows.into_iter().enumerate() {
            if winner.as_ref().is_some_and(|rows| rows.contains(&index))
                && row["failure_reason"].is_null()
            {
                row["outcome"] = json!("committed");
            }
            let reason = s(&row["failure_reason"]);
            if !complete && !reason.is_empty() && reason != "already_complete" {
                let status = match reason {
                    "node_limit" | "deadline" => "budget_exhausted",
                    "ambiguous_intent" | "transaction_validation_rejected" => "unverified",
                    _ => "candidate_truncated",
                };
                for net in self.nets {
                    let mut failure = row.clone();
                    failure["net"] = json!(net);
                    failure["code"] = json!("DiffPairFailure");
                    failure["solve_status"] = json!(status);
                    output.dp_failures.push(failure);
                }
            }
            output.dp_diagnostics.push(row);
        }
    }
}

struct Pair<'a> {
    nets: [&'a str; 2],
    bound: [Net<'a>; 2],
    width: f64,
    clearance: f64,
    radius: f64,
    step: f64,
    diameter: f64,
    drill: f64,
    layers: Vec<i64>,
}

struct PartialRoute {
    rows: Vec<usize>,
    added: Vec<crate::transaction::PhysicalObject>,
    world: World,
    remaining: [usize; 2],
    length: f64,
    blocked: usize,
}

const PITCH: f64 = 1.75;
type Cell = (i32, i32);
fn cell(p: Pt) -> Cell {
    ((p.0 / PITCH).round() as i32, (p.1 / PITCH).round() as i32)
}

impl Pair<'_> {
    // Optimistic projection across layers. Even obstructed edges are
    // traversable here: only the fine search decides legality.
    fn corridor(
        &self,
        w: &World,
        src: Pt,
        dst: Pt,
        future: &[Ports],
        deadline: Instant,
    ) -> std::collections::HashSet<Cell> {
        let point = |(x, y): Cell| (x as f64 * PITCH, y as f64 * PITCH);
        let start = cell(src);
        let goal = cell(dst);
        let mut queue = BinaryHeap::from([Reverse((0, 0, start))]);
        let mut best = HashMap::from([(start, 0)]);
        let mut prev = HashMap::new();
        let mut path = std::collections::HashSet::new();
        let width = self.width + 2. * self.radius;
        while let Some(Reverse((_, g, u))) = queue.pop() {
            if g != best[&u] {
                continue;
            }
            if u == goal {
                let mut at = u;
                path.insert(at);
                while let Some(&a) = prev.get(&at) {
                    path.insert(a);
                    at = a;
                }
                break;
            }
            if best.len() > 512 || Instant::now() >= deadline {
                break;
            }
            for (x, y) in DIR {
                let v = (u.0 + x, u.1 + y);
                let mut cost = g + if x * y == 0 { 10 } else { 14 };
                if best.get(&v).is_some_and(|&c| c <= cost) {
                    continue;
                }
                let (a, b) = (point(u), point(v));
                if u != start
                    && v != goal
                    && !self.layers.iter().any(|&l| {
                        self.bound
                            .iter()
                            .all(|&n| w.validate_track(n, l, a, b, width))
                    })
                {
                    cost += 30;
                }
                if future.iter().any(|&p| dist(b, mid(p)) < PITCH) {
                    cost += 16;
                }
                if best.get(&v).is_some_and(|&c| c <= cost) {
                    continue;
                }
                prev.insert(v, u);
                best.insert(v, cost);
                queue.push(Reverse((
                    cost + (dist(b, dst) * 10. / PITCH) as i32,
                    cost,
                    v,
                )));
            }
        }
        path
    }
}
impl Pair<'_> {
    fn center(&self, s: State) -> Pt {
        (s.x as f64 * self.step, s.y as f64 * self.step)
    }
    fn tips(&self, s: State, r: f64) -> [Pt; 2] {
        [0, 1].map(|i| add(self.center(s), offset(s.h, s.side ^ i, r)))
    }
    // Intersection of the two offset lines is displaced along the angle
    // bisector by r / cos(turn / 2). All three pieces stay octilinear.
    fn template(&self, h: usize, k: usize) -> Lanes {
        let a = unit(h);
        let b = unit(k);
        let corner = mul(dir(h), self.step);
        let end = add(corner, mul(dir(k), self.step));
        [0, 1].map(|i| {
            let u = offset(h, i, self.radius);
            let v = offset(k, i, self.radius);
            [
                u,
                add(corner, mul(add(u, v), 1. / (1. + a.0 * b.0 + a.1 * b.1))),
                add(end, v),
            ]
        })
    }
    fn clear(&self, w: &World, l: i64, lanes: Lanes) -> bool {
        lanes.iter().enumerate().all(|(i, path)| {
            path.windows(2).all(|e| {
                dist(e[0], e[1]) < 1e-9
                    || w.validate_track(self.bound[i], l, e[0], e[1], self.width)
            })
        })
    }
    // Try diagonal-first and axial-first approaches independently, then
    // reject their combination if the stubs cross or lose mutual clearance.
    fn escape(&self, w: &World, l: i64, a: [Pt; 2], b: [Pt; 2], kind: Escape) -> Option<Lanes> {
        let choices = [0, 1].map(|i| {
            let (dx, dy) = (b[i].0 - a[i].0, b[i].1 - a[i].1);
            let d = dx.abs().min(dy.abs());
            let v = (d * dx.signum(), d * dy.signum());
            [add(a[i], v), add(b[i], mul(v, -1.))]
        });
        // Limit the change in heading to 46 degrees (134 interior) first.
        // Only relax to 91 degrees after trying all four smooth combinations.
        for max_turn in [46f64, 91.] {
            for p in choices[0] {
                for n in choices[1] {
                    let lanes = [[a[0], p, b[0]], [a[1], n, b[1]]];
                    if !lanes.iter().all(|&path| {
                        kind.accepts(
                            path,
                            max_turn.to_radians().cos(),
                            self.width + self.clearance,
                        )
                    }) {
                        continue;
                    }
                    if lanes[0].windows(2).all(|u| {
                        lanes[1].windows(2).all(|v| {
                            segment_distance(u[0], u[1], v[0], v[1]) + 1e-9
                                >= self.width + self.clearance
                        })
                    }) && self.clear(w, l, lanes)
                    {
                        return Some(lanes);
                    }
                }
            }
        }
        None
    }
    fn transition(&self, w: &World, s: State, l: i64) -> Option<Lanes> {
        let radius = ((self.diameter + self.clearance) * 0.5)
            .max((self.width + self.diameter) * 0.5 + self.clearance - self.radius)
            + 0.001;
        let vias = self.tips(s, radius);
        let tips = self.tips(s, self.radius);
        let paths = [0, 1].map(|i| [tips[i], tips[i], vias[i]]);
        ([0, 1]
            .into_iter()
            .all(|i| w.validate_via(self.bound[i], vias[i], self.diameter, self.drill))
            && w.separated(vias[0], vias[1], self.drill, false)
            && self.clear(w, s.layer, paths)
            && self.clear(w, l, paths))
        .then_some(paths)
    }

    fn search(
        &self,
        w: &World,
        start: Ports,
        end: Ports,
        budget: usize,
        deadline: Instant,
        stats: &mut Stats,
        future: &[Ports],
        avoid: &[Vec<Move>],
    ) -> Result<Vec<Move>, &'static str> {
        if Instant::now() >= deadline {
            return Err("deadline");
        }
        if !self.layers.iter().any(|&l| common(start, l)) {
            return Err("no_legal_launch");
        }
        if !self.layers.iter().any(|&l| common(end, l)) {
            return Err("no_legal_arrival");
        }
        let src = mid(start);
        let dst = mid(end);
        // The two pad centres can straddle an obstacle. Allow a fan-out
        // proportional to their separation, including lateral arrivals.
        let arrival_radius = 1.5 + (dist(end[0].p, end[1].p) * 0.5 - self.radius).max(0.);
        if budget == 0
            && !self
                .layers
                .iter()
                .any(|&l| common(start, l) && common(end, l))
        {
            stats.reject("via_budget");
            return Err("via_budget_exhausted");
        }
        let corridor = self.corridor(w, src, dst, future, deadline);
        let prices = w
            .congestion
            .as_ref()
            .map(|map| self.nets.map(|net| map.prepare_net(net)));
        let rent = |p, l| {
            prices.as_ref().map_or(0., |pair| {
                pair.iter()
                    .map(|price| price.penalty_fast(p, l))
                    .fold(0., f64::max)
            })
        };
        let bias = |p: Pt, l: i64| {
            let mut factor = if corridor.is_empty() || corridor.contains(&cell(p)) {
                1.
            } else {
                1.15
            };
            if future
                .iter()
                .any(|&ports| common(ports, l) && dist(p, mid(ports)) < PITCH)
            {
                factor *= 1.35;
            }
            // Repel only the middle span. Endpoints often have just one
            // legal breakout, which must remain available to every branch.
            if !avoid.is_empty() && dist(p, src).min(dist(p, dst)) > self.step * 4. {
                for path in avoid {
                    if path.iter().any(|m| {
                        m.0 == l && {
                            let center = |i: usize| mul(add(m.2[0][i], m.2[1][i]), 0.5);
                            segment_distance(p, p, center(0), center(2)) < PITCH * 0.75
                        }
                    }) {
                        factor += 4.;
                    }
                }
            }
            factor * (1. + rent(p, Some(l)))
        };
        let templates: [[_; 3]; 8] =
            std::array::from_fn(|h| [0, 1, 7].map(|d| self.template(h, (h + d) % 8)));
        let mut queue = BinaryHeap::new();
        let mut best = HashMap::new();
        let mut nodes = Vec::<Node>::new();
        let visit = |s: State,
                     g: f64,
                     parent: Option<usize>,
                     lanes: Lanes,
                     queue: &mut BinaryHeap<_>,
                     best: &mut HashMap<State, f64>,
                     nodes: &mut Vec<Node>,
                     stats: &mut Stats| {
            if best.get(&s).is_some_and(|&v| v <= g + 1e-8) {
                return;
            }
            // Do not let a cheaper invalid prefix close a state needed by
            // a legal path, particularly on successive inside miters.
            let mut spans = parent.map(|p| nodes[p].spans.clone()).unwrap_or_default();
            let layer = parent.map_or(s.layer, |p| nodes[p].s.layer);
            if ![0, 1]
                .into_iter()
                .all(|i| spans[i].extend(layer, s.layer, lanes[i], self.width + self.clearance))
            {
                stats.reject("self_clearance");
                return;
            }
            best.insert(s, g);
            let estimate =
                dist(self.center(s), dst) * 1.35 + if common(end, s.layer) { 0. } else { 4. };
            queue.push(Reverse((((g + estimate) * 10000.) as i64, nodes.len())));
            nodes.push(Node {
                s,
                g,
                parent,
                lanes,
                spans,
            });
        };
        let gx = (src.0 / self.step).round() as i32;
        let gy = (src.1 / self.step).round() as i32;
        for &layer in &self.layers {
            if !common(start, layer) {
                continue;
            }
            for (h, &(dx, dy)) in DIR.iter().enumerate() {
                for side in 0..2 {
                    let mut count = 0;
                    'rings: for r in 1i32..=10 {
                        for i in -r..=r {
                            for j in -r..=r {
                                if i.abs().max(j.abs()) != r || i * dx + j * dy <= 0 {
                                    continue;
                                }
                                let s = State {
                                    x: gx + i,
                                    y: gy + j,
                                    layer,
                                    h,
                                    side,
                                    vias: 0,
                                };
                                let tips = self.tips(s, self.radius);
                                if let Some(paths) = self.escape(
                                    w,
                                    layer,
                                    start.map(|p| p.p),
                                    tips,
                                    Escape::Launch(h),
                                ) {
                                    visit(
                                        s,
                                        (dist(start[0].p, tips[0]) + dist(start[1].p, tips[1]))
                                            * 0.5
                                            * bias(self.center(s), layer),
                                        None,
                                        paths,
                                        &mut queue,
                                        &mut best,
                                        &mut nodes,
                                        stats,
                                    );
                                    count += 1;
                                    if count == 8 {
                                        break 'rings;
                                    }
                                } else {
                                    stats.reject("launch");
                                    stats.sample(
                                        layer,
                                        [0, 1].map(|i| [start[i].p, start[i].p, tips[i]]),
                                    );
                                }
                            }
                        }
                    }
                    if Instant::now() >= deadline {
                        return Err("deadline");
                    }
                }
            }
        }
        if queue.is_empty() {
            return Err("no_legal_launch");
        }
        stats.probes = Default::default();
        while let Some(Reverse((_, idx))) = queue.pop() {
            let Node { s, g, .. } = nodes[idx];
            if g > best[&s] {
                continue;
            }
            if stats.expanded >= 20000 {
                return Err("node_limit");
            }
            if stats.expanded % 64 == 0 && Instant::now() >= deadline {
                return Err("deadline");
            }
            stats.expanded += 1;
            stats.paired_expanded += 1;
            let c = self.center(s);
            let (dx, dy) = (dst.0 - c.0, dst.1 - c.1);
            if common(end, s.layer)
                && dist(c, dst) < arrival_radius
                && dx * dir(s.h).0 + dy * dir(s.h).1 >= -1e-9
            {
                if let Some(paths) = self.escape(
                    w,
                    s.layer,
                    self.tips(s, self.radius),
                    end.map(|p| p.p),
                    Escape::Arrival(s.h),
                ) {
                    let mut moves = vec![Move(s.layer, s.layer, paths)];
                    let mut link = Some(idx);
                    while let Some(j) = link {
                        let n = &nodes[j];
                        link = n.parent;
                        moves.push(Move(
                            link.map_or(n.s.layer, |k| nodes[k].s.layer),
                            n.s.layer,
                            n.lanes,
                        ));
                    }
                    moves.reverse();
                    if self.separated(&moves, w) {
                        return Ok(moves);
                    }
                    stats.reject("self_clearance");
                } else {
                    stats.reject("arrival");
                    let tips = self.tips(s, self.radius);
                    stats.sample(s.layer, [0, 1].map(|i| [tips[i], end[i].p, end[i].p]));
                }
            }
            for (turn, delta) in [0, 1, 7].into_iter().enumerate() {
                let h = (s.h + delta) % 8;
                let next = State {
                    x: s.x + DIR[s.h].0 + DIR[h].0,
                    y: s.y + DIR[s.h].1 + DIR[h].1,
                    h,
                    ..s
                };
                let mult = self
                    .bound
                    .map(|n| w.cost(n, s.layer, c, self.center(next), self.width));
                let cost = g
                    + dist(c, self.center(next))
                        * mult[0].max(mult[1])
                        * bias(self.center(next), s.layer)
                    + if turn == 0 { 0. } else { 0.09 };
                if best.get(&next).is_some_and(|&v| v <= cost + 1e-8) {
                    continue;
                }
                let shape = templates[s.h][turn];
                let paths = [0, 1].map(|i| shape[i ^ s.side].map(|p| add(c, p)));
                if self.clear(w, s.layer, paths) {
                    visit(
                        next,
                        cost,
                        Some(idx),
                        paths,
                        &mut queue,
                        &mut best,
                        &mut nodes,
                        stats,
                    )
                } else {
                    stats.reject("track_clearance");
                    stats.sample(s.layer, paths);
                }
            }
            if s.vias < budget {
                for &layer in &self.layers {
                    if layer == s.layer {
                        continue;
                    }
                    if let Some(paths) = self.transition(w, s, layer) {
                        visit(
                            State {
                                layer,
                                vias: s.vias + 1,
                                ..s
                            },
                            g + 4. * (1. + rent(c, None)),
                            Some(idx),
                            paths,
                            &mut queue,
                            &mut best,
                            &mut nodes,
                            stats,
                        );
                    } else {
                        stats.reject("via_clearance");
                    }
                }
            } else if self.layers.len() > 1 {
                stats.reject("via_budget");
            }
        }
        Err(
            if stats.rejected.contains_key("via_budget") && !stats.rejected.contains_key("arrival")
            {
                "via_budget_exhausted"
            } else {
                "no_legal_arrival"
            },
        )
    }

    // Locally valid sweeps may meet an earlier bend or a via. Check all
    // opposing spans, including paired vias on every traversed layer.
    fn separated(&self, moves: &[Move], world: &World) -> bool {
        if ![0, 1].into_iter().all(|i| self.lane(moves, i).is_some()) {
            return false;
        }
        let mut holes = vec![];
        for Move(a, b, paths) in moves {
            if a == b {
                continue;
            }
            for (lane, path) in paths.iter().enumerate() {
                if holes
                    .iter()
                    .any(|&(i, q)| !world.separated(path[2], q, self.drill, i == lane))
                {
                    return false;
                }
                holes.push((lane, path[2]));
            }
        }
        let spans = [0, 1].map(|i| {
            let mut result = Vec::new();
            for Move(a, b, paths) in moves {
                for edge in paths[i].windows(2) {
                    result.push((*a, edge[0], edge[1], self.width));
                    if a != b {
                        result.push((*b, edge[0], edge[1], self.width))
                    }
                }
                if a != b {
                    result.push((0, paths[i][2], paths[i][2], self.diameter))
                }
            }
            result
        });
        spans[0].iter().all(|&(l, a, b, w)| {
            spans[1].iter().all(|&(k, c, d, v)| {
                let mut gap = (w + v) * 0.5 + self.clearance;
                if l == 0 {
                    gap = gap.max((self.drill + v) * 0.5 + world.hole_copper());
                }
                if k == 0 {
                    gap = gap.max((self.drill + w) * 0.5 + world.hole_copper());
                }
                (l != 0 && k != 0 && l != k) || segment_distance(a, b, c, d) + 1e-8 >= gap
            })
        })
    }
    fn lane(&self, moves: &[Move], i: usize) -> Option<Lane> {
        let mut lane = Lane::default();
        for Move(a, b, paths) in moves {
            if !lane.extend(*a, *b, paths[i], self.width + self.clearance) {
                return None;
            }
        }
        Some(lane)
    }
}
struct Node {
    s: State,
    g: f64,
    parent: Option<usize>,
    lanes: Lanes,
    spans: [Lane; 2],
}
#[derive(PartialEq)]
struct Move(i64, i64, Lanes);

use crate::protocol::{arr as list, matches, rule, s};

pub(crate) fn chain<'a>(
    req: &Value,
    pair: &Value,
    pads: &'a [Pad],
    nets: [&str; 2],
) -> Vec<Ports<'a>> {
    let eligible = |p: &&Pad| {
        let refs = list(&req["target_endpoints"]);
        !refs.iter().any(|r| r["net"] == p.net) || refs.iter().any(|r| matches(p, r))
    };
    let stages = list(&pair["stages"]);
    let flow = list(&pair["flow_chain"]);
    let mut ids: Vec<&str> = stages.iter().map(|v| s(&v["comp_id"])).collect();
    if ids.is_empty() {
        for label in flow {
            let Some(c) = list(&req["board"]["components"])
                .iter()
                .find(|c| c["id"] == *label || c["designator"] == *label)
            else {
                return vec![];
            };
            ids.push(s(&c["id"]));
        }
    }
    if ids.is_empty() {
        for r in list(&pair["endpoint_refs"]) {
            let id = s(&r["comp_id"]);
            if !ids.contains(&id) {
                ids.push(id)
            }
        }
    }
    if ids.is_empty() {
        let [p, mut n] = nets.map(|net| {
            pads.iter()
                .filter(eligible)
                .filter(|a| a.net == net)
                .collect::<Vec<_>>()
        });
        if p.len() != 2 || n.len() != 2 {
            return vec![];
        }
        if dist(p[0].p, n[0].p) + dist(p[1].p, n[1].p) > dist(p[0].p, n[1].p) + dist(p[1].p, n[0].p)
        {
            n.reverse()
        }
        return vec![[p[0], n[0]], [p[1], n[1]]];
    }
    let mut ports = Vec::new();
    for (j, id) in ids.iter().enumerate() {
        let refs = stages.get(j).map_or(list(&pair["endpoint_refs"]), |st| {
            list(&st["endpoint_refs"])
        });
        for direction in ["in", "out"] {
            if (direction == "in" && j == 0) || (direction == "out" && j + 1 == ids.len()) {
                continue;
            }
            let [Some(p), Some(n)] = [0, 1].map(|i| {
                let role = format!("diff_{}_{direction}", ["pos", "neg"][i]);
                let endpoint = refs
                    .iter()
                    .find(|r| r["comp_id"] == *id && r["role"] == role);
                let mut candidates = pads.iter().filter(eligible).filter(|p| {
                    p.comp == *id && p.net == nets[i] && endpoint.is_none_or(|v| matches(p, v))
                });
                let pad = candidates.next()?;
                candidates.next().is_none().then_some(pad)
            }) else {
                return vec![];
            };
            ports.push([p, n]);
        }
    }
    ports
}

fn stage(tx: &mut Transaction, world: &mut World, kind: ObjectKind, data: Value) -> bool {
    if tx.stage_add(kind, data).is_err() {
        return false;
    }
    let staged = &tx.delta().added.last().unwrap().data;
    if kind == ObjectKind::Via {
        world.add_via(staged);
    } else {
        world.add_track(staged);
    }
    true
}

fn emit(pair: &Pair, moves: &[Move], world: &mut World, tx: &mut Transaction) -> bool {
    for (i, net) in pair.nets.iter().enumerate() {
        let Some(lines) = pair.lane(moves, i) else {
            return false;
        };
        for Move(a, b, paths) in moves {
            if a != b {
                let p = paths[i][2];
                let via = json!({"net":net,"x_mm":p.0,"y_mm":p.1,"drill_mm":pair.drill,"diameter_mm":pair.diameter});
                if !stage(tx, world, ObjectKind::Via, via) {
                    return false;
                }
            }
        }
        for (l, a, b) in lines.0 {
            let t = json!({"net":net,"layer_id":l,"start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1,"width_mm":pair.width});
            if !stage(tx, world, ObjectKind::Track, t) {
                return false;
            }
        }
    }
    true
}

// The declaration determines which redundant lands may join each stage.
// Never infer a branch from the net name or from proximity alone.
struct TopologyIntent<'a> {
    spec: &'a Value,
    ports: Vec<Ports<'a>>,
    extras: Vec<(usize, usize, &'a Pad)>,
}

struct Template<'a> {
    ports: Vec<Ports<'a>>,
    first: usize,
    planar_first: bool,
    extras_first: bool,
    split_breakout: bool,
}

impl<'a> TopologyIntent<'a> {
    fn resolve(
        req: &Value,
        spec: &'a Value,
        pads: &'a [Pad],
        ports: Vec<Ports<'a>>,
    ) -> Option<Self> {
        let mut extras: Vec<(usize, usize, &Pad)> = vec![];
        let refs = list(&spec["endpoint_refs"]).iter().chain(
            list(&spec["stages"])
                .iter()
                .flat_map(|stage| list(&stage["endpoint_refs"])),
        );
        for r in refs {
            let mut candidates = pads.iter().filter(|p| matches(p, r));
            let p = candidates.next()?;
            if candidates.next().is_some() {
                return None;
            }
            if ports.iter().flatten().any(|q| std::ptr::eq(p, *q))
                || extras.iter().any(|&(_, _, q)| std::ptr::eq(p, q))
            {
                continue;
            }
            let lane = ports[0].iter().position(|q| q.net == p.net)?;
            let port = ports
                .iter()
                .enumerate()
                .filter(|(_, pair)| pair[lane].comp == p.comp)
                .min_by(|(_, a), (_, b)| dist(a[lane].p, p.p).total_cmp(&dist(b[lane].p, p.p)))?
                .0;
            if list(&req["contract"]["net_classes"]).iter().any(|c| {
                c["independent_branches"] == true && list(&c["nets"]).iter().any(|n| *n == p.net)
            }) || list(&req["topology"]["branches"])
                .iter()
                .any(|b| b["net"] == p.net && b["independent"] == true)
            {
                return None;
            }
            extras.push((port, lane, p));
        }
        extras.sort_by_key(|&(port, lane, p)| (port, lane, pad_key(p)));
        Some(Self {
            spec,
            ports,
            extras,
        })
    }

    fn templates(&self) -> Vec<Template<'a>> {
        let mut result = Vec::new();
        // Swapping the breakout land never changes the required typed ports.
        for mask in [0, 1, 2, 3] {
            let mut ports = self.ports.clone();
            let mut changed = 0;
            for &(j, lane, p) in &self.extras {
                let bit = 1 << lane;
                if mask & bit != 0 && changed & bit == 0 && (j == 0 || j + 1 == ports.len()) {
                    ports[j][lane] = p;
                    changed |= bit;
                }
            }
            if changed != mask {
                continue;
            }
            for first in 0..=usize::from(!self.extras.is_empty()) {
                result.push(Template {
                    ports: ports.clone(),
                    first,
                    planar_first: mask == 0,
                    extras_first: false,
                    split_breakout: false,
                });
            }
        }
        if !self.extras.is_empty() {
            // Interleaved redundant lands can be trapped by an otherwise
            // valid launch. Reserve their local connections before the trunk.
            for first in 0..2 {
                result.insert(
                    1 + first,
                    Template {
                        ports: self.ports.clone(),
                        first,
                        planar_first: false,
                        extras_first: true,
                        split_breakout: false,
                    },
                );
            }
            result.push(Template {
                ports: self.ports.clone(),
                first: 0,
                planar_first: false,
                extras_first: false,
                split_breakout: false,
            });
        }
        // Interleaved lands can force a split breakout. Reserve short
        // through-stage bridges before either lane can cross their exits.
        if self.ports.len() > 2 && !self.extras.is_empty() {
            for first in 0..2 {
                result.insert(
                    0,
                    Template {
                        ports: self.ports.clone(),
                        first,
                        planar_first: false,
                        extras_first: true,
                        split_breakout: true,
                    },
                );
            }
            // Reserve redundant lands first, but keep the paired lattice
            // available for every trunk. Prefer a planar local breakout to
            // one-sided vias if a rigid launch is boxed in.
            for first in 0..2 {
                result.insert(
                    0,
                    Template {
                        ports: self.ports.clone(),
                        first,
                        planar_first: true,
                        extras_first: true,
                        split_breakout: true,
                    },
                );
            }
        }
        result
    }

    fn complete(&self, view: &ElectricalConnectivityView) -> bool {
        self.missing_extras(view) == Ok(0)
    }

    // Only declared redundant lands may be missing. Always check the
    // original stage ports, even when a template used another breakout.
    fn missing_extras(&self, view: &ElectricalConnectivityView) -> Result<usize, &'static str> {
        let roots = view.terminals();
        for lane in 0..2 {
            let root = roots
                .get(&pad_key(self.ports[0][lane]))
                .ok_or("topology_order_rejected")?;
            if self
                .ports
                .iter()
                .map(|p| p[lane])
                .any(|p| roots.get(&pad_key(p)) != Some(root))
            {
                return Err("topology_order_rejected");
            }
            if list(&self.spec["stages"]).is_empty() {
                // Legacy untyped two-terminal requests still require a real
                // path. Group adjacent in/out lands into one physical stage.
                let mut groups = vec![vec![pad_key(self.ports[0][lane])]];
                for (j, ports) in self.ports.iter().enumerate().skip(1) {
                    if j % 2 == 1 {
                        groups.push(vec![]);
                    }
                    groups.last_mut().unwrap().push(pad_key(ports[lane]));
                }
                let result = IntendedTopologyView::new(view, &groups);
                check_topology(result)?;
            }
        }
        let missing = self
            .extras
            .iter()
            .filter(|&&(j, lane, p)| {
                roots.get(&pad_key(p)) != roots.get(&pad_key(self.ports[j][lane]))
            })
            .count();
        if missing == 0 && list(&self.spec["stages"]).is_empty() {
            return Ok(0);
        }
        let result = IntendedTopologyView::check(view, self.spec);
        check_topology(result)?;
        Ok(missing)
    }
}
fn check_topology(view: IntendedTopologyView) -> Result<(), &'static str> {
    if !view.polarity_crossings.is_empty() {
        Err("topology_polarity_rejected")
    } else if !view.bypass_violations.is_empty() {
        Err("topology_bypass_rejected")
    } else if !view.order_violations.is_empty() {
        Err("topology_order_rejected")
    } else {
        Ok(())
    }
}

impl Pair<'_> {
    fn connect(
        &self,
        tx: &mut Transaction,
        w: &mut World,
        before: &ElectricalConnectivityView,
        j: usize,
        avoid: &mut Vec<Vec<Move>>,
        candidate: &Template,
        trace: &mut Trace,
        remaining: &mut [usize; 2],
        deadline: Instant,
    ) -> bool {
        let roots = before.terminals();
        {
            let link = &candidate.ports[j..];
            let now = Instant::now();
            let (start, end) = (link[0], link[1]);
            let prior = *remaining;
            let mut stats = Stats::default();
            let result = (|| {
                if now >= deadline {
                    return Err("deadline");
                }
                let connected =
                    [0, 1].map(|lane| roots[&pad_key(start[lane])] == roots[&pad_key(end[lane])]);
                if connected.iter().any(|&c| c) {
                    // A retained or locked lane must not be routed twice.
                    for i in 0..2 {
                        if !connected[i]
                            && !self.join(
                                tx,
                                w,
                                before,
                                start[i],
                                end[i],
                                i,
                                &mut remaining[i],
                                false,
                                deadline,
                                &mut stats,
                            )
                        {
                            return Err("no_legal_arrival");
                        }
                    }
                    return Ok(());
                }
                let direct = if j % 2 == 1 && avoid.is_empty() {
                    self.layers
                        .iter()
                        .copied()
                        .filter(|&l| common(start, l) && common(end, l))
                        .find_map(|l| {
                            self.escape(w, l, start.map(|p| p.p), end.map(|p| p.p), Escape::Direct)
                                .map(|paths| vec![Move(l, l, paths)])
                        })
                } else {
                    None
                };
                let budget = remaining[0].min(remaining[1]);
                let path = match direct {
                    Some(path) => path,
                    None => match if candidate.split_breakout && !candidate.planar_first {
                        Err("no_legal_launch")
                    } else {
                        self.search(
                            w,
                            start,
                            end,
                            budget,
                            if candidate.split_breakout {
                                deadline.min(Instant::now() + Duration::from_millis(180))
                            } else {
                                deadline
                            },
                            &mut stats,
                            &candidate.ports[j + 2..],
                            avoid,
                        )
                    } {
                        Ok(path) => path,
                        Err(reason) => {
                            // A rigid paired heading can be impossible at a
                            // wide fanout. Try each lane order between these
                            // same two ports, still inside the outer topology
                            // audit and atomic pair transaction.
                            if avoid.is_empty() && candidate.ports.len() > 2 {
                                for first in [candidate.first, 1 - candidate.first] {
                                    if Instant::now() >= deadline {
                                        break;
                                    }
                                    let mut trial = w.clone();
                                    let mut budget = prior;
                                    let ok = tx
                                        .try_bundle(|tx| {
                                            for i in [first, 1 - first] {
                                                if !self.join(
                                                    tx,
                                                    &mut trial,
                                                    before,
                                                    start[i],
                                                    end[i],
                                                    i,
                                                    &mut budget[i],
                                                    candidate.planar_first,
                                                    deadline,
                                                    &mut stats,
                                                ) {
                                                    return Err(Rejection::InvalidObject);
                                                }
                                            }
                                            Ok(())
                                        })
                                        .is_ok();
                                    if ok {
                                        *remaining = budget;
                                        *w = trial;
                                        return Ok(());
                                    }
                                }
                            }
                            return Err(reason);
                        }
                    },
                };
                let used = path.iter().filter(|m| m.0 != m.1).count();
                for count in remaining.iter_mut() {
                    *count -= used;
                }
                let staged = emit(self, &path, w, tx);
                avoid.push(path);
                staged
                    .then_some(())
                    .ok_or("transaction_validation_rejected")
            })();
            let middle = j % 2 == 1;
            if result.is_err() {
                for (i, probes) in std::mem::take(&mut stats.probes).into_iter().enumerate() {
                    if probes.is_empty() {
                        continue;
                    }
                    let search = Search {
                        world: w,
                        net: self.nets[i],
                        rule: Rule {
                            width: self.width,
                            ..Default::default()
                        },
                        layers: &self.layers,
                        pitch: self.step,
                        deadline,
                        prices: &[],
                        hint: None,
                        via_limit: prior[i],
                    };
                    stats
                        .blockers
                        .extend(search.blockers(probes).into_iter().map(|b| json!(b)));
                }
            }
            let reason = result.err().map(|cause| {
                if middle
                    && !matches!(
                        cause,
                        "deadline" | "node_limit" | "transaction_validation_rejected"
                    )
                {
                    stats.reject(cause);
                    "intermediate_bridge_failure"
                } else {
                    cause
                }
            });
            trace.record(
                now,
                j,
                if middle { "middle_bridge" } else { "paired" },
                &start,
                prior,
                *remaining,
                stats,
                reason,
            );
            if reason.is_some() {
                return false;
            }
        }
        true
    }

    fn beam(
        &self,
        base: &mut ImmutableBase,
        w: &World,
        before: &ElectricalConnectivityView,
        candidate: &Template,
        trace: &mut Trace,
        available: [usize; 2],
        deadline: Instant,
    ) -> Vec<PartialRoute> {
        let mut beam = vec![PartialRoute {
            rows: vec![],
            added: vec![],
            world: w.clone(),
            remaining: available,
            length: 0.,
            blocked: 0,
        }];
        for j in 0..candidate.ports.len() - 1 {
            let mut next = vec![];
            for state in beam {
                let mut paths = Vec::new();
                for _ in 0..if j + 2 == candidate.ports.len() { 1 } else { 3 } {
                    if Instant::now() >= deadline {
                        break;
                    }
                    let mut tx = base.begin();
                    if state
                        .added
                        .iter()
                        .any(|item| tx.stage_add(item.kind, item.data.clone()).is_err())
                    {
                        break;
                    }
                    let mut trial = state.world.clone();
                    let mut remaining = state.remaining;
                    if !self.connect(
                        &mut tx,
                        &mut trial,
                        before,
                        j,
                        &mut paths,
                        candidate,
                        trace,
                        &mut remaining,
                        deadline,
                    ) {
                        break;
                    }
                    if let Some(last) = paths.last() {
                        if paths[..paths.len() - 1].contains(last) {
                            continue;
                        }
                    }
                    let added = tx.delta().added.clone();
                    let length = state.length
                        + added[state.added.len()..]
                            .iter()
                            .filter(|o| o.kind == ObjectKind::Track)
                            .map(|o| {
                                let points = crate::geometry::track_points(&o.data);
                                dist(points[0], points[1])
                            })
                            .sum::<f64>();
                    let blocked = candidate.ports[j + 1..]
                        .iter()
                        .flatten()
                        .filter(|pad| {
                            !crate::terminal(
                                pad,
                                &trial,
                                Rule {
                                    width: self.width,
                                    ..Default::default()
                                },
                            )
                            .into_iter()
                            .any(|(p, l)| {
                                self.layers.contains(&l)
                                    && DIR.iter().any(|&(x, y)| {
                                        trial.validate_track(
                                            trial.bind(&pad.net),
                                            l,
                                            p,
                                            add(p, mul((x as f64, y as f64), 2. * self.step)),
                                            self.width,
                                        )
                                    })
                            })
                        })
                        .count();
                    let mut rows = state.rows.clone();
                    rows.push(trace.rows.len() - 1);
                    next.push(PartialRoute {
                        rows,
                        added,
                        world: trial,
                        remaining,
                        length,
                        blocked,
                    });
                    if paths.is_empty() {
                        break;
                    }
                }
            }
            next.sort_by(|a, b| {
                let rank = |s: &PartialRoute| {
                    (
                        s.blocked,
                        available[0] - s.remaining[0] + (available[1] - s.remaining[1]),
                    )
                };
                rank(a)
                    .cmp(&rank(b))
                    .then_with(|| a.length.total_cmp(&b.length))
            });
            next.truncate(4);
            beam = next;
            if beam.is_empty() {
                break;
            }
        }
        beam
    }

    fn attach_extras(
        &self,
        tx: &mut Transaction,
        w: &mut World,
        intent: &TopologyIntent,
        candidate: &Template,
        trace: &mut Trace,
        remaining: &mut [usize; 2],
        deadline: Instant,
    ) {
        for lane in [candidate.first, 1 - candidate.first] {
            for &(j, _, extra) in intent.extras.iter().filter(|x| x.1 == lane) {
                let launch = candidate.ports[j][lane];
                let target = if std::ptr::eq(launch, extra) {
                    intent.ports[j][lane]
                } else {
                    extra
                };
                let view = ElectricalConnectivityView::on_net(&tx.view(), self.nets[lane]);
                let now = Instant::now();
                let prior = *remaining;
                let mut stats = Stats::default();
                let mut join = |tx: &mut Transaction, w: &mut World, budget: &mut usize| {
                    self.join(
                        tx,
                        w,
                        &view,
                        launch,
                        target,
                        lane,
                        budget,
                        candidate.planar_first
                            && (candidate.split_breakout || lane == candidate.first),
                        deadline,
                        &mut stats,
                    )
                };
                let mut trial = w.clone();
                let mut budget = remaining[lane];
                let ok = tx
                    .try_bundle(|tx| {
                        join(tx, &mut trial, &mut budget)
                            .then_some(())
                            .ok_or(Rejection::InvalidObject)
                    })
                    .is_ok();
                if ok {
                    *w = trial;
                    remaining[lane] = budget;
                }
                let reason = (!ok).then_some(if Instant::now() >= deadline {
                    "deadline"
                } else {
                    "extra_attachment_failure"
                });
                trace.record(
                    now,
                    j,
                    "extra_join",
                    &[launch],
                    prior,
                    *remaining,
                    stats,
                    reason,
                );
            }
        }
    }

    // Local, same-polarity closure only. Taps are restricted to the two
    // certified islands close to this stage, never to an arbitrary net tree.
    fn join(
        &self,
        tx: &mut Transaction,
        w: &mut World,
        view: &ElectricalConnectivityView,
        a: &Pad,
        b: &Pad,
        lane: usize,
        remaining: &mut usize,
        planar: bool,
        deadline: Instant,
        stats: &mut Stats,
    ) -> bool {
        let roots = view.terminals();
        let [ra, rb] = [a, b].map(|p| roots[&pad_key(p)]);
        if ra == rb {
            return true;
        }
        let net = self.nets[lane];
        let rule = Rule {
            width: self.width,
            diameter: self.diameter,
            drill: self.drill,
            ..Default::default()
        };
        let mut taps = view.taps(net);
        let contacts = |p: &Pad, taps: Option<crate::Group>| {
            let mut points = crate::terminal(p, w, rule);
            points.extend(taps.into_iter().flatten().filter(|v| dist(p.p, v.0) <= 1.5));
            points.retain(|v| self.layers.contains(&v.1));
            points
        };
        let from = contacts(a, taps.get(&ra).cloned());
        let to = contacts(b, taps.remove(&rb));
        let search = Search {
            world: w,
            net,
            rule,
            layers: &self.layers,
            pitch: if dist(a.p, b.p) > 10. { 0.15 } else { 0.1 },
            deadline: deadline.min(Instant::now() + Duration::from_secs(2)),
            prices: &[],
            hint: None,
            via_limit: if planar { 0 } else { *remaining },
        };
        let result = search.wire_fast(&from, &to).or_else(|err| {
            if a.comp != b.comp || Instant::now() >= deadline {
                return Err(err);
            }
            // Redundant lands can be boxed in on the launch side. Start
            // from the unconnected land and seek a tap on the *same*
            // certified island, allowing the full remaining via allowance.
            // The outer intent check still rejects a stage bypass.
            stats.expanded += err.expanded_nodes;
            let mut targets = from.clone();
            targets.extend(
                taps.remove(&ra)
                    .into_iter()
                    .flatten()
                    .filter(|v| self.layers.contains(&v.1)),
            );
            let reverse = Search {
                via_limit: if planar { 0 } else { *remaining },
                deadline: deadline.min(Instant::now() + Duration::from_secs(2)),
                pitch: self.step,
                ..search
            };
            reverse.wire_fast(&to, &targets)
        });
        let path = match result {
            Ok(path) => path,
            Err(err) => {
                stats.expanded += err.expanded_nodes;
                stats
                    .blockers
                    .extend(err.top_blockers.into_iter().map(|b| json!(b)));
                stats.reject(match err.code {
                    crate::FailureCode::Deadline => "deadline",
                    crate::FailureCode::NodeLimit => "node_limit",
                    crate::FailureCode::ViaBudgetExhausted => "via_budget",
                    _ => "join_search",
                });
                return false;
            }
        };
        stats.expanded += path.metrics.expanded_nodes;
        let vertices = crate::length_budget::coalesce(path.vertices.clone(), &[]);
        let Some(spans) = fit_join(
            &vertices,
            self.width + self.clearance,
            &|l, a, b| w.validate_track(self.bound[lane], l, a, b, self.width),
            &mut 100,
        ) else {
            stats.reject("self_clearance");
            return false;
        };
        for edge in path.vertices.windows(2) {
            let ((a, l), (_, k)) = (edge[0], edge[1]);
            if l != k {
                *remaining -= 1;
                let via = json!({"net":net,"x_mm":a.0,"y_mm":a.1,"drill_mm":rule.drill,"diameter_mm":rule.diameter});
                if !stage(tx, w, ObjectKind::Via, via) {
                    return false;
                }
            }
        }
        for (l, a, b) in spans.0 {
            let track = json!({"net":net,"layer_id":l,"start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1,"width_mm":rule.width});
            if !stage(tx, w, ObjectKind::Track, track) {
                return false;
            }
        }
        true
    }
}

pub fn route(
    req: &Value,
    world: &World,
    pads: &[Pad],
    frozen_tracks: &[Value],
    frozen: &[Value],
    deadline: Instant,
) -> RouteOutput {
    let mut output = RouteOutput::default();
    let mut w = world.clone();
    // Keep both lanes and every staged sibling strict, matching atomic replay.
    // Other nets may still negotiate against this pair after publication.
    w.present_factor = None;
    if list(&req["contract"]["diff_pairs"]).is_empty() {
        return output;
    }
    let mut base = ImmutableBase::from_routing(req, frozen_tracks, frozen);
    let specs: Vec<_> = list(&req["contract"]["diff_pairs"])
        .iter()
        .filter(|spec| {
            let nets = [s(&spec["positive_net"]), s(&spec["negative_net"])];
            !req["target_nets"]
                .as_array()
                .is_some_and(|a| !nets.iter().all(|&n| a.iter().any(|v| v == n)))
        })
        .collect();
    for (idx, spec) in specs.iter().enumerate() {
        let nets = [s(&spec["positive_net"]), s(&spec["negative_net"])];
        let now = Instant::now();
        let remaining_pairs = (specs.len() - idx) as u32;
        let pair_deadline = now + deadline.saturating_duration_since(now) / remaining_pairs;
        // Transaction replay enforces every applicable nominal width. A
        // differential target alone does not authorize a whole-run neck.
        let width = list(&req["contract"]["net_classes"])
            .iter()
            .filter(|c| list(&c["nets"]).iter().any(|n| nets.contains(&s(n))))
            .map(|c| crate::protocol::class_rule(c).width)
            .fold(spec["width_mm"].as_f64().unwrap_or(0.15), f64::max);
        let clearance = w.clearance(nets[0]).max(w.clearance(nets[1])).max(1e-6);
        let radius = (width + clearance.max(spec["gap_mm"].as_f64().unwrap_or(0.15))) * 0.5 + 0.001;
        let [a, b] = nets.map(|n| rule(req, n));
        let layers = crate::geometry::active(&req["board"])
            .into_iter()
            .filter(|&id| nets.iter().all(|n| w.route_layer(n, id)))
            .collect();
        let pair = Pair {
            nets,
            bound: nets.map(|n| w.bind(n)),
            width,
            clearance,
            radius,
            step: 0.125f64.max(radius * 0.45),
            diameter: a.diameter.max(b.diameter),
            drill: a.drill.max(b.drill),
            layers,
        };
        let used = nets.map(|n| {
            frozen
                .iter()
                .chain(output.vias.iter())
                .filter(|v| v["net"] == n)
                .count()
        });
        let limit = spec["max_vias"].as_u64().unwrap_or(2) as usize;
        let available = used.map(|count| limit.saturating_sub(count));
        let mut trace = Trace {
            pair_id: spec["name"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| nets.join("/")),
            nets,
            deadline: pair_deadline,
            template: None,
            rows: vec![],
        };
        let skip = |mut trace: Trace, reason: &str, output: &mut RouteOutput| {
            trace.record(
                now,
                0,
                "intent_resolve",
                &[],
                available,
                available,
                Stats::default(),
                Some(reason),
            );
            trace.finish(output, None, false);
        };
        if spec["intent_status"] == "ambiguous" {
            output.skipped_ambiguous_pairs.push(nets.map(str::to_owned));
            skip(trace, "ambiguous_intent", &mut output);
            continue;
        }
        if now >= deadline {
            skip(trace, "deadline", &mut output);
            continue;
        }
        if used.iter().any(|&count| count > limit) {
            skip(trace, "via_limit_pre_exceeded", &mut output);
            continue;
        }
        let ports = chain(req, spec, pads, nets);
        let before = ElectricalConnectivityView::new(&base.view());
        if ports.len() < 2 {
            let topology = IntendedTopologyView::check(&before, spec);
            skip(
                trace,
                if topology.polarity_crossings.is_empty() {
                    "ambiguous_intent"
                } else {
                    "topology_polarity_rejected"
                },
                &mut output,
            );
            continue;
        }
        let Some(intent) = TopologyIntent::resolve(req, spec, pads, ports) else {
            skip(trace, "ambiguous_intent", &mut output);
            continue;
        };
        if intent.complete(&before) {
            skip(trace, "already_complete", &mut output);
            continue;
        }
        let mut best = None;
        let mut fewest_missing = usize::MAX;
        let mut templates = intent.templates();
        // A rigid search can consume an entire short solve. Try the fast
        // independent breakout under the same joint topology audit first.
        if pair_deadline.saturating_duration_since(now) < Duration::from_millis(500) {
            templates.sort_by_key(|t| !(t.split_breakout && !t.planar_first));
        }
        for (id, candidate) in templates.into_iter().enumerate() {
            trace.template = Some(id);
            if Instant::now() >= pair_deadline {
                trace.record(
                    now,
                    0,
                    "paired",
                    &candidate.ports[0],
                    available,
                    available,
                    Stats::default(),
                    Some("deadline"),
                );
                break;
            }
            let mut greedy = true;
            let mut alternatives: Option<std::vec::IntoIter<PartialRoute>> = None;
            loop {
                let backtracked = !greedy;
                let state = if greedy {
                    greedy = false;
                    None
                } else {
                    let paths = alternatives.get_or_insert_with(|| {
                        output.dp_backtrack_attempts += 1;
                        pair.beam(
                            &mut base,
                            &w,
                            &before,
                            &candidate,
                            &mut trace,
                            available,
                            pair_deadline,
                        )
                        .into_iter()
                    });
                    let Some(state) = paths.next() else {
                        break;
                    };
                    Some(state)
                };
                let mut tx = base.begin();
                let first_row = trace.rows.len();
                let (mut trial, mut remaining, mut rows) = if let Some(state) = state {
                    if state
                        .added
                        .iter()
                        .any(|item| tx.stage_add(item.kind, item.data.clone()).is_err())
                    {
                        continue;
                    }
                    (state.world, state.remaining, state.rows)
                } else {
                    let mut trial = w.clone();
                    let mut remaining = available;
                    if candidate.extras_first {
                        pair.attach_extras(
                            &mut tx,
                            &mut trial,
                            &intent,
                            &candidate,
                            &mut trace,
                            &mut remaining,
                            pair_deadline,
                        );
                    }
                    let mut links: Vec<_> = (0..candidate.ports.len() - 1).collect();
                    if candidate.split_breakout {
                        links.sort_by_key(|j| j % 2 == 0 && candidate.first == 0);
                    }
                    let failed = links.into_iter().find(|j| {
                        let j = *j;
                        let live = candidate
                            .split_breakout
                            .then(|| ElectricalConnectivityView::new(&tx.view()));
                        !pair.connect(
                            &mut tx,
                            &mut trial,
                            live.as_ref().unwrap_or(&before),
                            j,
                            &mut vec![],
                            &candidate,
                            &mut trace,
                            &mut remaining,
                            pair_deadline,
                        )
                    });
                    if let Some(j) = failed {
                        tx.rollback();
                        if candidate.extras_first || j == 0 || Instant::now() >= pair_deadline {
                            break;
                        }
                        continue;
                    }
                    (trial, remaining, vec![])
                };
                pair.attach_extras(
                    &mut tx,
                    &mut trial,
                    &intent,
                    &candidate,
                    &mut trace,
                    &mut remaining,
                    pair_deadline,
                );
                let audit = Instant::now();
                let view = ElectricalConnectivityView::new(&tx.view());
                let result = intent.missing_extras(&view);
                trace.record(
                    audit,
                    0,
                    "topology_audit",
                    &[],
                    remaining,
                    remaining,
                    Stats::default(),
                    result.err(),
                );
                let Ok(missing) = result else {
                    tx.rollback();
                    if candidate.extras_first
                        || candidate.ports.len() <= 2
                        || Instant::now() >= pair_deadline
                    {
                        break;
                    }
                    continue;
                };
                if missing >= fewest_missing {
                    tx.rollback();
                    if !backtracked {
                        break;
                    }
                    continue;
                }
                let started = Instant::now();
                let added = tx.delta().added.clone();
                let validation = if missing == 0 {
                    tx.commit().map(|_| ())
                } else {
                    let valid = tx.validate();
                    tx.rollback();
                    valid
                };
                if let Err(rejection) = validation {
                    trace.record(
                        started,
                        0,
                        "transaction_commit",
                        &[],
                        remaining,
                        remaining,
                        Stats::default(),
                        Some("transaction_validation_rejected"),
                    );
                    trace.rows.last_mut().unwrap()["transaction_rejection"] =
                        json!(format!("{rejection:?}"));
                    continue;
                }
                fewest_missing = missing;
                rows.extend(first_row..trace.rows.len());
                best = Some((added, trial, id, remaining, started, backtracked, rows));
                if !backtracked || missing == 0 {
                    break;
                }
            }
            if fewest_missing == 0 {
                break;
            }
        }
        let mut winner = None;
        if let Some((added, trial, id, remaining, started, backtracked, mut rows)) = best {
            trace.template = Some(id);
            let started = if fewest_missing == 0 {
                started
            } else {
                Instant::now()
            };
            if fewest_missing > 0 {
                let mut tx = base.begin();
                if added
                    .iter()
                    .any(|item| tx.stage_add(item.kind, item.data.clone()).is_err())
                    || tx.commit().is_err()
                {
                    trace.record(
                        started,
                        0,
                        "transaction_commit",
                        &[],
                        remaining,
                        remaining,
                        Stats::default(),
                        Some("transaction_validation_rejected"),
                    );
                    trace.finish(&mut output, None, false);
                    continue;
                }
            }
            trace.record(
                started,
                0,
                "transaction_commit",
                &[],
                remaining,
                remaining,
                Stats::default(),
                None,
            );
            output.dp_backtrack_commits += usize::from(backtracked);
            rows.push(trace.rows.len() - 1);
            winner = Some(rows);
            for item in added {
                if item.kind == ObjectKind::Via {
                    output.vias.push(item.data);
                } else {
                    output.tracks.push(item.data);
                }
            }
            w = trial;
        }
        trace.finish(&mut output, winner, fewest_missing == 0);
    }
    output
}

// Tune the final copper, after terminal extension and filleting. Replacing
// an interior interval keeps both headings, and leaves every tap intact.
fn compensation(
    base: &ImmutableBase,
    net: &str,
    skew: f64,
    trim: bool,
    deadline: Instant,
) -> Option<crate::tighten::Edit> {
    use crate::{
        geometry::{track_points, Bounds},
        protocol::{f, xy},
        transaction::MutationPolicy,
    };
    let view = base.view();
    let world = view.routing_world();
    let bound = world.bind(net);
    let objects: Vec<_> = view
        .visible_objects()
        .into_iter()
        .filter(|o| o.data["net"] == net)
        .collect();
    let mut lines: Vec<_> = objects
        .iter()
        .copied()
        .filter(|o| {
            o.kind == ObjectKind::Track
                && o.policy == MutationPolicy::Replaceable
                && o.data["ownership"] == "router_generated"
                && f(&o.data["arc_angle_deg"]) == 0.
                && view.explicit_users(o.id).is_empty()
        })
        .collect();
    let length = |t: &Value| {
        let (a, b) = crate::protocol::ends(t);
        dist(a, b)
    };
    lines.sort_by(|x, y| length(&y.data).total_cmp(&length(&x.data)));
    // A trapezoid with two 45-degree ramps adds 2(sqrt(2)-1)h.
    // Split a large correction over several free spans when necessary.
    for divisor in 1..=if trim { 1 } else { 8 } {
        let h = skew / (2. * (2f64.sqrt() - 1.) * divisor as f64);
        for o in &lines {
            if Instant::now() >= deadline {
                return None;
            }
            let layer = o.layers[0];
            let width = f(&o.data["width_mm"]);
            let gap = width + world.clearance(net);
            let (a, b) = crate::protocol::ends(&o.data);
            let length = dist(a, b);
            if trim {
                // Reduce excess penetration on a free terminal of the
                // longer lane. Keep the landing inset and every tap intact.
                if length - skew < gap {
                    continue;
                }
                for (tip, tail) in [(a, b), (b, a)] {
                    let end = add(tip, mul(delta(tip, tail), skew / length));
                    let mut landed = false;
                    let isolated = objects.iter().all(|other| {
                        if other.id == o.id || !other.layers.contains(&layer) {
                            return true;
                        }
                        match other.kind {
                            ObjectKind::Pad => {
                                let Some(pad) = &other.pad else {
                                    return false;
                                };
                                if crate::contact::gap(pad, tip) <= 0. {
                                    landed = pad.drill.is_none()
                                        && crate::contact::gap(pad, end)
                                            <= -crate::contact::inset(pad);
                                    landed
                                } else {
                                    true
                                }
                            }
                            ObjectKind::Track => track_points(&other.data).windows(2).all(|e| {
                                segment_distance(tip, end, e[0], e[1])
                                    > (width + f(&other.data["width_mm"])) / 2.
                            }),
                            ObjectKind::Via => {
                                let c = xy(&other.data);
                                segment_distance(tip, end, c, c)
                                    > (width + f(&other.data["diameter_mm"])) / 2.
                            }
                            ObjectKind::Zone => true,
                        }
                    });
                    if landed && isolated && world.validate_track(bound, layer, end, tail, width) {
                        return Some(crate::tighten::Edit {
                            cut: vec![o.id],
                            add: vec![json!({"net":net,"layer_id":layer,"width_mm":width,
                                "start_x_mm":end.0,"start_y_mm":end.1,"end_x_mm":tail.0,"end_y_mm":tail.1})],
                            vias: 0,
                            saved: skew,
                        });
                    }
                }
                continue;
            }
            let slack = length - 2. * h - 3. * gap;
            if slack < 0. || h * 2f64.sqrt() < width {
                continue;
            }
            let u = mul(delta(a, b), 1. / length);
            let v = (-u.1, u.0);
            let steps = (slack / width.max(0.1)).ceil().max(1.) as usize;
            for i in 0..=steps {
                let t = gap + slack * i as f64 / steps as f64;
                let start = add(a, mul(u, t));
                let end = add(start, mul(u, 2. * h + gap));
                for side in [-h, h] {
                    let p = add(add(start, mul(u, h)), mul(v, side));
                    let q = add(p, mul(u, gap));
                    let path = [a, start, p, q, end, b];
                    // A same-net pad/via, branch or adjacent meander can
                    // short the detour without violating inter-net spacing.
                    let free = |x, y| {
                        objects.iter().all(|other| {
                            if other.id == o.id || !other.layers.contains(&layer) {
                                return true;
                            }
                            match other.kind {
                                ObjectKind::Pad => {
                                    !other.bounds.intersects(Bounds::around(x, y, width / 2.))
                                }
                                ObjectKind::Via => {
                                    let c = xy(&other.data);
                                    segment_distance(x, y, c, c)
                                        > (width + f(&other.data["diameter_mm"])) / 2.
                                }
                                ObjectKind::Track => {
                                    track_points(&other.data).windows(2).all(|e| {
                                        segment_distance(x, y, e[0], e[1])
                                            > (width + f(&other.data["width_mm"])) / 2.
                                    })
                                }
                                ObjectKind::Zone => true,
                            }
                        })
                    };
                    if free(start, end)
                        && path[1..5].windows(2).all(|e| {
                            world.validate_track(bound, layer, e[0], e[1], width)
                                && free(e[0], e[1])
                        })
                    {
                        let add = path
                            .windows(2)
                            .map(|e| {
                                json!({
                                    "net":net,"width_mm":width,"layer_id":layer,
                                    "start_x_mm":e[0].0,"start_y_mm":e[0].1,
                                    "end_x_mm":e[1].0,"end_y_mm":e[1].1
                                })
                            })
                            .collect();
                        return Some(crate::tighten::Edit {
                            cut: vec![o.id],
                            add,
                            vias: 0,
                            saved: 0.,
                        });
                    }
                }
            }
        }
    }
    None
}

fn pair_lengths(base: &ImmutableBase, nets: [&str; 2]) -> [f64; 2] {
    let mut lengths = [0.; 2];
    for o in base.view().visible_objects() {
        if o.kind != ObjectKind::Track {
            continue;
        }
        if let Some(i) = nets.iter().position(|n| o.data["net"] == *n) {
            lengths[i] += crate::geometry::track_points(&o.data)
                .windows(2)
                .map(|e| dist(e[0], e[1]))
                .sum::<f64>();
        }
    }
    lengths
}

pub(crate) fn match_lengths(
    base: &mut ImmutableBase,
    targets: &std::collections::BTreeSet<String>,
    deadline: Instant,
) {
    let specs = base.view().request()["contract"]["diff_pairs"].clone();
    for spec in list(&specs) {
        let nets = [s(&spec["positive_net"]), s(&spec["negative_net"])];
        if !nets.iter().all(|n| targets.contains(*n)) {
            continue;
        }
        let Some(limit) = spec["max_skew_mm"].as_f64() else {
            continue;
        };
        for _ in 0..8 {
            if Instant::now() >= deadline {
                return;
            }
            let [a, b] = pair_lengths(base, nets);
            let skew = (a - b).abs();
            if a.min(b) == 0. || skew <= limit * 0.9 {
                break;
            }
            let short = nets[usize::from(b < a)];
            let Some(edit) = compensation(base, short, skew, false, deadline)
                .or_else(|| compensation(base, nets[usize::from(a < b)], skew, true, deadline))
            else {
                break;
            };
            let mut tx = base.begin();
            if crate::tighten::stage(&mut tx, &[edit]).is_err() || !tx.commit_cleanup(deadline) {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesced_lane_rejects_self_touching_u() {
        let mut lane = Lane::default();
        assert!(lane.extend(1, 1, [(0., 0.), (0.5, 0.), (1., 0.)], 0.3));
        assert_eq!(lane.0.len(), 1);
        assert!(lane.push(1, (1., 0.), (1., 0.14), 0.3));
        assert!(!lane.push(1, (1., 0.14), (0., 0.14), 0.3));
        assert!(lane.push(2, (1., 0.14), (0., 0.14), 0.3));
    }

    #[test]
    fn escape_checks_trunk_at_both_ends_even_with_a_zero_stub() {
        let req = fixture();
        let w = World::new(&req);
        let nets = ["P", "N"];
        let pair = Pair {
            nets,
            bound: nets.map(|n| w.bind(n)),
            width: 0.15,
            clearance: 0.15,
            radius: 0.151,
            step: 0.125,
            diameter: 0.6,
            drill: 0.3,
            layers: vec![1],
        };
        let a = [(1., 5.), (1., 6.)];
        let b = [(2., 5.), (2., 6.)];
        for kind in [Escape::Launch(3), Escape::Arrival(5)] {
            assert!(pair.escape(&w, 1, a, b, kind).is_none());
        }
        assert!(pair.escape(&w, 1, a, b, Escape::Launch(2)).is_some());
        let paths = pair
            .escape(&w, 1, a, [(2., 5.5), (2., 6.5)], Escape::Launch(2))
            .unwrap();
        assert_eq!(paths[0][1], (1.5, 5.));
    }

    #[test]
    fn transaction_width_matches_every_applicable_class() {
        let mut req = fixture();
        req["contract"]["diff_pairs"][0]["width_mm"] = json!(0.15);
        req["contract"]["net_classes"] = json!([
            {"name":"a","nets":["P","N"],"width_mm":0.18},
            {"name":"b","nets":["N"],"width_profile":{"nominal_width_mm":0.2}}
        ]);
        let output = route(
            &req,
            &World::new(&req),
            &crate::geometry::pads(&req),
            &[],
            &[],
            Instant::now() + Duration::from_secs(5),
        );
        assert!(output.dp_failures.is_empty(), "{:?}", output.dp_failures);
        for net in ["P", "N"] {
            assert!(output.tracks.iter().any(|t| t["net"] == net));
        }
        assert!(output.tracks.iter().all(|t| t["width_mm"] == 0.2));
    }

    fn fixture() -> Value {
        let component = |id: &str, x: f64| {
            json!({"id":id,"designator":id,"x_mm":x,"y_mm":3.0,"pads":[
 {"pad_number":"1","net":"P","rel_y_mm":-0.35,"width_mm":0.3,"height_mm":0.3,"layer_id":1},
 {"pad_number":"2","net":"N","rel_y_mm":0.35,"width_mm":0.3,"height_mm":0.3,"layer_id":1}]})
        };
        json!({"board":{"components":[component("J",1.),component("U",8.)],"active_copper_layers":[1,2],
 "geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[9,0],[9,7],[0,7],[0,0]]},
 {"kind":"keepout","prohibit_types":["TRACK","VIA"],"outer_ring_mm":[[3,2],[5,2],[5,4],[3,4],[3,2]]}]},
 "contract":{"diff_pairs":[{"positive_net":"P","negative_net":"N","flow_chain":["J","U"],"max_vias":0}]}})
    }

    fn interleaved_fixture() -> Value {
        let mut req = fixture();
        let mut components = vec![];
        let mut stages = vec![];
        let mut extras = vec![];
        for (name, x, ports) in [
            ("J1", 2., vec![("1", "out", 0., -0.8), ("2", "", 0., 0.8)]),
            (
                "ESD1",
                7.,
                vec![("i", "in", -0.6, 0.), ("o", "out", 0.6, 0.)],
            ),
            ("IC1", 12., vec![("", "in", 0., 0.)]),
        ] {
            let mut pads = vec![];
            let mut refs = vec![];
            for (suffix, direction, dx, dy) in ports {
                for (net, polarity, offset) in [("P", "pos", -0.4), ("N", "neg", 0.4)] {
                    let pin = format!("{net}{suffix}");
                    pads.push(json!({"pad_number":pin, "pad_id":pin, "net":net,
                        "rel_x_mm":dx, "rel_y_mm":dy+offset, "layer_id":1,
                        "width_mm":0.35, "height_mm":0.35}));
                    let mut endpoint = json!({"comp_id":name, "pad_number":pin, "net":net});
                    if direction.is_empty() {
                        extras.push(endpoint);
                    } else {
                        endpoint["role"] = json!(format!("diff_{polarity}_{direction}"));
                        refs.push(endpoint);
                    }
                }
            }
            stages.push(json!({"comp_id":name, "endpoint_refs":refs}));
            components.push(json!({"id":name,"designator":name,"x_mm":x,"y_mm":4.,"pads":pads}));
        }
        req["board"]["components"] = json!(components);
        req["board"]["default_clearance_mm"] = json!(0.15);
        req["board"]["geometry_regions"] = json!([{"kind":"board_outline",
            "outer_ring_mm":[[0,0],[14,0],[14,8],[0,8],[0,0]]}]);
        req["contract"]["diff_pairs"][0] = json!({"name":"link","positive_net":"P","negative_net":"N",
            "max_vias":2,"stages":stages,"endpoint_refs":extras});
        req
    }

    #[test]
    fn failed_pair_reports_distinct_landing_and_preexisting_via_limits() {
        let mut req = fixture();
        req["board"]["components"][1]["pads"][0]["layer_id"] = json!(2);
        let world = World::new(&req);
        let pads = crate::geometry::pads(&req);
        let solve = |vias: &[Value]| {
            route(
                &req,
                &world,
                &pads,
                &[],
                vias,
                Instant::now() + Duration::from_secs(5),
            )
        };
        let output = solve(&[]);
        assert_eq!(output.dp_failures.len(), 2);
        assert_eq!(
            output.dp_diagnostics[0]["failure_reason"],
            "no_legal_arrival"
        );
        assert_eq!(output.dp_failures[0]["solve_status"], "candidate_truncated");
        let output = solve(&[json!({"id":"existing","net":"P","x_mm":2.,"y_mm":5.,
                                    "diameter_mm":0.6,"drill_mm":0.3})]);
        assert_eq!(
            output.dp_diagnostics[0]["failure_reason"],
            "via_limit_pre_exceeded"
        );
        assert_eq!(output.dp_diagnostics[0]["outcome"], "skipped");
    }

    #[test]
    fn unverified_rules_do_not_replace_specific_dp_failures() {
        let mut req = fixture();
        req["placement"] = json!({});
        req["resolved_rules"] = json!({"unverified_rules":["unconfirmed"]});
        req["board"]["components"][1]["pads"][0]["layer_id"] = json!(2);
        let output = crate::route(serde_json::from_value(req).unwrap()).unwrap();
        let failures = list(&output["feedback"]["route_failures"]);
        assert!(failures
            .iter()
            .any(|f| f["failure_reason"] == "no_legal_arrival"));
        assert!(!failures.iter().any(|f| f["code"] == "UnknownRule"));
    }

    #[test]
    fn blocked_extra_preserves_typed_chain_and_other_land() {
        let mut req = interleaved_fixture();
        req["board"]["geometry_regions"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "kind":"keepout","prohibit_types":["TRACK","VIA"],
                "outer_ring_mm":[[1.7,4.1],[2.3,4.1],[2.3,4.7],[1.7,4.7],[1.7,4.1]]
            }));
        let pads = crate::geometry::pads(&req);
        let RouteOutput {
            tracks,
            vias,
            dp_failures,
            ..
        } = route(
            &req,
            &World::new(&req),
            &pads,
            &[],
            &[],
            Instant::now() + Duration::from_secs(5),
        );
        assert!(dp_failures
            .iter()
            .any(|r| r["failure_reason"] == "extra_attachment_failure"));
        let base = ImmutableBase::from_routing(&req, &tracks, &vias);
        let view = ElectricalConnectivityView::new(&base.view());
        let spec = &req["contract"]["diff_pairs"][0];
        let ports = chain(&req, spec, &pads, ["P", "N"]);
        let intent = TopologyIntent::resolve(&req, spec, &pads, ports).unwrap();
        assert_eq!(intent.missing_extras(&view), Ok(1));
        assert_eq!(view.partition["N"].len(), 1);
        assert_eq!(view.partition["P"].len(), 2);
        assert_eq!(view.constraints["diff_pair:link"], "ok");
    }

    #[test]
    fn interleaved_lands_join_only_under_declared_intent() {
        let mut req = interleaved_fixture();
        let pads = crate::geometry::pads(&req);
        let solve = |req: &Value| {
            route(
                req,
                &World::new(req),
                &pads,
                &[],
                &[],
                Instant::now() + Duration::from_secs(5),
            )
        };
        let RouteOutput { tracks, vias, .. } = solve(&req);
        let base = ImmutableBase::from_routing(&req, &tracks, &vias);
        let view = ElectricalConnectivityView::new(&base.view());
        for net in ["P", "N"] {
            assert_eq!(view.partition[net].len(), 1);
            assert!(vias.iter().filter(|v| v["net"] == net).count() <= 2);
        }
        assert_eq!(view.constraints["diff_pair:link"], "ok");
        // The retained direct link would bypass the middle stage. Even a
        // successful negative lane must roll back with the rest of the trial.
        let bypass = json!({"id":"fixed", "net":"P", "layer_id":1, "locked":true,
            "start_x_mm":2., "start_y_mm":2.8, "end_x_mm":12., "end_y_mm":3.6, "width_mm":0.15});
        let mut world = World::new(&req);
        world.add_track(&bypass);
        let rejected = route(
            &req,
            &world,
            &pads,
            &[bypass],
            &[],
            Instant::now() + Duration::from_secs(5),
        );
        assert!(rejected.tracks.is_empty() && rejected.vias.is_empty());
        assert!(rejected
            .dp_failures
            .iter()
            .any(|r| r["failure_reason"] == "topology_bypass_rejected"));
        req["contract"]["net_classes"] = json!([{"nets":["P"],"independent_branches":true}]);
        let rejected = solve(&req);
        assert!(rejected.tracks.is_empty() && rejected.vias.is_empty());
        req["contract"]["net_classes"] = json!([]);
        req["contract"]["diff_pairs"][0]["stages"][1]["endpoint_refs"][0]["net"] = json!("N");
        let rejected = solve(&req);
        assert!(rejected.tracks.is_empty() && rejected.vias.is_empty());
        assert_eq!(
            rejected.dp_failures[0]["failure_reason"],
            "topology_polarity_rejected"
        );
    }

    #[test]
    fn straight_trunk_is_coupled_at_requested_pitch() {
        let mut req = fixture();
        req["board"]["geometry_regions"]
            .as_array_mut()
            .unwrap()
            .pop();
        req["contract"]["diff_pairs"][0]["width_mm"] = json!(0.254);
        req["contract"]["diff_pairs"][0]["gap_mm"] = json!(0.20);
        req["board"]["default_clearance_mm"] = json!(0.15);
        let output = route(
            &req,
            &World::new(&req),
            &crate::geometry::pads(&req),
            &[],
            &[],
            Instant::now() + Duration::from_secs(5),
        );
        assert!(output.vias.is_empty());
        assert!(output.dp_failures.is_empty());
        let lines = ["P", "N"].map(|n| {
            output
                .tracks
                .iter()
                .filter(|t| t["net"] == n)
                .map(crate::protocol::ends)
                .max_by(|&(a, b), &(c, d)| dist(a, b).total_cmp(&dist(c, d)))
                .unwrap()
        });
        let [(a, b), (c, d)] = lines;
        assert!(dist(a, b).min(dist(c, d)) > 4.);
        assert!((segment_distance(a, b, c, d) - 0.454).abs() < 0.003);
    }

    #[test]
    fn trim_excess_terminal_overlap_keeps_inset() {
        let mut req = fixture();
        req["board"]["components"][1]["pads"][0]["width_mm"] = json!(1.6);
        let track = json!({"net":"P","ownership":"router_generated","layer_id":1,"width_mm":0.2,
            "start_x_mm":6.,"start_y_mm":2.65,"end_x_mm":8.,"end_y_mm":2.65});
        let base = ImmutableBase::from_routing(&req, &[track], &[]);
        let deadline = Instant::now() + Duration::from_secs(1);
        let edit = compensation(&base, "P", 0.5, true, deadline).unwrap();
        let (a, b) = crate::protocol::ends(&edit.add[0]);
        assert!((dist(a, b) - 1.5).abs() < 1e-6);
        assert!(compensation(&base, "P", 0.9, true, deadline).is_none());
    }

    #[test]
    fn tuning_keeps_endpoints_and_clearance() {
        let mut req = fixture();
        req["board"]["geometry_regions"]
            .as_array_mut()
            .unwrap()
            .pop();
        req["contract"]["diff_pairs"][0]["max_skew_mm"] = json!(0.254);
        req["board"]["components"][1]["pads"][0]["rel_x_mm"] = json!(-0.6);
        let tracks = [("P", 2.65, 7.4), ("N", 3.35, 8.)].map(|(net, y, x)| {
            json!({
                "net":net, "ownership":"router_generated", "layer_id":1, "width_mm":0.2,
                "start_x_mm":1.,"start_y_mm":y,"end_x_mm":x,"end_y_mm":y
            })
        });
        let mut base = ImmutableBase::from_routing(&req, &tracks, &[]);
        let before = ElectricalConnectivityView::new(&base.view());
        match_lengths(
            &mut base,
            &["P".into(), "N".into()].into(),
            Instant::now() + Duration::from_secs(5),
        );
        let [a, b] = pair_lengths(&base, ["P", "N"]);
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        assert_eq!(
            before.partition,
            ElectricalConnectivityView::new(&base.view()).partition
        );
        for line in base.view().visible_objects() {
            if line.kind == ObjectKind::Track && line.data["net"] == "P" {
                let (a, b) = crate::protocol::ends(&line.data);
                assert!(a.0 < b.0 && a.1.max(b.1) <= 2.65);
            }
        }
    }

    #[test]
    fn paired_layer_change_consumes_one_via_per_lane() {
        let mut req = fixture();
        req["board"]["geometry_regions"]
            .as_array_mut()
            .unwrap()
            .pop();
        for pad in req["board"]["components"][1]["pads"]
            .as_array_mut()
            .unwrap()
        {
            pad["layer_id"] = json!(2);
        }
        let w = World::new(&req);
        let pads = crate::geometry::pads(&req);
        let deadline = Instant::now() + Duration::from_secs(5);
        assert!(route(&req, &w, &pads, &[], &[], deadline).tracks.is_empty());
        req["contract"]["diff_pairs"][0]["max_vias"] = json!(1);
        let RouteOutput { tracks, vias, .. } = route(&req, &w, &pads, &[], &[], deadline);
        assert_eq!(vias.len(), 2);
        for net in ["P", "N"] {
            assert!(vias.iter().any(|v| v["net"] == net));
            for layer in [1, 2] {
                assert!(tracks
                    .iter()
                    .any(|t| t["net"] == net && t["layer_id"] == layer));
            }
        }
    }

    #[test]
    fn paired_sweep_avoids_keepout() {
        let req = fixture();
        let mut w = World::new(&req);
        let RouteOutput { tracks, vias, .. } = route(
            &req,
            &w,
            &crate::geometry::pads(&req),
            &[],
            &[],
            Instant::now() + Duration::from_secs(5),
        );
        assert!(vias.is_empty());
        for net in ["P", "N"] {
            assert!(tracks
                .iter()
                .any(|t| t["net"] == net && (t["end_y_mm"].as_f64().unwrap() - 3.).abs() > 1.));
        }
        for t in tracks {
            let (a, b) = crate::protocol::ends(&t);
            assert!(w.track(s(&t["net"]), 1, a, b, 0.15));
            w.add_track(&t);
        }
    }
}
