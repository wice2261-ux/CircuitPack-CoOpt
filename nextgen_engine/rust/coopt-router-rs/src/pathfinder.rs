use crate::{
    clearance::World,
    geometry::{segment_distance, Bounds, Pt, Shape},
    overlay::{rounded, NodeId, UnifiedNeighborProvider, NONE},
    protocol::*,
    smooth::*,
};
use serde::Serialize;
use serde_json::Value;
use std::{
    cell::Cell,
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    time::{Duration, Instant},
};

thread_local! {
    static BUDGET_ESCALATIONS: Cell<usize> = const { Cell::new(0) };
    static S2_INVOCATIONS: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn take_s2_invocations() -> usize {
    S2_INVOCATIONS.replace(0)
}

pub(crate) fn take_budget_escalations() -> usize {
    BUDGET_ESCALATIONS.replace(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum Tier {
    #[default]
    Fast,
    Rescue,
    Full,
}

impl Tier {
    fn limits(self) -> (usize, usize) {
        match self {
            Self::Fast => (8_000, 64_000),
            Self::Rescue => (25_000, 160_000),
            Self::Full => (80_000, 400_000),
        }
    }

    fn escalate(self, code: FailureCode) -> Option<Self> {
        if !matches!(code, FailureCode::NodeLimit | FailureCode::LabelTruncated) {
            return None;
        }
        match self {
            Self::Fast => Some(Self::Rescue),
            Self::Rescue => Some(Self::Full),
            Self::Full => None,
        }
    }
}

const TURN_COST: f64 = 0.07;
const S2_BUCKET_SIZE: usize = 4;
const S2_NODE_LIMIT: usize = 4_000;
const S2_LABEL_LIMIT: usize = 24_000;
const S2_TIME_LIMIT: Duration = Duration::from_secs(5);

fn turn_cost(incoming: u8, outgoing: u8) -> Option<f64> {
    if incoming == NONE || outgoing == NONE {
        return Some(0.);
    }
    let d = (i32::from(outgoing) - i32::from(incoming)).rem_euclid(8);
    match d.min(8 - d) {
        0 => Some(0.),
        1 => Some(TURN_COST),
        2 => Some(6. * TURN_COST),
        _ => None,
    }
}

pub type Price = ([f64; 4], Option<i64>, f64);
pub struct Search<'a> {
    pub world: &'a World,
    pub net: &'a str,
    pub rule: Rule,
    pub layers: &'a [i64],
    pub pitch: f64,
    pub deadline: Instant,
    pub prices: &'a [Price],
    pub hint: Option<i64>,
    pub via_limit: usize,
}

pub fn prices(req: &Value) -> Vec<Price> {
    let mut prices = vec![];
    for (k, amount) in req["channel_prices"].as_object().into_iter().flatten() {
        let region = &req["channel_regions"][k];
        if f(amount) <= 0. || !region.is_object() {
            continue;
        }
        let mut layers: Vec<_> = req["channel_region_layers"][k]
            .as_i64()
            .or_else(|| region["layer_id"].as_i64())
            .into_iter()
            .collect();
        if layers.is_empty() {
            layers.extend(
                arr(&req["channel_loads"])
                    .iter()
                    .filter(|load| load["edge_id"] == *k)
                    .flat_map(|load| arr(&load["layer_ids"]))
                    .filter_map(Value::as_i64),
            );
            layers.sort_unstable();
            layers.dedup();
        }
        if layers.is_empty() {
            prices.push((bbox(region), None, f(amount).min(4.)))
        }
        for l in layers {
            prices.push((bbox(region), Some(l), f(amount).min(4.)))
        }
    }
    prices
}

#[derive(Debug, Default, Serialize, Clone, Copy)]
pub struct SearchMetrics {
    pub s1_fallbacks: usize,
    pub expanded_nodes: usize,
    pub peak_labels: usize,
    pub anchor_count: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FailureCode {
    NoLegalContact,
    NoGridSeed,
    NoTargetNode,
    ViaSiteBlocked,
    LayerPolicyBlocked,
    ViaBudgetExhausted,
    // Only issued by the exact length view, never by a heuristic estimate.
    LengthBudgetExceeded,
    NodeLimit,
    LabelTruncated,
    AnchorLimit,
    ReservationConflict,
    Deadline,
    OpenSetExhausted,
    UnknownRule,
}
impl FailureCode {
    pub fn status(self) -> SolveStatus {
        match self {
            Self::NodeLimit | Self::Deadline => SolveStatus::BudgetExhausted,
            Self::UnknownRule => SolveStatus::Unverified,
            _ => SolveStatus::CandidateTruncated,
        }
    }
}
#[derive(Debug, Serialize)]
pub struct BlockerHit {
    #[serde(skip)]
    pub(crate) point: Pt,
    pub object_id: String,
    pub net: String,
    pub layer_id: i64,
    pub gap_mm: f64,
}
#[derive(Debug, Serialize)]
pub struct RouteFailure {
    pub code: FailureCode,
    pub solve_status: SolveStatus,
    pub net: String,
    pub min_margin_mm: Option<f64>,
    pub top_blockers: Vec<BlockerHit>,
    pub expanded_nodes: usize,
    pub closest_dist_mm: Option<f64>,
    #[serde(skip)]
    pub(crate) closest_probe: Option<Vertex>,
    pub metrics: SearchMetrics,
}
#[derive(Debug)]
pub struct RoutePath {
    pub vertices: Vec<Vertex>,
    pub unsmoothed: Vec<Vertex>,
    pub metrics: SearchMetrics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LabelId(usize);
#[derive(Clone, Copy)]
struct Label {
    node: NodeId,
    parent: Option<LabelId>,
    incoming_bend: Option<Pt>,
    heading: u8,
    vias_used: u16,
    phys_len: f64,
    cost: f64,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    S1,
    S2,
    // Same resources as S1. Cost *is* the centreline length, so the
    // cheapest label in a state is also its shortest physical label.
    Shortest,
}

#[derive(Default)]
struct SearchArena {
    tier: Tier,
    labels: Vec<Label>,
    alive: Vec<bool>,
    frontier: BinaryHeap<Reverse<(i64, u16, NodeId, LabelId)>>,
    best: HashMap<(NodeId, u8, u16), LabelId>,
    pareto: HashMap<(NodeId, u8), Vec<LabelId>>,
    label_truncated: bool,
}
impl Label {
    fn state(self, mode: Mode) -> (NodeId, u8, u16) {
        match mode {
            Mode::S1 | Mode::Shortest => (self.node, self.heading, self.vias_used),
            Mode::S2 => unreachable!("S2 has a separate Pareto frontier"),
        }
    }
    // The incumbent wins ties, including differences within tolerance.
    fn dominates(self, other: Self) -> bool {
        self.vias_used <= other.vias_used
            && self.phys_len <= other.phys_len + 1e-9
            && self.cost <= other.cost + 1e-9
    }
}
impl SearchArena {
    fn dominated(&self, label: Label, mode: Mode) -> bool {
        if mode == Mode::S2 {
            return self
                .pareto
                .get(&(label.node, label.heading))
                .is_some_and(|bucket| bucket.iter().any(|id| self.labels[id.0].dominates(label)));
        }
        let (node, heading, used) = label.state(mode);
        // Unbounded feasibility has no cost threshold. Only the hard
        // resources matter for duplicate detection. A physical length
        // limit additionally requires the shortest arrival per state.
        if mode == Mode::S1 {
            return self.best.contains_key(&(node, heading, used))
                || self.best.contains_key(&(node, heading, 0));
        }
        (0..=used).rev().any(|k| {
            self.best
                .get(&(node, heading, k))
                .is_some_and(|id| self.labels[id.0].cost <= label.cost + 1e-10)
        })
    }
    fn push(&mut self, label: Label, mode: Mode, h: f64) {
        let id = LabelId(self.labels.len());
        if mode == Mode::S2 {
            if self.labels.len() == S2_LABEL_LIMIT {
                // Continue checking already queued targets without allocating.
                self.label_truncated = true;
                return;
            }
            // Only retire queued entries. Descendants keep immutable parent IDs.
            let bucket = self.pareto.entry((label.node, label.heading)).or_default();
            bucket.retain(|old| {
                if label.dominates(self.labels[old.0]) {
                    self.alive[old.0] = false;
                    false
                } else {
                    true
                }
            });
            if bucket.len() == S2_BUCKET_SIZE {
                // Deterministic admission order. Rejecting a trade-off destroys
                // completeness even if the open set later drains normally.
                self.label_truncated = true;
                return;
            }
            bucket.push(id);
        } else if let Some(old) = self.best.insert(label.state(mode), id) {
            self.alive[old.0] = false;
        }
        self.labels.push(label);
        self.alive.push(true);
        let weight = if mode == Mode::Shortest { 1.0 } else { 1.36 };
        self.frontier.push(Reverse((
            ((label.cost + weight * h) * 1e6).round() as i64,
            // Vertical travel has zero TRACE_CENTERLINE_2D length. Prefer
            // fewer holes at equal priority without biasing length itself.
            label.vias_used,
            label.node,
            id,
        )));
    }
    fn pop(&mut self) -> Option<(LabelId, Label)> {
        while let Some(Reverse((_, _, _, id))) = self.frontier.pop() {
            if self.alive[id.0] {
                return Some((id, self.labels[id.0]));
            }
        }
        None
    }
    fn path(&self, mut id: LabelId, graph: &UnifiedNeighborProvider) -> Vec<Vertex> {
        let mut points = vec![];
        loop {
            let label = self.labels[id.0];
            let v = graph.vertex(label.node);
            points.push(v);
            if let Some(c) = label.incoming_bend {
                points.push((c, v.1))
            }
            if let Some(parent) = label.parent {
                id = parent
            } else {
                if let Some(&(p, _)) = graph.seeds.get(&label.node) {
                    if distance(p, v.0) > 1e-9 {
                        points.push((p, v.1));
                    }
                }
                break;
            }
        }
        points.reverse();
        points.dedup();
        points
    }
}

#[derive(Default)]
struct Progress {
    closest: Option<(f64, Vertex)>,
    metrics: SearchMetrics,
    probes: Vec<(Pt, Pt, i64)>,
}
impl Search<'_> {
    pub(crate) fn blockers(&self, probes: Vec<(Pt, Pt, i64)>) -> Vec<BlockerHit> {
        self.failure(
            FailureCode::LengthBudgetExceeded,
            Progress {
                probes,
                ..Default::default()
            },
        )
        .top_blockers
    }

    pub fn blocked_contact(&self, probes: &[Vertex]) -> RouteFailure {
        self.failure(
            FailureCode::NoLegalContact,
            Progress {
                probes: probes.iter().copied().map(|(p, l)| (p, p, l)).collect(),
                ..Progress::default()
            },
        )
    }

    fn failure(&self, code: FailureCode, progress: Progress) -> RouteFailure {
        let mut top_blockers = vec![];
        let clearance = self.world.clearance(self.net);
        let radius = self.rule.width * 0.5;
        for (a, b, l) in progress.probes {
            for (id, n, shape, r, c, _) in self.world.local_copper(
                l,
                Bounds::around(a, b, radius + self.world.clearance_bound()),
            ) {
                if n == self.net {
                    continue;
                }
                let d = match shape {
                    Shape::Segment(p, q) => segment_distance(a, b, *p, *q),
                    Shape::Area(p) => p
                        .edges
                        .iter()
                        .map(|&(u, v)| segment_distance(a, b, u, v))
                        .fold(p.signed_distance(a).min(p.signed_distance(b)), f64::min),
                };
                let gap = radius + clearance.max(c) + r - d;
                if gap > 0. {
                    // Locate the nearest part of the blocker, even when a
                    // long rejected step crosses a track far from its ends.
                    let (mut p, mut q) = match shape {
                        Shape::Segment(p, q) => (*p, *q),
                        Shape::Area(poly) => poly
                            .edges
                            .iter()
                            .copied()
                            .min_by(|&(p, q), &(u, v)| {
                                segment_distance(a, b, p, q)
                                    .total_cmp(&segment_distance(a, b, u, v))
                            })
                            .unwrap_or((a, a)),
                    };
                    for _ in 0..20 {
                        if distance(p, q) <= 0.01 {
                            break;
                        }
                        let mid = ((p.0 + q.0) * 0.5, (p.1 + q.1) * 0.5);
                        if segment_distance(a, b, p, mid) <= segment_distance(a, b, mid, q) {
                            q = mid;
                        } else {
                            p = mid;
                        }
                    }
                    top_blockers.push(BlockerHit {
                        point: p,
                        object_id: id.into(),
                        net: n.into(),
                        layer_id: l,
                        gap_mm: gap,
                    })
                }
            }
        }
        top_blockers.sort_by(|a, b| {
            b.gap_mm
                .total_cmp(&a.gap_mm)
                .then(a.object_id.cmp(&b.object_id))
        });
        let mut seen = std::collections::HashSet::new();
        top_blockers.retain(|b| seen.insert((b.object_id.clone(), b.layer_id)));
        top_blockers.truncate(8);
        RouteFailure {
            code,
            net: self.net.into(),
            solve_status: code.status(),
            min_margin_mm: top_blockers.first().map(|b| -b.gap_mm),
            top_blockers,
            expanded_nodes: progress.metrics.expanded_nodes,
            closest_dist_mm: progress.closest.map(|(d, _)| d),
            closest_probe: progress.closest.map(|(_, p)| p),
            metrics: progress.metrics,
        }
    }
    fn routing_prices(&self) -> RoutingPrices<'_> {
        RoutingPrices {
            congestion: self
                .world
                .congestion
                .as_ref()
                .map(|m| m.prepare_net(self.net)),
            hint: self.hint,
            prices: self.prices,
        }
    }
}

struct RoutingPrices<'a> {
    congestion: Option<crate::congestion::NetPenalty<'a>>,
    hint: Option<i64>,
    prices: &'a [Price],
}

impl RoutingPrices<'_> {
    fn bias(&self, p: Pt, l: i64) -> f64 {
        1. + self
            .congestion
            .as_ref()
            .map_or(0., |map| map.penalty_fast(p, Some(l)))
            + if self.hint.is_some_and(|h| h != l) {
                0.12
            } else {
                0.
            }
            + self
                .prices
                .iter()
                .filter(|(b, k, _)| k.is_none_or(|k| l == k) && inside(p, *b))
                .map(|(_, _, c)| *c)
                .sum::<f64>()
    }
    // Overlay edges and post-search shortcuts may cross several cells.
    fn passage_bias(&self, a: Pt, b: Pt, l: i64, initial: f64) -> f64 {
        let Some(map) = &self.congestion else {
            return initial;
        };
        let samples = map.samples(distance(a, b));
        let mut total = initial;
        for i in 1..samples {
            let t = i as f64 / samples as f64;
            total += self.bias((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)), l);
        }
        total / samples as f64
    }

    fn passage_cost(&self, path: &[Vertex]) -> f64 {
        path.windows(2)
            .map(|w| {
                let ((a, l), (b, _)) = (w[0], w[1]);
                distance(a, b) * self.passage_bias(a, b, l, self.bias(a, l))
            })
            .sum()
    }
}

impl Search<'_> {
    fn separated(&self, path: &[Vertex]) -> bool {
        let vias: Vec<_> = path
            .windows(2)
            .filter(|e| e[0].1 != e[1].1)
            .map(|e| e[0].0)
            .collect();
        vias.iter().enumerate().all(|(i, &a)| {
            vias[..i].iter().all(|&b| {
                self.world.separated(a, b, self.rule.drill, true)
                    && self
                        .world
                        .separated(rounded(a), rounded(b), self.rule.drill, true)
            })
        })
    }

    pub fn wire(&self, from: &[Vertex], to: &[Vertex]) -> Result<RoutePath, RouteFailure> {
        // Track hard via resources from the first expansion. S0 used to
        // collapse paths with different remaining via allowances.
        self.find_path(from, to, None, Mode::S1, false)
    }

    pub fn wire_bounded(
        &self,
        from: &[Vertex],
        to: &[Vertex],
        max_len_mm: f64,
    ) -> Result<RoutePath, RouteFailure> {
        self.find_path(from, to, Some(max_len_mm), Mode::Shortest, false)
    }

    pub fn wire_s2(
        &self,
        from: &[Vertex],
        to: &[Vertex],
        max_len_mm: Option<f64>,
    ) -> Result<RoutePath, RouteFailure> {
        S2_INVOCATIONS.set(S2_INVOCATIONS.get() + 1);
        let local = Search {
            deadline: self.deadline.min(Instant::now() + S2_TIME_LIMIT),
            ..*self
        };
        local.find_path(from, to, max_len_mm, Mode::S2, false)
    }

    /// One Fast search only. Probes must not escalate into full routing work.
    pub fn wire_fast(&self, from: &[Vertex], to: &[Vertex]) -> Result<RoutePath, RouteFailure> {
        self.find_path(from, to, None, Mode::S1, true)
    }

    fn find_path(
        &self,
        from: &[Vertex],
        to: &[Vertex],
        bound: Option<f64>,
        mode: Mode,
        fast_only: bool,
    ) -> Result<RoutePath, RouteFailure> {
        use FailureCode::*;
        let mut progress = Progress::default();
        let invalid = if Instant::now() >= self.deadline {
            Some(Deadline)
        } else if self.layers.is_empty() {
            Some(LayerPolicyBlocked)
        } else if from.is_empty() || to.is_empty() {
            Some(NoLegalContact)
        } else if self.via_limit == 0 && !from.iter().any(|v| to.iter().any(|w| v.1 == w.1)) {
            Some(ViaBudgetExhausted)
        } else {
            None
        };
        if let Some(code) = invalid {
            return Err(self.failure(code, progress));
        }
        let prices = self.routing_prices();
        let mut code;
        let mut tier = Tier::Fast;
        let mut focused = false;
        loop {
            if Instant::now() >= self.deadline {
                code = Deadline;
                break;
            }
            let focus = if mode == Mode::S2 {
                Some(to[0].0)
            } else if focused {
                progress.closest.map(|(_, (p, _))| p)
            } else {
                None
            };
            let mut graph = UnifiedNeighborProvider::new(self, from, to, focus);
            progress.metrics.anchor_count += graph.len();
            if Instant::now() >= self.deadline {
                code = Deadline;
                break;
            }
            if graph.targets.is_empty() {
                code = if graph.truncated {
                    AnchorLimit
                } else {
                    NoTargetNode
                };
                if focused || mode == Mode::S2 {
                    break;
                }
                focused = true;
                continue;
            }
            let mut arena = SearchArena {
                tier,
                ..Default::default()
            };
            let result = self.run(&prices, &mut graph, mode, bound, &mut progress, &mut arena);
            progress.metrics.peak_labels = progress.metrics.peak_labels.max(arena.labels.len());
            match result {
                Ok((vertices, unsmoothed)) => {
                    return Ok(RoutePath {
                        vertices,
                        unsmoothed,
                        metrics: progress.metrics,
                    })
                }
                Err(_) if mode == Mode::S2 && arena.label_truncated => {
                    code = LabelTruncated;
                    break;
                }
                Err(Deadline) => {
                    code = Deadline;
                    break;
                }
                Err(c @ (NodeLimit | LabelTruncated)) => code = c,
                Err(c) => code = if graph.truncated { AnchorLimit } else { c },
            }
            if fast_only || mode == Mode::S2 || Instant::now() >= self.deadline {
                break;
            }
            if let Some(next) = tier.escalate(code) {
                tier = next;
                BUDGET_ESCALATIONS.set(BUDGET_ESCALATIONS.get() + 1);
            } else if focused {
                break;
            }
            if mode == Mode::S1 {
                progress.metrics.s1_fallbacks += 1;
            }
            focused = true;
        }
        Err(self.failure(code, progress))
    }

    fn run(
        &self,
        prices: &RoutingPrices<'_>,
        graph: &mut UnifiedNeighborProvider,
        mode: Mode,
        bound: Option<f64>,
        progress: &mut Progress,
        arena: &mut SearchArena,
    ) -> Result<(Vec<Vertex>, Vec<Vertex>), FailureCode> {
        use FailureCode::*;
        let net = self.world.bind(self.net);
        let to: Vec<Vertex> = graph.targets.values().flatten().copied().collect();
        let heuristic = |(p, l): Vertex| {
            to.iter()
                .map(|&(b, k)| {
                    let x = (p.0 - b.0).abs();
                    let y = (p.1 - b.1).abs();
                    x.max(y) + 0.414 * x.min(y) + if l == k || bound.is_some() { 0. } else { 1.4 }
                })
                .fold(f64::INFINITY, f64::min)
        };
        let factor = self.world.present_factor.unwrap_or_default();
        let track_probe = |l, a, b| {
            let check = |x, y| {
                self.world
                    .validate_track_negotiable(net, l, x, y, self.rule.width)
            };
            let (ok, _, rent) = check(a, b);
            if !ok || (a == rounded(a) && b == rounded(b)) {
                return (ok, rent);
            }
            let (ok, _, quantized) = check(rounded(a), rounded(b));
            (ok, rent.max(quantized))
        };
        let track_rent = |l, a, b, bend: Option<Pt>| {
            if factor == 0. {
                return 0.;
            }
            factor
                * match bend {
                    Some(c) => track_probe(l, a, c).1 + track_probe(l, c, b).1,
                    None => track_probe(l, a, b).1,
                }
        };
        for &node in &graph.starts {
            let seed = graph.seeds.get(&node).map(|&(_, e)| e);
            let length = seed.map_or(0., |e| e.length);
            if mode != Mode::S2 && arena.labels.len() >= arena.tier.limits().1 {
                return Err(LabelTruncated);
            }
            arena.push(
                Label {
                    node,
                    parent: None,
                    incoming_bend: seed.and_then(|e| e.bend),
                    heading: seed.map_or(NONE, |e| e.end),
                    vias_used: 0,
                    phys_len: length,
                    cost: graph.seeds.get(&node).map_or(length, |&(a, e)| {
                        let (b, l) = graph.vertex(node);
                        if mode == Mode::Shortest {
                            length
                        } else {
                            length * prices.passage_bias(a, b, l, prices.bias(a, l))
                                + track_rent(l, a, b, e.bend)
                        }
                    }),
                },
                mode,
                heuristic(graph.vertex(node)),
            );
        }
        let mut edges = Vec::with_capacity(48);
        let mut expanded = 0;
        let limit = if mode == Mode::S2 {
            S2_NODE_LIMIT
        } else if mode == Mode::S1 && self.world.negotiating_multiple_nets() {
            // Negotiation can retry at a different pitch on the next pass.
            // Bound each attempt without cutting the standalone Full tier.
            arena.tier.limits().0.min(32_000)
        } else {
            arena.tier.limits().0
        };
        let mut seeded = false;
        let mut via_blocked = false;
        let mut via_used = false;
        let mut length_pruned = false;
        while let Some((id, label)) = arena.pop() {
            if Instant::now() >= self.deadline {
                return Err(Deadline);
            }
            if expanded >= limit {
                return Err(NodeLimit);
            }
            expanded += 1;
            progress.metrics.expanded_nodes += 1;
            let (a, l) = graph.vertex(label.node);
            let closest = to
                .iter()
                .map(|&(b, _)| distance(a, b))
                .fold(f64::INFINITY, f64::min);
            if progress.closest.is_none_or(|(d, _)| d > closest) {
                progress.closest = Some((closest, (a, l)))
            }
            if (label.parent.is_none() || graph.target(label.node)) && !graph.legal(l, a, a) {
                if progress.probes.len() < 24 {
                    progress.probes.push((a, a, l))
                }
                continue;
            }
            if graph.target(label.node) {
                let points = arena.path(id, graph);
                let protected = graph.protected_indices(&points);
                let mut path =
                    smooth_protected(&points, &protected, |l, a, b| graph.legal(l, a, b), 1.5);
                let raw = crate::length_budget::coalesce(points, &protected);
                // A purely geometric shortcut can undo the negotiated detour.
                // Both paths retain the same vias and protected vertices.
                let rent = |path: &[Vertex]| {
                    path.windows(2)
                        .filter(|w| w[0].1 == w[1].1)
                        .map(|w| track_rent(w[0].1, w[0].0, w[1].0, None))
                        .sum::<f64>()
                };
                if mode != Mode::Shortest
                    && (rent(&path) > rent(&raw)
                        || (self.world.congestion.is_some()
                            && prices.passage_cost(&path)
                                > prices.passage_cost(&raw) * 1.25 + 0.25))
                {
                    path = raw.clone();
                }
                if Instant::now() >= self.deadline {
                    return Err(Deadline);
                }
                if self.separated(&path) {
                    return Ok((path, raw));
                }
                via_blocked = true;
                continue;
            }
            let bias = if mode == Mode::Shortest {
                1.
            } else {
                prices.bias(a, l)
            };
            graph.neighbors(
                label.node,
                label.vias_used < u16::MAX && (label.vias_used as usize) < self.via_limit,
                &mut edges,
            );
            let mut via_ok = None;
            for edge in &edges {
                let (b, k) = graph.vertex(edge.next);
                let via = l != k;
                let phys_len = label.phys_len + edge.length;
                let epsilon = if mode == Mode::S2 { 1e-9 } else { 1e-8 };
                if bound.is_some_and(|max| phys_len + heuristic((b, k)) > max + epsilon) {
                    length_pruned = true;
                    continue;
                }
                // All modes reject acute turns. Shortest must still rank
                // feasible labels by physical length alone for dominance.
                let Some(turn) = turn_cost(label.heading, edge.start) else {
                    continue;
                };
                let cost = if mode == Mode::Shortest {
                    edge.length
                } else if via {
                    1.6 * (1.
                        + prices
                            .congestion
                            .as_ref()
                            .map_or(0., |map| map.penalty_fast(a, None)))
                } else {
                    let cost = |p, q| self.world.cost(net, l, p, q, self.rule.width);
                    turn + if let Some(c) = edge.bend {
                        distance(a, c) * prices.passage_bias(a, c, l, bias) * cost(a, c)
                            + distance(c, b)
                                * prices.passage_bias(c, b, l, prices.bias(c, l))
                                * cost(c, b)
                            + TURN_COST
                    } else {
                        edge.length * prices.passage_bias(a, b, l, bias) * cost(a, b)
                    }
                };
                let mut next = Label {
                    node: edge.next,
                    parent: Some(id),
                    incoming_bend: edge.bend,
                    heading: if !via && edge.end == NONE {
                        label.heading
                    } else {
                        edge.end
                    },
                    vias_used: label.vias_used + via as u16,
                    phys_len,
                    cost: label.cost + cost,
                };
                // Turn penalties affect queue order only. Never discard a
                // different heading because another arrival is cheaper.
                if arena.dominated(next, mode) {
                    continue;
                }
                if via {
                    let (ok, rent) = *via_ok.get_or_insert_with(|| {
                        if self.world.present_factor.is_none() {
                            let check = |p| {
                                self.world
                                    .validate_via(net, p, self.rule.diameter, self.rule.drill)
                            };
                            return (check(a) && (a == rounded(a) || check(rounded(a))), 0.);
                        }
                        let check = |p| {
                            self.world.validate_via_negotiable(
                                net,
                                p,
                                self.rule.diameter,
                                self.rule.drill,
                            )
                        };
                        let (ok, _, rent) = check(a);
                        if !ok || a == rounded(a) {
                            return (ok, rent);
                        }
                        let (ok, _, quantized) = check(rounded(a));
                        (ok, rent.max(quantized))
                    });
                    if !ok {
                        via_blocked = true;
                        continue;
                    }
                    if mode != Mode::Shortest {
                        next.cost += factor * rent;
                    }
                    via_used = true;
                } else if matches!(
                    (label.node, edge.next),
                    (NodeId::Grid { .. }, NodeId::Grid { .. })
                ) {
                    let (ok, rent) = if self.world.present_factor.is_some() {
                        track_probe(l, a, b)
                    } else {
                        (graph.legal(l, a, b), 0.)
                    };
                    if !ok {
                        if progress.probes.len() < 24 {
                            progress.probes.push((a, b, l))
                        }
                        continue;
                    }
                    if mode != Mode::Shortest {
                        next.cost += factor * rent;
                    }
                } else if mode != Mode::Shortest {
                    next.cost += track_rent(l, a, b, edge.bend);
                }
                if factor > 0. && mode == Mode::S2 && arena.dominated(next, mode) {
                    continue;
                }
                seeded = true;
                if mode != Mode::S2 && arena.labels.len() >= arena.tier.limits().1 {
                    return Err(LabelTruncated);
                }
                arena.push(next, mode, heuristic((b, k)));
            }
            if !seeded && progress.probes.len() < 24 {
                progress.probes.push((a, a, l))
            }
        }
        // A bounded search miss is neither a missing grid seed nor proof
        // of a violated length constraint. Only the graph view can decide.
        Err(if length_pruned {
            OpenSetExhausted
        } else if !seeded {
            NoGridSeed
        } else if via_blocked && !via_used {
            ViaSiteBlocked
        } else {
            OpenSetExhausted
        })
    }
}
#[test]
fn detours() {
    let r = serde_json::json!({"board":{"active_copper_layers":[1],"geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[10,0],[10,10],[0,10],[0,0]]},{"kind":"keepout","prohibit_types":["TRACK"],"outer_ring_mm":[[4,3],[6,3],[6,7],[4,7],[4,3]]}]}});
    let w = World::new(&r);
    let search = Search {
        world: &w,
        net: "A",
        rule: rule(&r, "A"),
        layers: &[1],
        pitch: 0.2,
        deadline: Instant::now() + std::time::Duration::from_secs(5),
        prices: &[],
        hint: None,
        via_limit: 0,
    };
    let path = search.wire(&[((2., 5.), 1)], &[((8., 5.), 1)]).unwrap();
    assert!(path.vertices.iter().any(|&(p, _)| (p.1 - 5.).abs() > 2.));
}

#[cfg(test)]
mod regressions {
    use super::*;
    use serde_json::json;

    #[test]
    fn turns_wrap_and_reject_acute_or_reversed_edges() {
        for h in 0..8 {
            assert_eq!(turn_cost(h, NONE), Some(0.));
            assert_eq!(turn_cost(NONE, h), Some(0.));
            assert_eq!(turn_cost(h, h), Some(0.));
            for d in [1, 7] {
                assert_eq!(turn_cost(h, (h + d) % 8), Some(TURN_COST));
            }
            for d in [2, 6] {
                assert_eq!(turn_cost(h, (h + d) % 8), Some(6. * TURN_COST));
            }
            for d in 3..=5 {
                assert_eq!(turn_cost(h, (h + d) % 8), None);
            }
        }
    }

    fn search(w: &World) -> Search<'_> {
        Search {
            world: w,
            net: "A",
            rule: rule(&Value::Null, "A"),
            layers: &[1],
            pitch: 0.2,
            deadline: Instant::now() + std::time::Duration::from_secs(5),
            prices: &[],
            hint: None,
            via_limit: 0,
        }
    }
    #[test]
    fn negotiated_search_yields_corridor_when_present_cost_rises() {
        let mut w = World::new(&json!({"board":{"active_copper_layers":[1]}}));
        w.begin_negotiation(&["B".into()].into());
        w.add_track(
            &json!({"net":"B","layer_id":1,"start_x_mm":3.,"start_y_mm":-1.,
            "end_x_mm":3.,"end_y_mm":1.,"width_mm":0.2}),
        );
        let crosses = |world: &World| {
            let path = search(world)
                .wire(&[((0., 0.), 1)], &[((6., 0.), 1)])
                .unwrap();
            path.vertices.windows(2).any(|edge| {
                world
                    .validate_track_negotiable(world.bind("A"), 1, edge[0].0, edge[1].0, 0.2)
                    .1
                    > 0
            })
        };
        assert!(crosses(&w.relaxed()));
        w.present_factor = Some(100.);
        assert!(!crosses(&w));
    }
    #[test]
    fn explicit_layer_price_diverts_only_that_layer() {
        let req = json!({"board":{"active_copper_layers":[1,2]},
            "channel_regions":{"east":{"min_x_mm":0,"min_y_mm":0,"max_x_mm":7,"max_y_mm":4}},
            "channel_region_layers":{"east":1},
            "channel_prices":{"east":4.},"channel_loads":[{"edge_id":"east","layer_ids":[1,2]}]});
        let w = World::new(&req);
        let p = prices(&req);
        let s = Search {
            prices: &p,
            layers: &[1, 2],
            ..search(&w)
        };
        assert_eq!(s.routing_prices().bias((2., 1.), 1), 5.);
        assert_eq!(s.routing_prices().bias((2., 1.), 2), 1.);
        let route = s
            .wire(
                &[((1., 1.), 1), ((1., 1.), 2)],
                &[((6., 1.), 1), ((6., 1.), 2)],
            )
            .unwrap();
        assert!(route.vertices.iter().all(|v| v.1 == 2));
    }
    #[test]
    fn physical_retry_uses_two_vias_and_prunes_shorter_budget() {
        let w = World::new(&json!({"board":{"active_copper_layers":[1,2],
          "geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[8,0],[8,6],[0,6]]},
          {"kind":"keepout","layer_ids":[1],"prohibit_types":["TRACK","VIA"],
          "outer_ring_mm":[[3,2],[5,2],[5,4],[3,4]]}]}}));
        let s = Search {
            prices: &[([0., 0., 8., 6.], Some(2), 4.)],
            layers: &[1, 2],
            via_limit: 2,
            ..search(&w)
        };
        let (a, b) = ([((1., 3.), 1)], [((7., 3.), 1)]);
        let len = |path: &[Vertex]| {
            path.windows(2)
                .map(|e| distance(e[0].0, e[1].0))
                .sum::<f64>()
        };
        assert!(len(&s.wire(&a, &b).unwrap().vertices) > 6.01);
        let route = s.wire_bounded(&a, &b, 6.).unwrap();
        assert!(len(&route.unsmoothed) <= 6.000001);
        assert_eq!(
            route
                .vertices
                .windows(2)
                .filter(|e| e[0].1 != e[1].1)
                .count(),
            2
        );
        assert!(s.wire_bounded(&a, &b, 5.99).is_err());
    }
    #[test]
    fn s2_tradeoff_between_four_via_shortcut_and_long_planar_detour() {
        let w = World::new(&json!({"board":{"active_copper_layers":[1,2],
          "geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[8,0],[8,6],[0,6]]},
          {"kind":"keepout","layer_ids":[1],"prohibit_types":["TRACK","VIA"],
          "outer_ring_mm":[[2.4,2],[2.8,2],[2.8,4],[2.4,4]]},
          {"kind":"keepout","layer_ids":[1],"prohibit_types":["TRACK","VIA"],
          "outer_ring_mm":[[5.2,2],[5.6,2],[5.6,4],[5.2,4]]},
          {"kind":"keepout","layer_ids":[2],"prohibit_types":["TRACK","VIA"],
          "outer_ring_mm":[[3.8,2.8],[4.2,2.8],[4.2,3.2],[3.8,3.2]]}]}}));
        let s = Search {
            layers: &[1, 2],
            via_limit: 2,
            ..search(&w)
        };
        let (from, to) = ([((1., 3.), 1)], [((7., 3.), 1)]);
        let length = |path: &RoutePath| {
            path.vertices
                .windows(2)
                .map(|e| distance(e[0].0, e[1].0))
                .sum::<f64>()
        };
        let count = |path: &RoutePath| {
            path.vertices
                .windows(2)
                .filter(|e| e[0].1 != e[1].1)
                .count()
        };
        let bound = 6.55;
        let cheap = s.wire(&from, &to).unwrap();
        assert!(length(&cheap) > bound, "{cheap:?}");
        let shortest = Search { via_limit: 4, ..s }
            .wire_bounded(&from, &to, bound)
            .unwrap();
        assert_eq!(count(&shortest), 4, "{shortest:?}");
        let feasible = s.wire_s2(&from, &to, Some(bound)).unwrap();
        assert_eq!(count(&feasible), 2);
        assert!(length(&shortest) < length(&feasible) && length(&feasible) <= bound);
        assert!(feasible.metrics.peak_labels <= S2_LABEL_LIMIT);
        assert!(feasible.metrics.expanded_nodes <= S2_NODE_LIMIT);
    }

    #[test]
    fn s2_frontier_is_per_heading_and_retires_dominated_labels() {
        let mut arena = SearchArena::default();
        let label = Label {
            node: NodeId::Anchor(0),
            parent: None,
            incoming_bend: None,
            heading: 0,
            vias_used: 0,
            phys_len: 5.,
            cost: 5.,
        };
        for i in 0..5 {
            let trade = Label {
                cost: 5. + i as f64,
                phys_len: 5. - i as f64,
                ..label
            };
            assert!(!arena.dominated(trade, Mode::S2));
            arena.push(trade, Mode::S2, 0.);
        }
        assert!(arena.label_truncated);
        assert_eq!(arena.labels.len(), 4);
        let other = Label {
            heading: 1,
            ..label
        };
        assert!(!arena.dominated(other, Mode::S2));
        arena.push(other, Mode::S2, 0.);
        assert!(arena.dominated(
            Label {
                vias_used: 1,
                ..label
            },
            Mode::S2
        ));
        arena.push(
            Label {
                phys_len: 1.,
                ..label
            },
            Mode::S2,
            0.,
        );
        assert_eq!(arena.pareto[&(label.node, label.heading)].len(), 1);
        assert_eq!(std::iter::from_fn(|| arena.pop()).count(), 2);
    }

    #[test]
    fn s2_respects_deadlines_and_budget_failures() {
        let w = World::new(&json!({"board":{"active_copper_layers":[1,2]}}));
        let s = Search {
            layers: &[1, 2],
            ..search(&w)
        };
        let from = [((1., 1.), 1)];
        let to = [((2., 1.), 2)];
        let err = s.wire_s2(&from, &to, None).unwrap_err();
        assert_eq!(err.code, FailureCode::ViaBudgetExhausted);
        let expired = Search {
            via_limit: 1,
            deadline: Instant::now(),
            ..s
        };
        let err = expired.wire_s2(&from, &to, Some(1.)).unwrap_err();
        assert_eq!(err.code, FailureCode::Deadline);
        assert_eq!(err.expanded_nodes, 0);
        assert_eq!(err.solve_status, SolveStatus::BudgetExhausted);
    }

    #[test]
    fn s2_truncation_takes_precedence_over_exhaustion() {
        let w = World::new(&json!({"board":{"active_copper_layers":[1],
          "geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[8,0],[8,4],[0,4]]},
          {"kind":"keepout","prohibit_types":["TRACK","VIA"],
          "outer_ring_mm":[[5,0],[6,0],[6,4],[5,4]]}]}}));
        // Increasing detour heights trade extra length for lower channel price.
        let prices: Vec<_> = (0..6)
            .map(|k| ([0., 0., 3., 1.1 + 0.2 * k as f64], None, 0.5))
            .collect();
        let s = Search {
            prices: &prices,
            ..search(&w)
        };
        let failure = s
            .wire_s2(&[((1., 1.), 1)], &[((7., 1.), 1)], None)
            .unwrap_err();
        assert_eq!(failure.code, FailureCode::LabelTruncated);
        assert_eq!(failure.solve_status, SolveStatus::CandidateTruncated);
        assert!(failure.metrics.peak_labels < S2_LABEL_LIMIT);
    }

    #[test]
    fn large_trees_leave_space_for_target_anchors() {
        let w = World::new(&json!({"board":{"active_copper_layers":[1,2]}}));
        let s = Search {
            layers: &[1, 2],
            via_limit: 2,
            ..search(&w)
        };
        let tree: Vec<_> = (0..1000).map(|i| ((i as f64 * 0.1, 1.), 1)).collect();
        let target = [((3.53, 2.017), 1)];
        let graph = UnifiedNeighborProvider::new(&s, &tree, &target, None);
        assert!(!graph.truncated);
        assert!(graph.seeds.len() >= 500);
        assert!(graph
            .starts
            .iter()
            .any(|&node| graph.vertex(node).0 .0 > 99.));
        let path = s.wire(&tree, &target).unwrap();
        assert_eq!(path.vertices.last(), Some(&target[0]));
        assert!(path.metrics.anchor_count <= 48);
    }
    #[test]
    fn tree_seed_reaches_past_blocked_contacts_without_losing_exact_tap() {
        let w = World::new(
            &json!({"board":{"active_copper_layers":[1],"geometry_regions":[
                {"kind":"board_outline","outer_ring_mm":[[0,0],[50,0],[50,6],[0,6]]},
                {"kind":"keepout","prohibit_types":["track"],"outer_ring_mm":[[19,0],[20,0],[20,6],[19,6]]}
            ]}}),
        );
        let s = Search {
            via_limit: 5,
            ..search(&w)
        };
        let mut tree: Vec<_> = (0..14).map(|i| ((1. + i as f64 * 1.3, 3.), 1)).collect();
        let tap = ((45.93, 3.02), 1);
        tree.push(tap);
        let target = [((20.5, 3.), 1)];
        let graph = UnifiedNeighborProvider::new(&s, &tree, &target, None);
        assert!(!graph
            .starts
            .iter()
            .any(|&n| matches!(n, NodeId::Anchor(_)) && graph.vertex(n) == tap));
        let path = s.wire(&tree, &target).unwrap();
        assert_eq!(path.vertices.first(), Some(&tap));
        assert_eq!(path.vertices.last(), Some(&target[0]));
    }
    #[test]
    fn unconstrained_blocked_target_has_bounded_focus_retry() {
        let w = World::new(
            &json!({"board":{"active_copper_layers":[1],"geometry_regions":[
                {"kind":"keepout","prohibit_types":["track"],"outer_ring_mm":[[3,3],[5,3],[5,5],[3,5]]}
            ]}}),
        );
        let s = Search {
            via_limit: 5,
            ..search(&w)
        };
        take_budget_escalations();
        let from = [((1., 4.), 1)];
        let to = [((4., 4.), 1)];
        let probe = s.wire_fast(&from, &to).unwrap_err();
        assert_eq!(probe.code, FailureCode::NodeLimit);
        assert_eq!(probe.expanded_nodes, Tier::Fast.limits().0);
        assert_eq!(take_budget_escalations(), 0);
        let failure = s.wire(&from, &to).unwrap_err();
        assert_eq!(failure.code, FailureCode::NodeLimit);
        assert_eq!(failure.expanded_nodes, 8_000 + 25_000 + 80_000);
        assert_eq!(take_budget_escalations(), 2);
        assert_eq!(failure.code.status(), SolveStatus::BudgetExhausted);
    }
    #[test]
    fn only_resource_caps_escalate() {
        use FailureCode::*;
        for code in [NodeLimit, LabelTruncated] {
            assert_eq!(Tier::Fast.escalate(code), Some(Tier::Rescue));
            assert_eq!(Tier::Rescue.escalate(code), Some(Tier::Full));
            assert_eq!(Tier::Full.escalate(code), None);
        }
        for code in [Deadline, NoLegalContact, AnchorLimit, OpenSetExhausted] {
            assert_eq!(Tier::Fast.escalate(code), None);
        }
    }
    #[test]
    fn feasibility_keeps_expensive_resource_alternatives_beyond_s2_bucket() {
        let mut arena = SearchArena::default();
        for used in (0..=S2_BUCKET_SIZE + 1).rev() {
            let label = Label {
                node: NodeId::Anchor(7),
                heading: 1,
                cost: 100. * (S2_BUCKET_SIZE + 1 - used) as f64,
                vias_used: used as u16,
                phys_len: 1.,
                incoming_bend: None,
                parent: None,
            };
            assert!(!arena.dominated(label, Mode::S1));
            arena.push(label, Mode::S1, 0.);
        }
        assert!(!arena.label_truncated);
        assert_eq!(arena.best.len(), S2_BUCKET_SIZE + 2);
    }
    #[test]
    fn heading_trap_keeps_the_straight_continuation() {
        let mut arena = SearchArena::default();
        let turning = Label {
            node: NodeId::Anchor(7),
            heading: 1,
            cost: 2.,
            vias_used: 5,
            phys_len: 2.,
            incoming_bend: None,
            parent: None,
        };
        let straight = Label {
            heading: 2,
            cost: 2.04,
            ..turning
        };
        arena.push(turning, Mode::S1, 0.);
        assert!(!arena.dominated(straight, Mode::S1));
        arena.push(straight, Mode::S1, 0.);
        let continuation = std::iter::from_fn(|| arena.pop())
            .map(|(_, l)| {
                l.cost
                    + if l.heading == straight.heading {
                        0.
                    } else {
                        TURN_COST
                    }
            })
            .reduce(f64::min);
        assert_eq!(continuation, Some(straight.cost));
    }

    #[test]
    fn five_via_trap_retries_with_resource_labels() {
        // An inexpensive start on the other side consumes a via before
        // the first wall. Five more switches are mandatory beyond it.
        let mut regions = vec![json!({"kind":"board_outline",
            "outer_ring_mm":[[0,0],[22,0],[22,1.2],[0,1.2]]})];
        for i in 0..6 {
            let x = 4 + i * 3;
            regions.push(json!({"kind":"keepout","layer_ids":[2-i%2],
                "prohibit_types":["track","via"],
                "outer_ring_mm":[[x,0],[x+1,0],[x+1,1.2],[x,1.2]]}));
        }
        let w =
            World::new(&json!({"board":{"active_copper_layers":[1,2],"geometry_regions":regions}}));
        let s = Search {
            layers: &[1, 2],
            prices: &[([0., 0., 3., 1.2], Some(1), 4.)],
            via_limit: 5,
            ..search(&w)
        };
        let from = [((1., 0.6), 1), ((1., 0.6), 2)];
        let path = s.wire(&from, &[((21., 0.6), 2)]).unwrap();
        assert_eq!(path.metrics.s1_fallbacks, 1);
        assert_eq!(path.vertices.first(), Some(&from[0]));
        assert_eq!(
            path.vertices
                .windows(2)
                .filter(|p| p[0].1 != p[1].1)
                .count(),
            5
        );
    }

    #[test]
    fn f12_resource_labels_and_stale_heap() {
        let mut arena = SearchArena::default();
        let label = Label {
            node: NodeId::Anchor(3),
            parent: None,
            heading: 1,
            incoming_bend: None,
            vias_used: 2,
            phys_len: 4.,
            cost: 4.,
        };
        arena.push(label, Mode::S1, 0.);
        let low_via = Label {
            vias_used: 0,
            cost: 12.,
            ..label
        };
        assert!(!arena.dominated(low_via, Mode::S1));
        arena.push(low_via, Mode::S1, 0.);
        assert!(arena.dominated(
            Label {
                vias_used: 1,
                cost: 13.,
                ..label
            },
            Mode::S1
        ));
        let turn = Label {
            heading: 3,
            cost: 7.,
            ..label
        };
        assert!(!arena.dominated(turn, Mode::S1));
        arena.push(turn, Mode::S1, 0.);
        // An already queued child still traces to its original predecessor.
        let child = Label {
            node: NodeId::Anchor(4),
            parent: Some(LabelId(0)),
            cost: 5.,
            ..label
        };
        arena.push(child, Mode::S1, 0.);
        arena.push(Label { cost: 3., ..label }, Mode::S1, 4.);
        let (_, first) = arena.pop().unwrap();
        assert_eq!(first.parent, Some(LabelId(0)));
        assert_eq!(arena.labels[first.parent.unwrap().0].cost, 4.);
        let feasible = std::iter::from_fn(|| arena.pop())
            .find(|(_, l)| l.vias_used + 1 <= 2)
            .unwrap();
        assert_eq!(feasible.1.cost, 12.);
    }
    #[test]
    fn f12_spend_only_via_after_expensive_section() {
        // A free second-layer start can cross the expensive region at low
        // cost, but must switch back before its wall. The last wall still
        // needs one via. Only the costly first-layer start can get through.
        let w = World::new(
            &json!({"board":{"active_copper_layers":[1,2],"geometry_regions":[
                {"kind":"board_outline","outer_ring_mm":[[0,0],[10,0],[10,1.2],[0,1.2]]},
                {"kind":"keepout","layer_ids":[2],"prohibit_types":["track","via"],"outer_ring_mm":[[4,0],[5,0],[5,1.2],[4,1.2]]},
                {"kind":"keepout","layer_ids":[1],"prohibit_types":["track","via"],"outer_ring_mm":[[7,0],[8,0],[8,1.2],[7,1.2]]}
            ]}}),
        );
        let s = Search {
            layers: &[1, 2],
            prices: &[([0., 0., 3., 1.2], Some(1), 4.)],
            via_limit: 1,
            ..search(&w)
        };
        let from = [((1., 0.6), 1), ((1., 0.6), 2)];
        let goal = [((9., 0.6), 2)];
        let path = s.wire(&from, &goal).unwrap().vertices;
        assert_eq!(path.first(), Some(&from[0]));
        assert_eq!(path.last(), Some(&goal[0]));
        let changes: Vec<_> = path.windows(2).filter(|p| p[0].1 != p[1].1).collect();
        assert_eq!(changes.len(), 1);
        assert!((5.0..7.0).contains(&changes[0][0].0 .0));
    }
    #[test]
    fn f12_multiple_targets_in_one_cell_and_layer_prices() {
        let req = json!({"board":{"active_copper_layers":[1,2]},
            "channel_regions":{"e":{"min_x_mm":0,"min_y_mm":0,"max_x_mm":4,"max_y_mm":5}},
            "channel_prices":{"e":2.},"channel_loads":[{"edge_id":"e","layer_ids":[2]}]});
        let w = World::new(&req);
        let p = prices(&req);
        let s = Search {
            prices: &p,
            ..search(&w)
        };
        assert_eq!(s.routing_prices().bias((1., 2.), 1), 1.);
        assert_eq!(s.routing_prices().bias((1., 2.), 2), 3.);
        let from = [((1., 1.), 1)];
        let goals = [((1.95, 1.), 1), ((2.05, 1.), 1)];
        let g = UnifiedNeighborProvider::new(&s, &from, &goals, None);
        assert_eq!(g.targets.len(), 1);
        assert_eq!(g.targets.values().next().unwrap().len(), 2);
        for order in [goals, [goals[1], goals[0]]] {
            assert_eq!(
                s.wire(&from, &order).unwrap().vertices.last(),
                Some(&goals[0])
            );
        }
    }
    #[test]
    fn f21_subgrid_channel_requires_compound_edge_and_grid_reentry() {
        let req = json!({"board":{"active_copper_layers":[1],"geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[12,0],[12,4],[0,4]]}]}});
        let mut w = World::new(&req);
        for (id, y) in [("left", 0.747), ("right", 1.453)] {
            w.add_track(&json!({"id":id,"layer_id":1,"net":id,"start_x_mm":0.,"start_y_mm":y,"end_x_mm":2.5,"end_y_mm":y,"width_mm":0.2}));
        }
        let s = search(&w);
        let from = [((0.8, 1.101), 1)];
        let to = [((9.4, 2.4), 1)];
        let mut graph = UnifiedNeighborProvider::new(&s, &from, &to, Some(from[0].0));
        let mut edges = vec![];
        graph.neighbors(graph.starts[0], false, &mut edges);
        assert!(!edges.is_empty());
        assert!(edges
            .iter()
            .all(|e| matches!(e.next, NodeId::Anchor(_)) && e.bend.is_some()));
        let exit = edges
            .iter()
            .find(|e| graph.vertex(e.next).0 == (2.5, 1.1))
            .unwrap()
            .next;
        graph.neighbors(exit, false, &mut edges);
        assert!(edges
            .iter()
            .any(|e| matches!(e.next, NodeId::Grid { .. }) && e.length >= 0.6));
        let path = s.wire(&from, &to).unwrap();
        assert!(path.metrics.anchor_count > 4);
        // Reverse the narrow channel: there is no legal grid point next
        // to the terminal. A target-side event must complete this route.
        let reverse = s.wire(&to, &from).unwrap();
        assert_eq!(reverse.vertices.last(), Some(&from[0]));
        for pair in path.vertices.windows(2) {
            let (a, b) = (rounded(pair[0].0), rounded(pair[1].0));
            let (x, y) = ((a.0 - b.0).abs(), (a.1 - b.1).abs());
            assert!(x.min(y) < 1e-8 || (x - y).abs() < 1e-8);
            assert!(w.track("A", 1, a, b, s.rule.width));
        }
    }
    #[test]
    fn f21_narrower_than_clearance_reports_real_walls() {
        let w0 = World::new(
            &json!({"board":{"active_copper_layers":[1],"geometry_regions":[
                {"kind":"route_keepin","outer_ring_mm":[[4.,3.537],[8.,3.537],[8.,4.537],[4.,4.537]]}
            ]}}),
        );
        for delta in [0.003, -0.003] {
            let mut w = w0.clone();
            for (id, y) in [
                ("north", 4.037 + 0.35 + delta),
                ("south", 4.037 - 0.35 - delta),
            ] {
                w.add_track(
                    &json!({"id":id,"layer_id":1,"net":id,"start_x_mm":5.3,"start_y_mm":y,
                                    "end_x_mm":6.7,"end_y_mm":y,"width_mm":0.2}),
                );
            }
            let s = Search {
                pitch: 0.15,
                ..search(&w)
            };
            let result = s.wire(&[((4.3, 3.87), 1)], &[((7.7, 4.21), 1)]);
            if delta < 0. {
                let err = result.unwrap_err();
                assert!(err
                    .top_blockers
                    .iter()
                    .any(|b| b.gap_mm > 0. && matches!(b.object_id.as_str(), "north" | "south")));
            } else {
                let path = result.unwrap();
                assert!(path.vertices.windows(2).all(|e| w.track(
                    "A",
                    1,
                    rounded(e[0].0),
                    rounded(e[1].0),
                    0.2
                )));
            }
        }
    }
    #[test]
    fn i8_failures_are_not_proofs() {
        use FailureCode::*;
        let mut w = World::new(&json!({"board":{"active_copper_layers":[1]}}));
        w.add_track(&json!({"id":"bar","layer_id":1,"net":"other","start_x_mm":0.,"start_y_mm":1.,"end_x_mm":2.,"end_y_mm":1.,"width_mm":0.2}));
        let s = search(&w);
        for code in [
            Deadline,
            LabelTruncated,
            NodeLimit,
            AnchorLimit,
            ReservationConflict,
            UnknownRule,
        ] {
            let f = serde_json::to_string(&s.failure(code, Progress::default())).unwrap();
            assert!(!f.contains("infeasible_proven") && !f.contains("CAPACITY_CUT_PROOF"))
        }
        let err = s.wire(&[((1., 1.), 1)], &[((3., 1.), 1)]).unwrap_err();
        assert_eq!(err.top_blockers[0].object_id, "bar");
        assert!(err.min_margin_mm.unwrap() < 0.);
    }
}
