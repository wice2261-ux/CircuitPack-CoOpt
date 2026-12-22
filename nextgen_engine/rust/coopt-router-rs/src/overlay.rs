//! Sparse, local geometry events over a board-fixed grid. Terminals are
//! anchors too: even two targets rounding to the same cell remain reachable.
use crate::{
    clearance::Net,
    geometry::{Bounds, Pt, Shape},
    pathfinder::Search,
    smooth::{distance, shortcuts, Vertex},
};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeId {
    Grid { ix: i32, iy: i32, layer: i64 },
    Anchor(u32),
}
pub const DIR: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
pub const NONE: u8 = 8;

fn heading(a: Pt, b: Pt) -> u8 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    if dx.abs().max(dy.abs()) < 1e-9 {
        return NONE;
    }
    let x = if dx.abs() < dy.abs() * 0.41421356 {
        0
    } else {
        dx.signum() as i32
    };
    let y = if dy.abs() < dx.abs() * 0.41421356 {
        0
    } else {
        dy.signum() as i32
    };
    DIR.iter().position(|&d| d == (x, y)).unwrap() as u8
}

#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub next: NodeId,
    pub bend: Option<Pt>,
    pub length: f64,
    pub start: u8,
    pub end: u8,
}

struct RegularGrid(f64);
impl RegularGrid {
    fn cell(&self, (p, layer): Vertex) -> NodeId {
        NodeId::Grid {
            ix: (p.0 / self.0).round() as i32,
            iy: (p.1 / self.0).round() as i32,
            layer,
        }
    }
    fn point(&self, x: i32, y: i32) -> Pt {
        (x as f64 * self.0, y as f64 * self.0)
    }
}

pub fn rounded((x, y): Pt) -> Pt {
    ((x * 1000.).round() / 1000., (y * 1000.).round() / 1000.)
}
type Key = (i64, i64, i64);
fn key(((x, y), l): Vertex) -> Key {
    ((x * 1e9).round() as i64, (y * 1e9).round() as i64, l)
}
pub(crate) fn projection(p: Pt, a: Pt, b: Pt) -> Pt {
    let (x, y) = (b.0 - a.0, b.1 - a.1);
    let t = (((p.0 - a.0) * x + (p.1 - a.1) * y) / (x * x + y * y).max(1e-24)).clamp(0., 1.);
    (a.0 + t * x, a.1 + t * y)
}

#[derive(Default)]
struct Access {
    start: bool,
    target: bool,
    event: bool,
    sources: Vec<String>,
}
#[derive(Default)]
struct LocalAnchorOverlay {
    vertices: Vec<Vertex>,
    sources: Vec<Vec<String>>,
    index: HashMap<Key, NodeId>,
    incoming: HashMap<NodeId, Vec<NodeId>>,
    links: HashMap<NodeId, Vec<Edge>>,
    nearby: Vec<NodeId>,
}

// Growing trees can have thousands of samples. Limit each side separately,
// so the tree cannot consume the opposite terminal's entire budget.
fn local_contacts(group: &[Vertex], other: &[Vertex], limit: usize, pitch: f64) -> Vec<Vertex> {
    if group.len() <= limit {
        return group.to_vec();
    }
    let mut scored: Vec<_> = group
        .iter()
        .map(|&v| {
            let d = other
                .iter()
                .map(|&(p, l)| distance(v.0, p) + if v.1 == l { 0. } else { 1.5 })
                .fold(f64::INFINITY, f64::min);
            (d, key(v), v)
        })
        .collect();
    scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    scored.dedup_by_key(|v| v.1);
    // Reserve the nearest contact on each layer, then round-robin over
    // spatial buckets in distance order before reusing a dense landing.
    let buckets = RegularGrid(6. * pitch);
    let mut layers = HashSet::new();
    let mut counts = HashMap::new();
    let mut ranked: Vec<_> = scored
        .into_iter()
        .map(|(_, _, v)| {
            let count = counts.entry(buckets.cell(v)).or_insert(0usize);
            *count += 1;
            (if layers.insert(v.1) { 0 } else { *count }, v)
        })
        .collect();
    ranked.sort_by_key(|&(rank, _)| rank);
    ranked.into_iter().take(limit).map(|(_, v)| v).collect()
}

const MAX_ANCHORS: usize = 128;
const EVENT_BUDGET: usize = 48;

pub struct UnifiedNeighborProvider<'s> {
    search: &'s Search<'s>,
    net: Net<'s>,
    grid: RegularGrid,
    local: LocalAnchorOverlay,
    pub starts: Vec<NodeId>,
    // A grid seed must retain its exact, legal connection to the tree.
    pub seeds: HashMap<NodeId, (Pt, Edge)>,
    pub targets: HashMap<NodeId, Vec<Vertex>>,
    pub truncated: bool,
    rings: i32,
}

// Closest features of two segments occur at endpoint projections (including
// the two ends of a parallel overlap). Offset both supports independently.
// The projected tangency points and midpoint give turns and channel events.
fn channel(a: Pt, b: Pt, r: f64, c: Pt, d: Pt, s: f64, pitch: f64, mut emit: impl FnMut(Pt)) {
    let pairs = [
        (a, projection(a, c, d)),
        (b, projection(b, c, d)),
        (projection(c, a, b), c),
        (projection(d, a, b), d),
    ];
    let min = pairs
        .iter()
        .map(|&(p, q)| distance(p, q))
        .fold(f64::INFINITY, f64::min);
    if min + 1e-8 < r + s || min > r + s + pitch * 2. || min < 1e-9 {
        return;
    }
    let mut first = None;
    for (p, q) in pairs {
        if distance(p, q) > min + 1e-8 {
            continue;
        }
        let at = |t: f64| (p.0 + (q.0 - p.0) * t / min, p.1 + (q.1 - p.1) * t / min);
        let m = at((min + r - s) * 0.5);
        emit(m);
        emit(at(r));
        emit(at(min - s));
        if let Some((x, y)) = first {
            emit(((m.0 + x) * 0.5, (m.1 + y) * 0.5))
        } else {
            first = Some(m)
        }
    }
}

fn events(
    search: &Search,
    from: &[Vertex],
    to: &[Vertex],
    focus: Pt,
    map: &mut BTreeMap<Key, Access>,
) -> bool {
    let mut truncated = false;
    let clearance = search.world.clearance(search.net);
    let reach = 12. * search.pitch + search.rule.width + clearance;
    let mut windows = vec![focus];
    for group in [to, from] {
        if let Some(&(p, _)) = group
            .iter()
            .min_by_key(|&&v| ((distance(v.0, focus) * 1e6) as i64, key(v)))
        {
            if windows.iter().all(|&w| distance(w, p) > reach * 0.5) {
                windows.push(p)
            }
        }
    }
    let max_events = map.len() + EVENT_BUDGET;
    for &origin in &windows {
        // Spend the local feature budget on the nearest terminal layers
        // before considering through routes on unrelated layers.
        let mut layers = search.layers.to_vec();
        layers.sort_by_cached_key(|&layer| {
            to.iter()
                .chain(from)
                .filter(|v| v.1 == layer)
                .map(|v| (distance(v.0, origin) * 1e6) as i64)
                .min()
                .unwrap_or(i64::MAX)
        });
        for (layer_index, layer) in layers.into_iter().enumerate() {
            let quota = (map.len() + 24).min(max_events);
            if map.len() >= max_events {
                return true;
            }
            // Only the failed frontier (or blocked terminal) needs extra
            // sub-grid sites. Keep ordinary channel events in every window.
            for via in [false, true] {
                if origin != focus
                    || search.world.density.is_none()
                    || search.world.present_factor.is_some()
                {
                    break;
                }
                if via && (layer_index != 0 || search.via_limit == 0 || search.layers.len() < 2) {
                    continue;
                }
                if std::time::Instant::now() >= search.deadline {
                    return true;
                }
                let grid = RegularGrid(search.pitch);
                let NodeId::Grid { ix, iy, .. } = grid.cell((origin, layer)) else {
                    unreachable!()
                };
                let net = search.world.bind(search.net);
                let open = |dx, dy| {
                    let p = grid.point(ix + dx, iy + dy);
                    if via {
                        search
                            .world
                            .validate_via(net, p, search.rule.diameter, search.rule.drill)
                    } else {
                        search
                            .world
                            .validate_track(net, layer, p, p, search.rule.width)
                    }
                };
                // A single open side may still be a dead end. Probe ridges
                // when pinched across either axis or without a legal seed.
                if open(0, 0) && (open(1, 0) || open(-1, 0)) && (open(0, 1) || open(0, -1)) {
                    continue;
                }
                for p in search
                    .world
                    .ridge_sites(search.net, layer, origin, reach, search.rule, via)
                    .into_iter()
                    // Avoid tiny stubs wholly inside a terminal's trace cap.
                    // A drill at that offset can still be useful.
                    .filter(|&p| {
                        via || !from
                            .iter()
                            .chain(to)
                            .any(|&(q, l)| layer == l && distance(p, q) < search.rule.width * 0.5)
                    })
                    .take(2)
                {
                    if map.len() >= quota {
                        break;
                    }
                    if let std::collections::btree_map::Entry::Vacant(e) =
                        map.entry(key((p, layer)))
                    {
                        e.insert(Access {
                            event: true,
                            ..Default::default()
                        });
                        search.world.record_anchor();
                    }
                }
            }
            let area = Bounds::around(origin, origin, reach);
            let mut features = vec![];
            let mut copper = search.world.local_copper(layer, area);
            copper.sort_by_key(|v| v.0);
            for (id, n, shape, r, gap, routed) in copper {
                if map.len() >= quota {
                    truncated = true;
                    break;
                }
                if n == search.net {
                    if !routed {
                        continue;
                    }
                    if let Shape::Segment(a, b) = *shape {
                        for (group, other, start) in [(from, to, true), (to, from, false)] {
                            if map.len() >= quota {
                                truncated = true;
                                break;
                            }
                            let attached = group.iter().any(|&(p, l)| {
                                l == layer && distance(p, projection(p, a, b)) < 1e-7
                            });
                            let q = other
                                .iter()
                                .map(|&(p, _)| (projection(p, a, b), p))
                                .min_by_key(|&(q, p)| {
                                    ((distance(p, q) * 1e6) as i64, key((q, layer)))
                                });
                            if let Some((q, _)) = q {
                                let item = map.entry(key((q, layer))).or_default();
                                item.event = true;
                                item.sources.push(id.into());
                                if attached {
                                    if start {
                                        item.start = true
                                    } else {
                                        item.target = true
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                let radius = r + gap.max(clearance) + search.rule.width * 0.5;
                let mut add = |a: Pt, b: Pt| {
                    let dist = distance(origin, projection(origin, a, b));
                    if dist <= reach + radius {
                        features.push(((dist * 1e6) as i64, id, a, b, radius))
                    }
                };
                match shape {
                    Shape::Segment(a, b) => add(*a, *b),
                    Shape::Area(poly) => {
                        for &(a, b) in &poly.edges {
                            add(a, b)
                        }
                    }
                }
            }
            features.sort_by_key(|&(d, id, a, b, _)| (d, id, key((a, layer)), key((b, layer))));
            if features.len() > 96 {
                features.truncate(96);
                truncated = true
            }
            'features: for (i, &(_, id, a, b, r)) in features.iter().enumerate() {
                if std::time::Instant::now() >= search.deadline {
                    return true;
                }
                for &(_, other, c, d, s) in &features[..i] {
                    if !id.is_empty() && id == other {
                        continue;
                    }
                    channel(a, b, r, c, d, s, search.pitch, |p| {
                        if map.len() >= quota {
                            return;
                        }
                        let p = rounded(p);
                        if distance(p, origin) > reach {
                            return;
                        }
                        let k = key((p, layer));
                        if let Some(event) = map.get_mut(&k).filter(|v| v.event) {
                            for source in [id, other] {
                                if !event.sources.iter().any(|s| s == source) {
                                    event.sources.push(source.into())
                                }
                            }
                            return;
                        }
                        if search.world.validate_track(
                            search.world.bind(search.net),
                            layer,
                            p,
                            p,
                            search.rule.width,
                        ) {
                            let item = map.entry(k).or_default();
                            item.event = true;
                            item.sources.extend([id.into(), other.into()])
                        }
                    });
                    if map.len() >= quota {
                        truncated = true;
                        break 'features;
                    }
                }
            }
        }
    }
    truncated
}

impl<'s> UnifiedNeighborProvider<'s> {
    pub fn new(search: &'s Search, from: &[Vertex], to: &[Vertex], retry: Option<Pt>) -> Self {
        let limit = if retry.is_some() { 32 } else { 12 };
        let subset_from = local_contacts(from, to, limit, search.pitch);
        let subset_to = local_contacts(to, &subset_from, limit, search.pitch);
        let to = subset_to.as_slice();
        let mut map = BTreeMap::<Key, Access>::new();
        for &v in &subset_from {
            map.entry(key(v)).or_default().start = true
        }
        for &v in to {
            map.entry(key(v)).or_default().target = true
        }
        // A legal landing need not see its nearest regular cell. Seed the
        // target window immediately in this case, before a full-grid miss.
        let grid = RegularGrid(search.pitch);
        let net = search.world.bind(search.net);
        let focus = retry.or_else(|| {
            let blocked = to.iter().all(|&v| {
                let NodeId::Grid { ix, iy, layer } = grid.cell(v) else {
                    unreachable!()
                };
                let p = grid.point(ix, iy);
                !search
                    .world
                    .validate_track(net, layer, p, p, search.rule.width)
            });
            to.first().filter(|_| blocked).map(|v| v.0)
        });
        let mut truncated = focus.is_some_and(|p| events(search, &subset_from, to, p, &mut map));
        if search.via_limit > 0 && search.layers.len() > 1 {
            // Materialize a second-layer anchor only at a possible drill site.
            // For targets, also index approaches from the opposite layer.
            let mut sites = BTreeMap::new();
            for (&(x, y, _), access) in &map {
                *sites.entry((x, y)).or_insert(false) |= access.target || access.event;
            }
            'sites: for ((x, y), approach) in sites {
                let p = (x as f64 / 1e9, y as f64 / 1e9);
                if !search
                    .world
                    .validate_via(net, p, search.rule.diameter, search.rule.drill)
                {
                    continue;
                }
                for &layer in search.layers {
                    if map.len() >= MAX_ANCHORS && !map.contains_key(&(x, y, layer)) {
                        truncated = true;
                        break 'sites;
                    }
                    // A pure start only needs outward links after a via.
                    // Avoid indexing every growing-tree sample as a target.
                    map.entry((x, y, layer)).or_default().event |= approach;
                }
            }
        }
        let mut graph = Self {
            search,
            net,
            grid,
            local: LocalAnchorOverlay::default(),
            starts: vec![],
            seeds: HashMap::new(),
            targets: HashMap::new(),
            truncated,
            rings: if focus.is_some() { 4 } else { 2 },
        };
        // All coincident sources share a node. Union permissions before
        // assigning ids, so order of the R-tree traversal cannot select one.
        for (k, mut a) in map {
            if graph.local.vertices.len() % 32 == 0 && std::time::Instant::now() >= search.deadline
            {
                graph.truncated = true;
                break;
            }
            a.sources.sort_unstable();
            a.sources.dedup();
            graph.local.sources.push(a.sources);
            let node = NodeId::Anchor(graph.local.vertices.len() as u32);
            let v = ((k.0 as f64 / 1e9, k.1 as f64 / 1e9), k.2);
            graph.local.index.insert(k, node);
            graph.local.vertices.push(v);
            if a.start {
                graph.starts.push(node)
            }
            if a.target || a.event {
                graph.local.nearby.push(node);
                if a.target {
                    graph.targets.entry(graph.grid.cell(v)).or_default().push(v);
                }
                // Index possible approaches. Visibility is paid only for
                // visited cells, once across all headings and via budgets.
                let NodeId::Grid { ix, iy, layer } = graph.grid.cell(v) else {
                    unreachable!()
                };
                let r = graph.rings;
                for x in ix - r..=ix + r {
                    for y in iy - r..=iy + r {
                        graph
                            .local
                            .incoming
                            .entry(NodeId::Grid {
                                ix: x,
                                iy: y,
                                layer,
                            })
                            .or_default()
                            .push(node);
                    }
                }
            }
        }
        let mut links = Vec::with_capacity(2);
        for (i, &v) in from.iter().enumerate() {
            if i % 32 == 0 && std::time::Instant::now() >= search.deadline {
                graph.truncated = true;
                break;
            }
            let node = graph.grid.cell(v);
            let (p, _) = graph.vertex(node);
            if graph
                .seeds
                .get(&node)
                .is_some_and(|(_, edge)| edge.length <= distance(v.0, p))
            {
                continue;
            }
            links.clear();
            if graph.visible(v.0, node, false, &mut links) {
                if graph.seeds.insert(node, (v.0, links[0])).is_none() {
                    graph.starts.push(node);
                }
            }
        }
        graph
    }
    pub fn len(&self) -> usize {
        self.local.vertices.len()
    }
    pub fn vertex(&self, node: NodeId) -> Vertex {
        match node {
            NodeId::Grid { ix, iy, layer } => (self.grid.point(ix, iy), layer),
            NodeId::Anchor(i) => self.local.vertices[i as usize],
        }
    }
    pub fn target(&self, node: NodeId) -> bool {
        if let NodeId::Anchor(_) = node {
            let v = self.vertex(node);
            self.targets
                .get(&self.grid.cell(v))
                .is_some_and(|goals| goals.contains(&v))
        } else {
            false
        }
    }
    pub fn legal(&self, l: i64, a: Pt, b: Pt) -> bool {
        let w = self.search.world;
        let test = |p, q| w.validate_track(self.net, l, p, q, self.search.rule.width);
        test(a, b)
            && ((distance(a, rounded(a)) < 1e-12 && distance(b, rounded(b)) < 1e-12)
                || test(rounded(a), rounded(b)))
    }
    pub fn protected_indices(&self, path: &[Vertex]) -> Vec<usize> {
        let radius = self.search.rule.width * 0.5;
        path.iter()
            .enumerate()
            .filter_map(|(i, &(p, l))| {
                let touches = self
                    .search
                    .world
                    .local_copper(l, Bounds::around(p, p, radius))
                    .into_iter()
                    .any(|(_, n, shape, r, _, _)| {
                        n == self.search.net
                            && match shape {
                                Shape::Segment(a, b) => {
                                    distance(p, projection(p, *a, *b)) <= radius + r
                                }
                                Shape::Area(poly) => poly.signed_distance(p) <= radius + r,
                            }
                    });
                touches.then_some(i)
            })
            .collect()
    }
    fn visible(&self, a: Pt, next: NodeId, compound: bool, out: &mut Vec<Edge>) -> bool {
        let (b, l) = self.vertex(next);
        let before = out.len();
        // Grid links use the two monotone turns. Between sparse anchors
        // also allow a longer turn on the other axis around a blocked corner.
        let [first, last] = shortcuts(a, b);
        let (x, y) = (b.0 - a.0, b.1 - a.1);
        let long = x.abs().max(y.abs());
        let corners = [
            first,
            last,
            (a.0 + x.signum() * long, a.1 + y.signum() * long),
            (b.0 - x.signum() * long, b.1 - y.signum() * long),
        ];
        let count = if compound { 4 } else { 2 };
        for &c in &corners[..count] {
            if distance(a, c) < 1e-9 || distance(c, b) < 1e-9 {
                let d = heading(a, b);
                if self.legal(l, a, b) {
                    out.push(Edge {
                        next,
                        bend: None,
                        start: d,
                        end: d,
                        length: distance(a, b),
                    })
                }
                break;
            }
            if self.legal(l, a, c) && self.legal(l, c, b) {
                out.push(Edge {
                    next,
                    bend: Some(c),
                    start: heading(a, c),
                    end: heading(c, b),
                    length: distance(a, c) + distance(c, b),
                })
            }
        }
        out.len() != before
    }
    fn grid_links(&self, v: Vertex, out: &mut Vec<Edge>) {
        let NodeId::Grid { ix, iy, layer } = self.grid.cell(v) else {
            unreachable!()
        };
        for r in 0..=self.rings {
            let mut seen = [false; 9];
            for x in -r..=r {
                for y in -r..=r {
                    if x.abs().max(y.abs()) != r {
                        continue;
                    }
                    let next = NodeId::Grid {
                        ix: ix + x,
                        iy: iy + y,
                        layer,
                    };
                    let d = heading(v.0, self.vertex(next).0) as usize;
                    if !seen[d] {
                        seen[d] = self.visible(v.0, next, false, out)
                    }
                }
            }
        }
    }
    pub fn neighbors(&mut self, node: NodeId, via: bool, out: &mut Vec<Edge>) {
        out.clear();
        let (a, layer) = self.vertex(node);
        match node {
            NodeId::Grid { ix, iy, .. } => {
                for (d, (x, y)) in DIR.into_iter().enumerate() {
                    let next = NodeId::Grid {
                        ix: ix + x,
                        iy: iy + y,
                        layer,
                    };
                    out.push(Edge {
                        next,
                        start: d as u8,
                        end: d as u8,
                        bend: None,
                        length: if d % 2 == 0 {
                            self.grid.0
                        } else {
                            self.grid.0 * std::f64::consts::SQRT_2
                        },
                    })
                }
                if let Some(links) = self.local.links.get(&node) {
                    out.extend_from_slice(links)
                } else if let Some(candidates) = self.local.incoming.get(&node) {
                    let start = out.len();
                    for &next in candidates {
                        self.visible(a, next, false, out);
                    }
                    self.local.links.insert(node, out[start..].to_vec());
                }
            }
            NodeId::Anchor(i) => {
                if let Some(links) = self.local.links.get(&node) {
                    out.extend_from_slice(links);
                } else {
                    self.grid_links((a, layer), out);
                    for &next in &self.local.nearby {
                        let (b, l) = self.vertex(next);
                        let NodeId::Anchor(j) = next else {
                            unreachable!()
                        };
                        if node != next
                            && l == layer
                            && (distance(a, b) <= self.grid.0 * 24.
                                || self.local.sources[i as usize].iter().any(|id| {
                                    !id.is_empty() && self.local.sources[j as usize].contains(id)
                                }))
                        {
                            self.visible(a, next, true, out);
                        }
                    }
                    self.local.links.insert(node, out.clone());
                }
            }
        }
        if via {
            for &l in self.search.layers {
                if layer == l {
                    continue;
                }
                let next = match node {
                    NodeId::Grid { ix, iy, .. } => NodeId::Grid { ix, iy, layer: l },
                    NodeId::Anchor(_) => {
                        let Some(&next) = self.local.index.get(&key((a, l))) else {
                            continue;
                        };
                        next
                    }
                };
                out.push(Edge {
                    next,
                    bend: None,
                    length: 0.,
                    start: NONE,
                    end: NONE,
                })
            }
        }
    }
}
