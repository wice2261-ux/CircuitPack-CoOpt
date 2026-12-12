use crate::{clearance::World, protocol::*, smooth::*};
use serde_json::Value;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    time::Instant,
};
type Node = (i32, i32, i64);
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
pub struct Search<'a> {
    pub world: &'a World,
    pub net: &'a str,
    pub rule: Rule,
    pub layers: &'a [i64],
    pub pitch: f64,
    pub deadline: Instant,
    pub prices: &'a [([f64; 4], f64)],
    pub hint: Option<i64>,
    pub via_limit: usize,
}
pub fn prices(req: &Value) -> Vec<([f64; 4], f64)> {
    req["channel_prices"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(k, v)| {
            let region = &req["channel_regions"][k];
            (f(v) > 0. && region.is_object()).then(|| (bbox(region), f(v).min(4.0)))
        })
        .collect()
}
impl Search<'_> {
    pub fn wire(&self, from: &[Vertex], to: &[Vertex]) -> Option<Vec<Vertex>> {
        let net = self.world.bind(self.net);
        let legal = |l, a, b| self.world.validate_track(net, l, a, b, self.rule.width);
        let pitch = self.pitch;
        let origin = to[0].0;
        let point = |(x, y, _): Node| (origin.0 + x as f64 * pitch, origin.1 + y as f64 * pitch);
        let node = |((x, y), l): Vertex| {
            (
                ((x - origin.0) / pitch).round() as i32,
                ((y - origin.1) / pitch).round() as i32,
                l,
            )
        };
        let mut targets = HashMap::new();
        for &v in to {
            let k = node(v);
            if legal(v.1, point(k), v.0) {
                targets.insert(k, v);
            }
        }
        if targets.is_empty() {
            return None;
        }
        let heuristic = |k: Node| {
            let a = point(k);
            to.iter()
                .map(|&(b, l)| {
                    let x = (a.0 - b.0).abs();
                    let y = (a.1 - b.1).abs();
                    x.max(y) + 0.414 * x.min(y) + if l == k.2 { 0. } else { 1.4 }
                })
                .fold(f64::INFINITY, f64::min)
        };
        let mut open = BinaryHeap::new();
        let mut costs = HashMap::new();
        let mut seeds = HashMap::new();
        let mut parents = HashMap::new();
        let score = |k, g: f64| Reverse(((g + 1.36 * heuristic(k)) * 10000.) as i64);
        for &v in from {
            let (x, y, l) = node(v);
            let radius = if from.len() <= 4 { 2 } else { 0 };
            for i in -radius..=radius {
                for j in -radius..=radius {
                    let k = (x + i, y + j, l);
                    let a = point(k);
                    let g = distance(a, v.0) * self.world.cost(net, l, a, v.0, self.rule.width);
                    if costs.get(&k).is_some_and(|&c| c <= g) || !legal(l, v.0, a) {
                        continue;
                    }
                    costs.insert(k, g);
                    seeds.insert(k, v);
                    open.push((score(k, g), k, 8usize, 0usize));
                }
            }
        }
        let mut closed = std::collections::HashSet::new();
        while let Some((_, k, heading, vias)) = open.pop() {
            if !closed.insert(k) {
                continue;
            }
            if closed.len() > 6500 || closed.len() % 64 == 0 && Instant::now() >= self.deadline {
                break;
            }
            let (x, y, l) = k;
            let a = point(k);
            if let Some(&end) = targets.get(&k) {
                let mut path = vec![end];
                let mut cur = k;
                loop {
                    path.push((point(cur), cur.2));
                    if let Some(&p) = parents.get(&cur) {
                        cur = p
                    } else {
                        break;
                    }
                }
                path.push(seeds[&cur]);
                path.reverse();
                let path = smooth(&path, legal);
                let vias: Vec<_> = path
                    .windows(2)
                    .filter(|e| e[0].1 != e[1].1)
                    .map(|e| e[0].0)
                    .collect();
                if vias.iter().enumerate().all(|(i, &a)| {
                    vias[..i]
                        .iter()
                        .all(|&b| self.world.separated(a, b, self.rule.drill, true))
                }) {
                    return Some(path);
                }
            }
            let g = costs[&k];
            let bias =
                1. + if self.hint.is_some_and(|h| h != l) {
                    0.12
                } else {
                    0.
                } + self
                    .prices
                    .iter()
                    .filter(|(b, _)| inside(a, *b))
                    .map(|(_, p)| *p)
                    .sum::<f64>();
            let mut relax = |next: Node, cost: f64, d: usize, count: usize| {
                if closed.contains(&next) || costs.get(&next).is_some_and(|&c| c <= cost) {
                    return;
                }
                if next.2 == l {
                    if !legal(l, a, point(next)) {
                        return;
                    }
                } else if !self
                    .world
                    .validate_via(net, a, self.rule.diameter, self.rule.drill)
                {
                    return;
                }
                parents.insert(next, k);
                costs.insert(next, cost);
                open.push((score(next, cost), next, d, count));
            };
            for (d, (dx, dy)) in DIR.iter().enumerate() {
                let step = if d % 2 == 0 {
                    pitch
                } else {
                    pitch * std::f64::consts::SQRT_2
                };
                relax(
                    (x + dx, y + dy, l),
                    g + step
                        * bias
                        * self
                            .world
                            .cost(net, l, a, point((x + dx, y + dy, l)), self.rule.width)
                        + if heading != 8 && heading != d {
                            0.07
                        } else {
                            0.
                        },
                    d,
                    vias,
                )
            }
            if vias < self.via_limit {
                for &other in self.layers {
                    if other != l {
                        relax((x, y, other), g + 1.6, 8, vias + 1)
                    }
                }
            }
        }
        None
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
    assert!(path.iter().any(|&(p, _)| (p.1 - 5.).abs() > 2.));
}
