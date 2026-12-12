//! Paired A* on a centreline lattice. A state lies halfway between two
//! possible corners so both offset miters have room, even on successive turns.
use crate::{
    clearance::{Net, World},
    geometry::{segment_distance, Pad, Pt},
};
use serde_json::{json, Value};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    time::Instant,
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
    fn escape(&self, w: &World, l: i64, a: [Pt; 2], b: [Pt; 2]) -> Option<Lanes> {
        let choices = [0, 1].map(|i| {
            let (dx, dy) = (b[i].0 - a[i].0, b[i].1 - a[i].1);
            let d = dx.abs().min(dy.abs());
            let v = (d * dx.signum(), d * dy.signum());
            [add(a[i], v), add(b[i], mul(v, -1.))]
        });
        for p in choices[0] {
            for n in choices[1] {
                let lanes = [[a[0], p, b[0]], [a[1], n, b[1]]];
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
    ) -> Option<Vec<Move>> {
        let src = mid(start);
        let dst = mid(end);
        if budget == 0
            && !self
                .layers
                .iter()
                .any(|&l| common(start, l) && common(end, l))
        {
            return None;
        }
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
                     nodes: &mut Vec<Node>| {
            if best.get(&s).is_some_and(|&v| v <= g + 1e-8) {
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
                                if let Some(paths) = self.escape(w, layer, start.map(|p| p.p), tips)
                                {
                                    visit(
                                        s,
                                        (dist(start[0].p, tips[0]) + dist(start[1].p, tips[1]))
                                            * 0.5,
                                        None,
                                        paths,
                                        &mut queue,
                                        &mut best,
                                        &mut nodes,
                                    );
                                    count += 1;
                                    if count == 8 {
                                        break 'rings;
                                    }
                                }
                            }
                        }
                    }
                    if Instant::now() >= deadline {
                        return None;
                    }
                }
            }
        }
        let mut expanded = 0;
        while let Some(Reverse((_, idx))) = queue.pop() {
            let Node { s, g, .. } = nodes[idx];
            if g > best[&s] {
                continue;
            }
            expanded += 1;
            if expanded > 20000 || (expanded % 64 == 0 && Instant::now() >= deadline) {
                break;
            }
            let c = self.center(s);
            let (dx, dy) = (dst.0 - c.0, dst.1 - c.1);
            if common(end, s.layer) && dist(c, dst) < 1.5 && dx * dir(s.h).0 + dy * dir(s.h).1 > 0.
            {
                if let Some(paths) =
                    self.escape(w, s.layer, self.tips(s, self.radius), end.map(|p| p.p))
                {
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
                        return Some(moves);
                    }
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
                    + dist(c, self.center(next)) * mult[0].max(mult[1])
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
                    )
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
                            g + 4.,
                            Some(idx),
                            paths,
                            &mut queue,
                            &mut best,
                            &mut nodes,
                        );
                    }
                }
            }
        }
        None
    }

    // Locally valid sweeps may meet an earlier bend or a via. Check all
    // opposing spans, including paired vias on every traversed layer.
    fn separated(&self, moves: &[Move], world: &World) -> bool {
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
}
struct Node {
    s: State,
    g: f64,
    parent: Option<usize>,
    lanes: Lanes,
}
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

fn emit(
    pair: &Pair,
    moves: &[Move],
    world: &mut World,
    tracks: &mut Vec<Value>,
    vias: &mut Vec<Value>,
) {
    for (i, net) in pair.nets.iter().enumerate() {
        let mut lines: Vec<(i64, Pt, Pt)> = Vec::new();
        for Move(a, b, paths) in moves {
            for edge in paths[i].windows(2) {
                let (u, v) = (edge[0], edge[1]);
                if dist(u, v) < 1e-9 {
                    continue;
                }
                if let Some((l, x, y)) = lines.last_mut() {
                    if *l == *a
                        && dist(*y, u) < 1e-9
                        && (dist(*x, v) - dist(*x, u) - dist(u, v)).abs() < 1e-10
                    {
                        *y = v;
                        continue;
                    }
                }
                lines.push((*a, u, v));
            }
            if a != b {
                let p = paths[i][2];
                let mut via = json!({"net":net,"id":format!("pair-v{}",vias.len()),"x_mm":p.0,"y_mm":p.1,"drill_mm":pair.drill,"diameter_mm":pair.diameter});
                world.generated(&mut via, true);
                world.add_via(&via);
                vias.push(via);
                lines.push((*b, p, paths[i][0]));
            }
        }
        for (l, a, b) in lines {
            let mut t = json!({"net":net,"id":format!("pair-t{}",tracks.len()),"layer_id":l,"start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1,"width_mm":pair.width});
            world.generated(&mut t, false);
            world.add_track(&t);
            tracks.push(t);
        }
    }
}

pub fn route(
    req: &Value,
    world: &World,
    pads: &[Pad],
    frozen: &[Value],
    deadline: Instant,
) -> (Vec<Value>, Vec<Value>) {
    let mut tracks = vec![];
    let mut vias = vec![];
    let mut w = world.clone();
    for spec in list(&req["contract"]["diff_pairs"]) {
        let nets = [s(&spec["positive_net"]), s(&spec["negative_net"])];
        if req["target_nets"]
            .as_array()
            .is_some_and(|a| !nets.iter().all(|&n| a.iter().any(|v| v == n)))
        {
            continue;
        }
        let ports = chain(req, spec, pads, nets);
        let width = spec["width_mm"].as_f64().unwrap_or(0.15);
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
                .chain(vias.iter())
                .filter(|v| v["net"] == n)
                .count()
        });
        let mut budget =
            (spec["max_vias"].as_u64().unwrap_or(2) as usize).saturating_sub(used[0].max(used[1]));
        for (j, link) in ports.windows(2).enumerate() {
            if Instant::now() >= deadline {
                break;
            }
            let (start, end) = (link[0], link[1]);
            // A pass-through ESD package can have wider-than-nominal lane spacing.
            let direct = if j % 2 == 1 {
                pair.layers
                    .iter()
                    .copied()
                    .filter(|&l| common(start, l) && common(end, l))
                    .find_map(|l| {
                        pair.escape(&w, l, start.map(|p| p.p), end.map(|p| p.p))
                            .map(|paths| vec![Move(l, l, paths)])
                    })
            } else {
                None
            };
            if let Some(path) = direct.or_else(|| pair.search(&w, start, end, budget, deadline)) {
                budget -= path.iter().filter(|m| m.0 != m.1).count();
                emit(&pair, &path, &mut w, &mut tracks, &mut vias);
            }
        }
    }
    (tracks, vias)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    fn fixture() -> Value {
        let component = |id: &str, x: f64| {
            json!({"id":id,"designator":id,"x_mm":x,"y_mm":3.0,"pads":[
 {"pad_number":"1","net":"P","rel_y_mm":-0.35,"width_mm":0.3,"height_mm":0.3,"layer_id":1},
 {"pad_number":"2","net":"N","rel_y_mm":0.35,"width_mm":0.3,"height_mm":0.3,"layer_id":1}]})
        };
        json!({"board":{"components":[component("J",1.),component("U",8.)],"active_copper_layers":[1,2],
 "geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[9,0],[9,7],[0,7],[0,0]]},
 {"kind":"keepout","prohibit_types":["COPPER"],"outer_ring_mm":[[3,2],[5,2],[5,4],[3,4],[3,2]]}]},
 "contract":{"diff_pairs":[{"positive_net":"P","negative_net":"N","flow_chain":["J","U"],"max_vias":0}]}})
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
        assert!(route(&req, &w, &pads, &[], deadline).0.is_empty());
        req["contract"]["diff_pairs"][0]["max_vias"] = json!(1);
        let (tracks, vias) = route(&req, &w, &pads, &[], deadline);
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
        let (tracks, vias) = route(
            &req,
            &w,
            &crate::geometry::pads(&req),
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
