//! Local phase 1b recovery. Slide a straight run along its unit normal,
//! extending or trimming its adjacent 45 degree leads at the same time.
use crate::{
    clearance::World,
    geometry::{segment_distance, track_points, Bounds, Pad, Pt},
    protocol::{f, rule, s},
    smooth::{distance, Vertex},
    transaction::{ImmutableBase, MutationPolicy, ObjectId, ObjectKind, PhysicalObject},
    views::ElectricalConnectivityView,
    Session,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

const SAFETY: f64 = 1e-6;
struct Frame {
    origin: Pt,
    tangent: Pt,
    layer: i64,
}
impl Frame {
    fn local(&self, p: Pt) -> Pt {
        let (u, v) = self.tangent;
        let (x, y) = (p.0 - self.origin.0, p.1 - self.origin.1);
        (u * x + v * y, u * y - v * x)
    }
    fn lane(&self, a: Pt, b: Pt, offset: f64) -> Option<[Vertex; 4]> {
        let (x, y) = self.local(a);
        let (z, w) = self.local(b);
        let (u, v) = self.tangent;
        let lead = |p: Pt, dy: f64, sign: f64| {
            let dx = sign * dy.abs();
            (p.0 + dx * u - dy * v, p.1 + dx * v + dy * u)
        };
        let dir = (z - x).signum();
        if (z - x).abs() <= (offset - y).abs() + (offset - w).abs() {
            return None;
        }
        Some([a, lead(a, offset - y, dir), lead(b, offset - w, -dir), b].map(|p| (p, self.layer)))
    }
}

fn legal(world: &World, net: &str, width: f64, path: &[Vertex]) -> bool {
    let n = world.bind(net);
    path.windows(2)
        .all(|e| world.validate_track(n, e[0].1, e[0].0, e[1].0, width))
}

// Search continuously from a known legal lane. Full swept segments, including
// the leads, constrain travel. Never publish a bisection probe itself.
fn travel(limit: f64, feasible: impl Fn(f64) -> bool) -> f64 {
    let (mut lo, mut hi) = (0., limit);
    for _ in 0..32 {
        if hi - lo < SAFETY {
            break;
        }
        let mid = (lo + hi) / 2.;
        if feasible(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo - SAFETY).max(0.)
}

struct Spine {
    frame: Frame,
    ends: [Pt; 2],
    remove: BTreeSet<ObjectId>,
    net: String,
    width: f64,
}
fn movable(o: &PhysicalObject) -> bool {
    o.kind == ObjectKind::Track
        && o.policy == MutationPolicy::Replaceable
        && f(&o.data["arc_angle_deg"]) == 0.
}
impl Spine {
    fn new(base: &ImmutableBase, o: &PhysicalObject, layer: i64) -> Option<Self> {
        let pts = track_points(&o.data);
        let (a, b) = (pts[0], pts[1]);
        let len = distance(a, b);
        if len <= SAFETY {
            return None;
        }
        let (u, v) = ((b.0 - a.0) / len, (b.1 - a.1) / len);
        if u.abs().min(v.abs()).min((u.abs() - v.abs()).abs()) > 1e-9 {
            return None;
        }
        let frame = Frame {
            origin: a,
            tangent: (u, v),
            layer,
        };
        let mut remove = BTreeSet::from([o.id]);
        let mut ends = [a, b];
        // Extend only at simple joints. Keep branch junctions pinned.
        for (i, p) in ends.iter_mut().enumerate() {
            let neighbors = base
                .view()
                .query_copper(layer, Bounds::around(*p, *p, SAFETY));
            let mut same = neighbors
                .into_iter()
                .filter(|t| t.id != o.id && t.data["net"] == o.data["net"]);
            let Some(t) = same.next() else { continue };
            if same.next().is_some() || !movable(t) || t.data["width_mm"] != o.data["width_mm"] {
                continue;
            }
            let q = track_points(&t.data);
            let other = if q[0] == *p {
                q[1]
            } else if q[1] == *p {
                q[0]
            } else {
                continue;
            };
            let (x, y) = frame.local(other);
            let extension = if i == 0 { -x } else { x - len };
            if extension > 0. && (extension - y.abs()).abs() < 1e-8 {
                *p = other;
                remove.insert(t.id);
            }
        }
        Some(Self {
            frame,
            ends,
            remove,
            net: s(&o.data["net"]).to_owned(),
            width: f(&o.data["width_mm"]),
        })
    }

    fn slide(&self, run: &Session, base: &mut ImmutableBase, victim: &str, pins: [Pt; 2]) -> bool {
        let [a, b] = self.ends;
        let [p, q] = pins;
        let world = &run.world;
        let r = rule(run.req, victim);
        let spacing = (self.width + r.width) / 2.
            + world.clearance(victim).max(world.clearance(&self.net))
            + SAFETY;
        let (x, y) = self.frame.local(p);
        let (z, w) = self.frame.local(q);
        let length = self.frame.local(b).0;
        if x.min(z) >= length || x.max(z) <= 0. || y.abs().max(w.abs()) > (x - z).abs() {
            return false;
        }
        let side = if y + w >= 0. { 1. } else { -1. };
        for sign in [side, -side] {
            if Instant::now() >= run.deadline {
                return false;
            }
            let shifted = |d| self.frame.lane(a, b, -sign * d);
            let delta = travel(spacing, |d| {
                shifted(d).is_some_and(|path| legal(world, &self.net, self.width, &path))
            });
            if delta <= SAFETY {
                continue;
            }
            let Some(path) = shifted(delta) else { continue };
            let lane = |extra| self.frame.lane(p, q, sign * (spacing - delta + extra));
            let Some(probe) = lane(0.) else { continue };
            // Only move a spine that actually blocks the proposed crossing.
            let Some(old) = shifted(0.) else { continue };
            if segment_distance(old[1].0, old[2].0, probe[1].0, probe[2].0) >= spacing - SAFETY {
                continue;
            }
            let mut tx = base.begin();
            tx.preserve_islands(&self.remove);
            tx.authorize_deletion(self.remove.clone());
            if self
                .remove
                .iter()
                .any(|&id| tx.stage_tombstone(id).is_err())
            {
                continue;
            }
            let mut stage = |net: &str, path: &[Vertex]| {
                run.path_objects(net, path, rule(run.req, net))
                    .into_iter()
                    .all(|(mut t, _)| {
                        // Let the common transaction allocator assign distinct IDs.
                        t["id"] = serde_json::Value::Null;
                        tx.stage_add(ObjectKind::Track, t).is_ok()
                    })
            };
            if !stage(&self.net, &path) {
                continue;
            }
            let opened = tx.view().routing_world();
            let fits =
                |extra| lane(extra).is_some_and(|path| legal(&opened, victim, r.width, &path));
            if !fits(0.) {
                continue;
            }
            let Some(incoming) = lane(travel(spacing, fits) / 2.) else {
                continue;
            };
            let Ok(leases) = crate::escape::admission(
                &tx,
                world,
                &self.net,
                &[path.to_vec()],
                rule(run.req, &self.net),
            ) else {
                continue;
            };
            tx.stage_exits(leases);
            let Ok(leases) = crate::escape::admission(&tx, world, victim, &[incoming.to_vec()], r)
            else {
                continue;
            };
            tx.stage_exits(leases);
            if run
                .path_objects(victim, &incoming, r)
                .into_iter()
                .any(|(mut t, _)| {
                    t["id"] = serde_json::Value::Null;
                    tx.stage_add(ObjectKind::Track, t).is_err()
                })
            {
                continue;
            }
            let graph = ElectricalConnectivityView::new(&tx.view());
            if graph
                .partition
                .get(victim)
                .is_some_and(|groups| groups.len() == 1)
                && Instant::now() < run.deadline
                && tx.commit_before(run.deadline)
            {
                return true;
            }
        }
        false
    }
}

pub(crate) fn repair(
    run: &mut Session,
    errors: &BTreeMap<&str, Vec<Pt>>,
    nets: &BTreeMap<&str, Vec<&Pad>>,
    targets: &BTreeSet<String>,
) -> usize {
    if run.req["local_window"].is_object()
        || !crate::protocol::arr(&run.req["target_endpoints"]).is_empty()
        || errors.is_empty()
    {
        return 0;
    }
    let mut base = ImmutableBase::resume(run.req, &run.escapes, Some((&run.tracks, &run.vias)));
    let mut commits = 0;
    'victims: for &victim in errors.keys() {
        let [a, b] = nets[victim].as_slice() else {
            continue;
        };
        let constrained = |base: &ImmutableBase, n: &str| {
            base.view().exits().values().any(|lease| lease.net == n)
                || base
                    .view()
                    .constraint_ids(n)
                    .iter()
                    .any(|id| id.starts_with("diff_pair:") || id.starts_with("decoupling:"))
        };
        if !targets.contains(victim)
            || constrained(&base, victim)
            || run.tracks.iter().any(|t| t["net"] == victim)
        {
            continue;
        }
        let window = Bounds::around(a.p, b.p, distance(a.p, b.p) / 2.);
        for &l in &a.layers {
            if !b.layers.contains(&l) || !run.world.route_layer(victim, l) {
                continue;
            }
            let candidates: Vec<_> = base
                .view()
                .query_copper(l, window)
                .into_iter()
                .filter(|o| {
                    let n = s(&o.data["net"]);
                    movable(o)
                        && n != victim
                        && targets.contains(n)
                        && !constrained(&base, n)
                        && f(&o.data["width_mm"]) == rule(run.req, n).width
                })
                .filter_map(|o| Spine::new(&base, o, l))
                .collect();
            for spine in candidates {
                if Instant::now() >= run.deadline {
                    break 'victims;
                }
                if spine.slide(run, &mut base, victim, [a.p, b.p]) {
                    crate::ripup::publish(run, &base);
                    commits += 1;
                    continue 'victims;
                }
            }
        }
    }
    commits
}

// Reconstruct unresolved shove pressure from the final copper only. A failed
// speculative slide may have been superseded by a later successful repair.
// Project both walls onto the normal to the crossing direction. These support
// intervals are approximate for curved or nonconvex pads, never a cut proof.
pub(crate) fn throat_residuals(
    run: &Session,
    pads: &[Pad],
    victim: &str,
    pins: [&Pad; 2],
    out: &mut Vec<serde_json::Value>,
) {
    use crate::geometry::Shape;
    use serde_json::json;
    let [a, b] = pins.map(|p| p.p);
    let length = distance(a, b);
    if length <= SAFETY {
        return;
    }
    let (u, v) = ((b.0 - a.0) / length, (b.1 - a.1) / length);
    let width = rule(run.req, victim).width;
    let clearance = run.world.clearance(victim);
    let reach = length * 0.5 + width + clearance;
    for &layer in &run.layers {
        if !run.world.route_layer(victim, layer) {
            continue;
        }
        let frame = Frame {
            origin: a,
            tangent: (u, v),
            layer,
        };
        let mut walls = Vec::new();
        for pad in pads
            .iter()
            .filter(|p| p.net != victim && p.layers.contains(&layer))
        {
            let (mut left, mut low) = (f64::INFINITY, f64::INFINITY);
            let (mut right, mut high) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut include = |p| {
                let (x, y) = frame.local(p);
                left = left.min(x - pad.radius);
                low = low.min(y - pad.radius);
                right = right.max(x + pad.radius);
                high = high.max(y + pad.radius);
            };
            match &pad.shape {
                Shape::Segment(p, q) => {
                    include(*p);
                    include(*q);
                }
                Shape::Area(poly) => {
                    for &(p, _) in &poly.edges {
                        include(p);
                    }
                }
            }
            if right > 0. && left < length && low < reach && high > -reach {
                walls.push((left.max(0.), right.min(length), low, high, pad));
            }
        }
        walls.sort_by(|a, b| (a.2 + a.3).abs().total_cmp(&(b.2 + b.3).abs()));
        walls.truncate(32);
        let tracks: Vec<_> = run
            .tracks
            .iter()
            .filter(|t| t["layer_id"] == layer && t["net"] != victim)
            .flat_map(|t| {
                let pts = track_points(t);
                pts.windows(2)
                    .map(|p| (frame.local(p[0]), frame.local(p[1]), t))
                    .collect::<Vec<_>>()
            })
            .collect();
        for &(l, r, _, low, bottom) in &walls {
            for &(x, z, high, _, top) in &walls {
                let gap = high - low;
                let (start, end) = (x.max(l), z.min(r));
                if gap <= SAFETY || end <= start || bottom.comp == top.comp {
                    continue;
                }
                let mid = (start + end) * 0.5;
                if walls
                    .iter()
                    .any(|&(p, q, i, j, _)| p < mid && q > mid && j > low && i < high)
                {
                    continue;
                }
                let mut lanes = BTreeMap::new();
                for &((x, y), (z, w), track) in &tracks {
                    if x.min(z) <= mid && x.max(z) >= mid && (x - z).abs() > SAFETY {
                        let at = y + (w - y) * (mid - x) / (z - x);
                        if low < at && at < high {
                            lanes.insert(s(&track["net"]), f(&track["width_mm"]));
                        }
                    }
                }
                let spacing = lanes
                    .keys()
                    .fold(clearance, |c, n| c.max(run.world.clearance(n)));
                let demand = width
                    + lanes.values().sum::<f64>()
                    + spacing * lanes.len() as f64
                    + spacing.max(run.world.clearance(&bottom.net))
                    + spacing.max(run.world.clearance(&top.net));
                let deficit = demand - gap;
                if deficit <= SAFETY {
                    continue;
                }
                let mut nets = vec![victim];
                nets.extend(lanes.into_keys());
                let (cx, cy) = (
                    a.0 + u * mid - v * (low + high) * 0.5,
                    a.1 + v * mid + u * (low + high) * 0.5,
                );
                let rx = (u.abs() * (end - start) + v.abs() * gap) * 0.5;
                let ry = (v.abs() * (end - start) + u.abs() * gap) * 0.5;
                for (pad, sign) in [(bottom, -1.), (top, 1.)] {
                    if !crate::protocol::arr(&run.req["board"]["components"])
                        .iter()
                        .any(|c| c["id"] == pad.comp && c["locked"] != true)
                    {
                        continue;
                    }
                    out.push(json!({
                        "comp_id":pad.comp,"dx_mm":-sign*v*deficit,"dy_mm":sign*u*deficit,
                        "deficit_mm":deficit,"nets":nets,"layer_id":layer,
                        "region_bbox":{"min_x_mm":cx-rx,"max_x_mm":cx+rx,
                                       "min_y_mm":cy-ry,"max_y_mm":cy+ry}
                    }));
                    if out.len() >= 64 {
                        return;
                    }
                }
            }
        }
    }
}
