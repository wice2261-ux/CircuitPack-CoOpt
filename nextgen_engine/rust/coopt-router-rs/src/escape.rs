//! A pass publishes escape copper, shared users and exit leases together.
//! Tentative geometry only lives in TransactionDelta. The World used for
//! MRV is an append-only validation projection discarded with the transaction.
use crate::{
    clearance::World,
    contact::contacts,
    geometry::{segment_distance, Bounds, Pad, Pt, Shape},
    protocol::*,
    smooth::{distance, shortcuts, Vertex},
    transaction::{
        ExplicitUsers, ImmutableBase, ObjectId, ObjectKind, Rejection, ResourceChange, Transaction,
        WorldRevision, WorldView,
    },
    Session,
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

#[derive(Clone, Default)]
pub(crate) struct Ledger {
    pub(crate) users: BTreeMap<String, ExplicitUsers>,
    pub(crate) exits: ExitLeases,
    pub(crate) revision: u64,
}
#[derive(Default)]
pub(crate) struct EscapeStats {
    pub joint_escape_clusters: usize,
    pub joint_escape_commits: usize,
    pub joint_escape_backtracks: usize,
    pub joint_escape_pins_escaped: usize,
    pub commits: usize,
    pub rollbacks: usize,
    pub conflicts: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct EscapeEquivClass {
    exit_quadrant: u8,
    via_region_bucket: (i64, i64),
    target_layer: i64,
    bottleneck_id: String,
}
#[derive(Debug, Clone)]
struct ExitAlternative {
    from: Pt,
    to: Pt,
    class: EscapeEquivClass,
}
#[derive(Debug, Copy, Clone, PartialEq)]
enum ReservationKind {
    SoftReservation,
    HardReservation,
}
#[derive(Debug, Clone)]
pub(crate) struct ExitLease {
    pub(crate) net: String,
    pub(crate) world_revision: WorldRevision,
    ttl: u8,
    kind: ReservationKind,
    truncated: bool,
    alternatives: Vec<ExitAlternative>,
}
pub(crate) type ExitLeases = BTreeMap<String, ExitLease>;
const SOFT_TTL: u8 = 12;
const HARD_TTL: u8 = 2;

fn unique_class(exits: &[ExitAlternative]) -> bool {
    exits
        .first()
        .is_some_and(|e| exits.iter().all(|x| x.class == e.class))
}

// Geometric effect on an already validated exit. A new through drill spans
// all routing layers, even when the path only changes by one layer.
fn blocks(
    exit: &ExitAlternative,
    path: &[Vertex],
    rule: Rule,
    gap: f64,
    hole: f64,
    width: f64,
) -> bool {
    path.windows(2).any(|e| {
        let [(a, l), (b, k)] = [e[0], e[1]];
        if l == k && l != exit.class.target_layer {
            return false;
        }
        let reach = width * 0.5
            + if l == k {
                rule.width * 0.5 + gap
            } else {
                (rule.diameter * 0.5 + gap).max(rule.drill * 0.5 + hole)
            };
        segment_distance(exit.from, exit.to, a, b) <= reach
    })
}

// Leases only refer to the current world and have a bounded number of
// admissions to live. A holder never waits while holding another hard lease.
pub(crate) fn admission(
    tx: &Transaction,
    w: &World,
    net: &str,
    paths: &[Vec<Vertex>],
    r: Rule,
) -> Result<ExitLeases, Rejection> {
    let view = tx.view();
    let mut next = view.exits().clone();
    let rev = view.version().0;
    next.retain(|_, lease| {
        if lease.world_revision != rev || lease.ttl <= 1 {
            return false;
        }
        lease.ttl -= 1;
        true
    });
    for lease in next.values_mut().filter(|l| l.net != net) {
        let width = rule(view.request(), &lease.net).width;
        let gap = w.clearance(&lease.net).max(w.clearance(net));
        let before = lease.alternatives.len();
        // A sole initial class starts soft. On the first contested
        // admission give an untruncated holder one bounded retry.
        let last_class = !lease.truncated && unique_class(&lease.alternatives);
        lease.alternatives.retain(|e| {
            !paths
                .iter()
                .any(|path| blocks(e, path, r, gap, w.hole_copper(), width))
        });
        if lease.alternatives.is_empty()
            && (lease.kind == ReservationKind::HardReservation || last_class)
        {
            return Err(Rejection::ReservationConflict);
        }
        if lease.alternatives.len() != before
            && !lease.truncated
            && unique_class(&lease.alternatives)
        {
            lease.kind = ReservationKind::HardReservation;
            lease.ttl = lease.ttl.min(HARD_TTL);
        }
    }
    next.retain(|_, l| !l.alternatives.is_empty());
    Ok(next)
}

fn relinquish(tx: &mut Transaction, net: &str, timeout: bool) {
    let mut next = tx.view().exits().clone();
    next.retain(|_, l| !timeout && l.net != net);
    tx.stage_exits(next)
}

// A denial itself advances the lease clock. This matters when no geometry
// is admitted (a cycle of three owners, or a completely static board).
fn denied(tx: &mut Transaction, net: &str) {
    let mut next = tx.view().exits().clone();
    next.retain(|_, lease| {
        if !lease.truncated && unique_class(&lease.alternatives) {
            lease.kind = ReservationKind::HardReservation;
            lease.ttl = lease.ttl.min(HARD_TTL);
        }
        lease.ttl = lease.ttl.saturating_sub(1);
        lease.net != net && lease.ttl > 0
    });
    tx.stage_exits(next)
}
fn update_ledger(run: &mut Session, net: &str, path: Option<(&[Vertex], Rule)>) -> bool {
    if run.escapes.exits.is_empty() {
        return true;
    }
    let mut base = ImmutableBase::resume(run.req, &run.escapes, None);
    let mut tx = base.begin();
    let timeout = Instant::now() >= run.deadline;
    let mut allowed = true;
    if let Some((p, r)) = path.filter(|_| !timeout) {
        match admission(&tx, &run.world, net, &[p.to_vec()], r) {
            Ok(next) => tx.stage_exits(next),
            Err(_) => {
                allowed = false;
                denied(&mut tx, net);
            }
        }
    } else {
        relinquish(&mut tx, net, timeout)
    }
    if tx.commit().is_err() {
        return false;
    }
    base.publish_ledger(&mut run.escapes);
    allowed
}
pub(crate) fn permit_path(run: &mut Session, net: &str, path: &[Vertex], r: Rule) -> bool {
    update_ledger(run, net, Some((path, r)))
}
pub(crate) fn release(run: &mut Session, net: &str) {
    update_ledger(run, net, None);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViaOp {
    None,
    NewVia,
    ShareExistingVia(ObjectId),
}
#[derive(Clone, Debug)]
struct RequiredGeometry {
    contact_pt: Pt,
    layer: i64,
    stub_segments: Vec<Pt>, // consecutive ends starting from contact_pt
    via_op: ViaOp,
}
impl RequiredGeometry {
    fn site(&self) -> Pt {
        self.stub_segments
            .last()
            .copied()
            .unwrap_or(self.contact_pt)
    }
    fn path(&self, target: i64) -> Vec<Vertex> {
        let mut out: Vec<_> = std::iter::once(self.contact_pt)
            .chain(self.stub_segments.iter().copied())
            .map(|p| (p, self.layer))
            .collect();
        if self.via_op == ViaOp::NewVia {
            out.push((self.site(), target))
        }
        out
    }
}
#[derive(Clone, Debug)]
struct EscapeBundle {
    owner: String,
    net: String,
    geometry: RequiredGeometry,
    exits: Vec<ExitAlternative>,
    truncated: bool,
}
impl EscapeBundle {
    fn stage(&self, tx: &mut Transaction, r: Rule) -> Result<Option<ObjectId>, Rejection> {
        let g = &self.geometry;
        let mut a = g.contact_pt;
        for &b in &g.stub_segments {
            tx.stage_add(ObjectKind::Track,json!({"net":self.net,"layer_id":g.layer,
                  "start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1,"width_mm":r.width}))?;
            a = b;
        }
        let id = match g.via_op {
            ViaOp::NewVia => Some(tx.stage_add(
                ObjectKind::Via,
                json!({"net":self.net,
                "x_mm":a.0,"y_mm":a.1,"drill_mm":r.drill,"diameter_mm":r.diameter}),
            )?),
            ViaOp::ShareExistingVia(id) => {
                let view = tx.view();
                let valid = view.query_copper(g.layer, Bounds(a, a)).iter().any(|v| {
                    v.id == id
                        && v.kind == ObjectKind::Via
                        && v.data["net"] == self.net
                        && distance(xy(&v.data), a) <= 1e-6
                        && via_land(&v.data, g.layer)
                        && self
                            .exits
                            .iter()
                            .all(|e| via_land(&v.data, e.class.target_layer))
                });
                if !valid {
                    return Err(Rejection::InvalidObject);
                }
                Some(id)
            }
            ViaOp::None => None,
        };
        if let Some(id) = id {
            tx.stage_resource_change(ResourceChange::Bind(id, self.owner.clone()))?;
        }
        if !self.exits.is_empty() {
            let mut next = tx.view().exits().clone();
            next.insert(
                self.owner.clone(),
                ExitLease {
                    net: self.net.clone(),
                    world_revision: tx.view().version().0,
                    kind: ReservationKind::SoftReservation,
                    ttl: SOFT_TTL,
                    truncated: self.truncated,
                    alternatives: self.exits.clone(),
                },
            );
            tx.stage_exits(next)
        }
        Ok(id)
    }
}

pub(crate) fn key(p: &Pad) -> String {
    format!("{}:{}:{}:{:.6}:{:.6}", p.comp, p.id, p.number, p.p.0, p.p.1)
}

pub(crate) fn independent(req: &Value, p: &Pad) -> bool {
    let c = &req["contract"];
    arr(&c["decoupling"])
        .iter()
        .any(|x| matches(p, &x["cap_endpoint"]) || matches(p, &x["target_endpoint"]))
        || arr(&c["endpoint_refs"])
            .iter()
            .any(|x| matches(p, x) && !matches!(s(&x["role"]), "generic" | ""))
        || arr(&c["net_classes"]).iter().any(|x| {
            arr(&x["nets"]).contains(&Value::String(p.net.clone()))
                && (x["independent_branches"] == true || x["allow_via_sharing"] == false)
        })
        || arr(&req["topology"]["branches"])
            .iter()
            .any(|x| x["net"] == p.net && x["independent"] == true)
}

// Include non-target pads when measuring pitch, even in a local reroute.
pub(crate) fn dense_pads(run: &Session, pads: &[Pad]) -> BTreeSet<String> {
    let mut groups = BTreeMap::new();
    for p in pads.iter().filter(|p| p.smd && p.layers.len() == 1) {
        groups
            .entry((&p.comp, p.layers[0]))
            .or_insert_with(Vec::new)
            .push(p);
    }
    let mut dense = BTreeSet::new();
    for row in groups.values_mut().filter(|g| g.len() >= 3) {
        row.sort_by(|a, b| a.p.0.total_cmp(&b.p.0));
        for p in row.iter() {
            let limit = 2.2 * (rule(run.req, &p.net).diameter + run.world.clearance(&p.net));
            let start = row.partition_point(|q| q.p.0 < p.p.0 - limit);
            if row[start..]
                .iter()
                .take_while(|q| q.p.0 <= p.p.0 + limit)
                .filter(|q| q.net != p.net && distance(q.p, p.p) <= limit)
                .nth(1)
                .is_some()
            {
                dense.insert(key(p));
            }
        }
    }
    dense
}

struct Job<'a> {
    realized: Option<&'a crate::pour::RealizedPlanes>,
    pad: &'a Pad,
    owner: String,
    share: bool,
    rule: Rule,
    contacts: Vec<Pt>,
    layers: Vec<i64>,
    radius: f64,
    bottleneck: String,
    bundles: Vec<EscapeBundle>,
}
const RAYS: [(f64, f64); 8] = [
    (1., 0.),
    (1., 1.),
    (0., 1.),
    (-1., 1.),
    (-1., 0.),
    (-1., -1.),
    (0., -1.),
    (1., -1.),
];
fn shift(p: Pt, d: Pt, r: f64) -> Pt {
    let t = r / d.0.hypot(d.1);
    let mm = |x: f64| (x * 1e3).round() * 1e-3;
    (mm(p.0 + d.0 * t), mm(p.1 + d.1 * t))
}
fn gap_to(p: Pt, shape: &Shape, r: f64) -> f64 {
    match shape {
        Shape::Segment(a, b) => segment_distance(*a, *b, p, p) - r,
        Shape::Area(poly) => poly.signed_distance(p) - r,
    }
}
impl<'a> Job<'a> {
    fn new(
        run: &Session,
        p: &'a Pad,
        plane: Option<i64>,
        peers: &[&Pad],
        dense: bool,
    ) -> Option<Self> {
        if p.layers.len() != 1
            || plane == Some(p.layers[0])
            || arr(&run.req["contract"]["diff_pairs"])
                .iter()
                .any(|d| d["positive_net"] == p.net || d["negative_net"] == p.net)
        {
            return None;
        }
        let w = &run.world;
        let l = p.layers[0];
        if w.zone(&p.net, l, p.p).is_some() {
            return None;
        }
        let layers: Vec<_> = run
            .layers
            .iter()
            .copied()
            .filter(|&k| {
                k != l
                    && plane.map_or_else(
                        || w.route_layer(&p.net, k),
                        |z| z == k && w.allows_drill_through(&p.net, k),
                    )
            })
            .collect();
        if layers.is_empty() {
            return None;
        }
        let r = rule(run.req, &p.net);
        let net = w.bind(&p.net);
        let pts = contacts(p, w, r);
        if pts.is_empty() {
            return None;
        }
        let reach = pts.iter().map(|&q| distance(q, p.p)).fold(0., f64::max);
        let radius = if dense && plane.is_none() {
            reach + 3. * r.diameter + 2.5 * w.clearance(&p.net)
        } else {
            reach + 2. * r.diameter + 2. * w.clearance(&p.net)
        };
        let near = w
            .local_copper(l, Bounds::around(p.p, p.p, radius))
            .into_iter()
            .filter(|(_, n, _, _, _, _)| *n != p.net)
            .map(|(id, _, shape, rad, gap, _)| {
                (gap_to(p.p, shape, rad) - gap.max(w.clearance(&p.net)), id)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
        if plane.is_none() {
            // Probe actual exits. One close neighbour does not make a
            // constrained pad when several planar directions are still open.
            let tight = near.is_some_and(|(d, _)| d < reach + r.width);
            let threshold = if dense {
                5
            } else if tight {
                3
            } else {
                2
            };
            let free = RAYS
                .iter()
                .filter(|&&d| {
                    let end = shift(p.p, d, reach + r.diameter);
                    pts.iter().any(|&q| {
                        shortcuts(q, end).iter().any(|&bend| {
                            w.validate_track(net, l, q, bend, r.width)
                                && w.validate_track(net, l, bend, end, r.width)
                        })
                    })
                })
                .take(threshold)
                .count();
            if free == threshold {
                return None;
            }
            // A narrow planar corridor can have only one exit, yet already
            // lead straight to a peer. Leave it to ordinary tree growth.
            if peers.iter().any(|&peer| {
                !std::ptr::eq(peer, p)
                    && peer.net == p.net
                    && peer.layers.contains(&l)
                    && crate::contact::quality_hard(peer, peer.p, r.width)
                    && pts.iter().any(|&q| {
                        shortcuts(q, peer.p).iter().any(|&bend| {
                            w.validate_track(net, l, q, bend, r.width)
                                && w.validate_track(net, l, bend, peer.p, r.width)
                        })
                    })
            }) {
                return None;
            }
        }
        let share = !independent(run.req, p);
        Some(Self {
            realized: None,
            pad: p,
            owner: if share {
                format!("shared:{}", key(p))
            } else {
                format!("private:{}", key(p))
            },
            share,
            rule: r,
            contacts: pts,
            layers,
            radius,
            bottleneck: near.map_or_else(String::new, |(_, id)| id.into()),
            bundles: vec![],
        })
    }
    fn stub(&self, w: &World, b: Pt, via_op: ViaOp) -> Option<RequiredGeometry> {
        let l = self.pad.layers[0];
        let net = w.bind(&self.pad.net);
        let mut order = self.contacts.clone();
        order.sort_by(|&x, &y| distance(x, b).total_cmp(&distance(y, b)));
        for a in order {
            for c in shortcuts(a, b) {
                if w.validate_track(net, l, a, c, self.rule.width)
                    && w.validate_track(net, l, c, b, self.rule.width)
                {
                    let mut ends = vec![];
                    if distance(a, c) > 1e-9 && distance(b, c) > 1e-9 {
                        ends.push(c)
                    }
                    if distance(a, b) > 1e-9 {
                        ends.push(b)
                    }
                    return Some(RequiredGeometry {
                        contact_pt: a,
                        layer: l,
                        stub_segments: ends,
                        via_op,
                    });
                }
            }
        }
        None
    }
    fn candidate(&self, w: &World, geo: RequiredGeometry, layers: &[i64]) -> Option<EscapeBundle> {
        let b = geo.site();
        if let Some(realized) = self.realized {
            if !layers.iter().any(|&l| {
                realized
                    .attach_island(l, &self.pad.net, b, self.rule.diameter * 0.5)
                    .is_some()
            }) {
                return None;
            }
            return Some(EscapeBundle {
                owner: self.owner.clone(),
                net: self.pad.net.clone(),
                geometry: geo,
                exits: vec![],
                truncated: false,
            });
        }
        let net = w.bind(&self.pad.net);
        let mut exits = Vec::new();
        let bucket = self.rule.diameter.max(self.rule.width);
        let region = ((b.0 / bucket).floor() as i64, (b.1 / bucket).floor() as i64);
        for &target in layers {
            for (i, d) in RAYS.iter().enumerate() {
                let to = shift(b, *d, bucket * 0.5 + self.rule.width);
                if w.validate_track(net, target, b, to, self.rule.width) {
                    exits.push(ExitAlternative {
                        from: b,
                        to,
                        class: EscapeEquivClass {
                            exit_quadrant: i as u8 / 2,
                            via_region_bucket: region,
                            target_layer: target,
                            bottleneck_id: self.bottleneck.clone(),
                        },
                    });
                }
            }
        }
        if exits.is_empty()
            && !layers
                .iter()
                .any(|&l| w.zone(&self.pad.net, l, b).is_some())
        {
            return None;
        }
        Some(EscapeBundle {
            owner: self.owner.clone(),
            net: self.pad.net.clone(),
            geometry: geo,
            exits,
            truncated: false,
        })
    }
    fn refresh(&mut self, w: &World, view: &WorldView, plane: Option<i64>, deadline: Instant) {
        self.bundles.clear();
        let p = self.pad;
        let r = self.rule;
        let net = w.bind(&p.net);
        let mut nearby = view.query_copper(p.layers[0], Bounds::around(p.p, p.p, self.radius));
        nearby.retain(|obj| {
            obj.kind == ObjectKind::Via
                && obj.data["net"] == p.net
                && via_land(&obj.data, p.layers[0])
                && obj.data["plated"] != false
                && f(&obj.data["drill_mm"]) > 0.
                && f(&obj.data["diameter_mm"]) > f(&obj.data["drill_mm"])
                && distance(xy(&obj.data), p.p) <= self.radius
        });
        nearby.sort_by(|a, b| {
            distance(xy(&a.data), p.p)
                .total_cmp(&distance(xy(&b.data), p.p))
                .then_with(|| s(&a.data["id"]).cmp(s(&b.data["id"])))
        });
        if self.share {
            for via in nearby {
                let layers: Vec<_> = self
                    .layers
                    .iter()
                    .copied()
                    .filter(|&l| via_land(&via.data, l))
                    .collect();
                if layers.is_empty()
                    || view
                        .explicit_users(via.id)
                        .iter()
                        .any(|u| u.starts_with("private:"))
                    || !view.reusable_via(via)
                {
                    continue;
                }
                if let Some(bundle) = self
                    .stub(w, xy(&via.data), ViaOp::ShareExistingVia(via.id))
                    .and_then(|g| self.candidate(w, g, &layers))
                {
                    self.bundles.push(bundle)
                }
            }
        }
        let mut rings = [Vec::new(), Vec::new(), Vec::new()];
        let step = (r.diameter * 0.25).max(r.width * 0.5);
        let mut seen = BTreeSet::new();
        for d in RAYS {
            if Instant::now() >= deadline {
                self.bundles.clear();
                return;
            }
            let origin = *self
                .contacts
                .iter()
                .max_by(|a, b| (a.0 * d.0 + a.1 * d.1).total_cmp(&(b.0 * d.0 + b.1 * d.1)))
                .unwrap();
            if plane.is_none() && self.share {
                let b = shift(origin, d, step * 2.);
                // Only consider a via-free branch if the landing is on
                // existing same-net copper. A speculative stub cannot
                // stand in for the drill at the end of a dog-bone.
                let connected = w.local_copper(p.layers[0], Bounds(b, b)).iter().any(
                    |(_, net, shape, rad, _, routed)| {
                        *routed
                            && *net == p.net
                            && matches!(shape, Shape::Segment(a,b) if a != b)
                            && gap_to(b, shape, *rad) < 0.
                    },
                );
                if connected {
                    if let Some(bundle) = self
                        .stub(w, b, ViaOp::None)
                        .and_then(|g| self.candidate(w, g, &p.layers))
                    {
                        // A same-layer launch is only useful with a guaranteed
                        // continuation. It never stands in for a required via.
                        if bundle
                            .exits
                            .iter()
                            .any(|e| (e.to.0 - b.0) * d.0 + (e.to.1 - b.1) * d.1 > step)
                        {
                            self.bundles.push(bundle)
                        }
                    }
                }
            }
            let mut previous = None;
            let mut ring = 0;
            for i in 0..=14 {
                let b = if i == 0 {
                    self.contacts[0]
                } else {
                    shift(origin, d, step * i as f64)
                };
                if previous
                    .is_some_and(|q| distance(q, b) < 0.85 * r.diameter + w.clearance(&p.net))
                    || distance(b, p.p) > self.radius
                    || !seen.insert(((b.0 * 1e3).round() as i64, (b.1 * 1e3).round() as i64))
                {
                    continue;
                }
                if !w.validate_via(net, b, r.diameter, r.drill) {
                    continue;
                }
                if let Some(bundle) = self
                    .stub(w, b, ViaOp::NewVia)
                    .and_then(|g| self.candidate(w, g, &self.layers))
                {
                    rings[ring].push(bundle);
                    previous = Some(b);
                    ring += 1;
                    if ring == rings.len() {
                        break;
                    }
                }
            }
        }
        // Sparse ray coverage can miss the only through-layer landing.
        if rings[0].is_empty() && self.bundles.is_empty() && Instant::now() < deadline {
            for b in w.ridge_sites(&p.net, p.layers[0], p.p, self.radius, r, true) {
                if !seen.insert(((b.0 * 1e3).round() as i64, (b.1 * 1e3).round() as i64)) {
                    continue;
                }
                if let Some(bundle) = self
                    .stub(w, b, ViaOp::NewVia)
                    .and_then(|g| self.candidate(w, g, &self.layers))
                {
                    rings[0].push(bundle);
                    w.record_anchor();
                }
            }
        }
        // Interleave rings after taking the best site on each ray.
        self.bundles.sort_by_key(rank);
        // Preserve both kinds of zero-cost launch when many are available.
        if self.bundles.len() > 4 {
            if let Some(i) = self
                .bundles
                .iter()
                .position(|b| b.geometry.via_op != self.bundles[0].geometry.via_op)
            {
                if i >= 4 {
                    self.bundles.swap(3, i);
                }
            }
            self.bundles.truncate(4);
        }
        for ring in &mut rings {
            ring.sort_by_key(rank);
        }
        let reserve = rings[1].len().min(3) + rings[2].len().min(1);
        let first = (12 - self.bundles.len() - reserve).min(rings[0].len());
        self.bundles.extend(rings[0].drain(..first));
        for i in 0..RAYS.len() {
            for ring in [&rings[1], &rings[2], &rings[0]] {
                if self.bundles.len() < 12 {
                    if let Some(b) = ring.get(i) {
                        self.bundles.push(b.clone());
                    }
                }
            }
        }
        self.bundles.sort_by_key(rank);
    }
}

fn segments(g: &RequiredGeometry) -> impl Iterator<Item = (Pt, Pt)> + '_ {
    std::iter::once(g.contact_pt)
        .chain(g.stub_segments.iter().copied())
        .zip(g.stub_segments.iter().copied())
}
fn length(b: &EscapeBundle) -> f64 {
    segments(&b.geometry).map(|(a, b)| distance(a, b)).sum()
}
fn rank(b: &EscapeBundle) -> (bool, i64, std::cmp::Reverse<usize>) {
    (
        b.geometry.via_op == ViaOp::NewVia,
        (length(b) * 1e4).round() as i64,
        std::cmp::Reverse(b.exits.len()),
    )
}

// Existing copper was checked by refresh. Only new through lands and
// drills need testing against the other bundle's incremental copper.
fn compatible(
    u: &Job,
    a: &RequiredGeometry,
    v: &Job,
    b: &RequiredGeometry,
    gap: f64,
    drill_gap: f64,
    hole: f64,
) -> bool {
    let same = u.pad.net == v.pad.net;
    let d = distance(a.site(), b.site());
    let new = ViaOp::NewVia;
    if a.via_op == new && b.via_op == new {
        if same && u.share && v.share && d <= 1e-6 {
            return true;
        }
        if d + 1e-9
            < ((u.rule.diameter + v.rule.diameter) * 0.5 + gap)
                .max((u.rule.drill + v.rule.drill) * 0.5 + drill_gap)
        {
            return false;
        }
    }
    if same {
        return true;
    }
    if a.layer == b.layer
        && segments(a).any(|(p, q)| {
            segments(b).any(|(x, y)| {
                segment_distance(p, q, x, y) + 1e-9 < (u.rule.width + v.rule.width) * 0.5 + gap
            })
        })
    {
        return false;
    }
    for (g, r, h, width) in [(a, u.rule, b, v.rule.width), (b, v.rule, a, u.rule.width)] {
        if g.via_op == new
            && segments(h).any(|(p, q)| {
                segment_distance(p, q, g.site(), g.site()) + 1e-9
                    < width * 0.5 + (r.diameter * 0.5 + gap).max(r.drill * 0.5 + hole)
            })
        {
            return false;
        }
    }
    true
}

fn envelope(j: &Job) -> Bounds {
    let (mut x, mut y) = j.pad.p;
    let (mut u, mut v) = j.pad.p;
    for b in &j.bundles {
        for &(a, c) in std::iter::once(&b.geometry.contact_pt).chain(&b.geometry.stub_segments) {
            x = x.min(a);
            y = y.min(c);
            u = u.max(a);
            v = v.max(c);
        }
    }
    Bounds((x, y), (u, v))
}
const MAX_JOBS: usize = 20;
type Domains = [u16; MAX_JOBS];
type Picks = Vec<(usize, usize)>;

#[derive(Default, Copy, Clone)]
struct Cost {
    vias: usize,
    mm: f64,
    dof: usize,
}
impl Cost {
    fn key(self) -> (usize, i64, std::cmp::Reverse<usize>) {
        (
            self.vias,
            (self.mm * 1e4).round() as i64,
            std::cmp::Reverse(self.dof),
        )
    }
}
struct Search<'a, 'p> {
    jobs: &'a [Job<'p>],
    // One mask of surviving candidates per neighbour, indexed by (job, choice).
    compat: Vec<Vec<Domains>>,
    best: Picks,
    cost: Cost,
    deadline: Instant,
    nodes: usize,
    backtracks: usize,
}
fn shared(u: &Job, a: &EscapeBundle, v: &Job, b: &EscapeBundle) -> bool {
    u.share
        && v.share
        && u.pad.net == v.pad.net
        && a.geometry.via_op == ViaOp::NewVia
        && b.geometry.via_op == ViaOp::NewVia
        && distance(a.geometry.site(), b.geometry.site()) <= 1e-6
}
impl Search<'_, '_> {
    fn visit(&mut self, domains: Domains, picks: &mut Picks, cost: Cost) -> bool {
        if self.nodes >= 3000 || Instant::now() >= self.deadline {
            return false;
        }
        self.nodes += 1;
        let mut improved = picks.len() > self.best.len()
            || (picks.len() == self.best.len() && cost.key() < self.cost.key());
        if improved {
            self.best.clone_from(picks);
            self.cost = cost;
        }
        let upper = picks.len() + domains.iter().filter(|&&d| d != 0).count();
        if upper < self.best.len()
            || (upper == self.best.len()
                && (cost.vias, cost.key().1) > (self.cost.vias, self.cost.key().1))
        {
            return improved;
        }
        let Some(i) = (0..self.jobs.len())
            .filter(|&i| domains[i] != 0)
            .min_by_key(|&i| (domains[i].count_ones(), &self.jobs[i].owner))
        else {
            return improved;
        };
        let job = &self.jobs[i];
        // An exact partner landing now costs zero additional drills.
        let mut free = 0u16;
        for (a, b) in job.bundles.iter().enumerate() {
            if domains[i] & (1 << a) != 0
                && (b.geometry.via_op != ViaOp::NewVia
                    || picks
                        .iter()
                        .any(|&(j, k)| shared(job, b, &self.jobs[j], &self.jobs[j].bundles[k])))
            {
                free |= 1 << a;
            }
        }
        let mut mask = domains[i];
        while mask != 0 {
            if self.nodes >= 3000 || Instant::now() >= self.deadline {
                return improved;
            }
            let preferred = mask & free;
            let a = (if preferred != 0 { preferred } else { mask }).trailing_zeros() as usize;
            mask &= !(1 << a);
            let b = &job.bundles[a];
            let unique = free & (1 << a) == 0;
            let mut next = domains;
            for (d, m) in next.iter_mut().zip(self.compat[i][a]) {
                *d &= m;
            }
            picks.push((i, a));
            if self.visit(
                next,
                picks,
                Cost {
                    vias: cost.vias + usize::from(unique),
                    mm: cost.mm + length(b),
                    dof: cost.dof + b.exits.len(),
                },
            ) {
                improved = true
            } else {
                self.backtracks += 1
            }
            picks.pop();
        }
        if upper > self.best.len() {
            let mut skip = domains;
            skip[i] = 0;
            if self.visit(skip, picks, cost) {
                improved = true
            } else {
                self.backtracks += 1
            }
        }
        improved
    }
}

fn solve(
    jobs: &mut [Job],
    w: &World,
    drill_gap: f64,
    deadline: Instant,
    stats: &mut EscapeStats,
) -> Picks {
    stats.joint_escape_clusters += 1;
    // Two pads' radial grids need not coincide. Recheck the partner's
    // landing, stub and island before offering an exact common site.
    for i in 0..jobs.len() {
        if Instant::now() >= deadline {
            return vec![];
        }
        if !jobs[i].share {
            continue;
        }
        let mut extra = Vec::new();
        let u = &jobs[i];
        for (j, v) in jobs.iter().enumerate() {
            if i == j || !v.share || u.pad.net != v.pad.net {
                continue;
            }
            for b in &v.bundles {
                let site = b.geometry.site();
                if b.geometry.via_op != ViaOp::NewVia
                    || distance(site, u.pad.p) > u.radius
                    || u.bundles
                        .iter()
                        .chain(&extra)
                        .any(|c| distance(c.geometry.site(), site) <= 1e-6)
                {
                    continue;
                }
                if let Some(c) = u
                    .stub(w, site, ViaOp::NewVia)
                    .and_then(|g| u.candidate(w, g, &u.layers))
                {
                    extra.push(c);
                    break;
                }
            }
        }
        if !extra.is_empty() {
            extra.sort_by_key(rank);
            extra.truncate(3);
            jobs[i].bundles.truncate(12 - extra.len());
            jobs[i].bundles.extend(extra);
            jobs[i].bundles.sort_by_key(rank);
        }
    }
    let mut domains = [0; MAX_JOBS];
    for (d, j) in domains.iter_mut().zip(jobs.iter()) {
        *d = (1 << j.bundles.len()) - 1
    }
    let mut compat: Vec<_> = jobs
        .iter()
        .map(|j| vec![[0; MAX_JOBS]; j.bundles.len()])
        .collect();
    for (i, u) in jobs.iter().enumerate() {
        if Instant::now() >= deadline {
            return vec![];
        }
        for (j, v) in jobs[..i].iter().enumerate() {
            let gap = w.clearance(&u.pad.net).max(w.clearance(&v.pad.net));
            for (a, x) in u.bundles.iter().enumerate() {
                for (b, y) in v.bundles.iter().enumerate() {
                    if compatible(
                        u,
                        &x.geometry,
                        v,
                        &y.geometry,
                        gap,
                        drill_gap,
                        w.hole_copper(),
                    ) {
                        compat[i][a][j] |= 1 << b;
                        compat[j][b][i] |= 1 << a;
                    }
                }
            }
        }
    }
    let mut search = Search {
        jobs,
        compat,
        best: vec![],
        cost: Cost::default(),
        deadline,
        nodes: 0,
        backtracks: 0,
    };
    search.visit(domains, &mut vec![], Cost::default());
    stats.joint_escape_backtracks += search.backtracks;
    search.best
}

fn commit(
    tx: &mut Transaction,
    w: &mut World,
    jobs: &[Job],
    picks: &[(usize, usize)],
) -> Result<(), Rejection> {
    let start = tx.delta().added.len();
    tx.try_bundle(|tx| {
        let mut created: Vec<(usize, usize, ObjectId)> = vec![];
        let mut prior: Vec<(&str, Rule, Vec<Vertex>)> = Vec::new();
        for &(i, a) in picks {
            let j = &jobs[i];
            let mut b = j.bundles[a].clone();
            if let Some(&(_, _, id)) = created
                .iter()
                .find(|&&(k, c, _)| shared(j, &b, &jobs[k], &jobs[k].bundles[c]))
            {
                b.geometry.via_op = ViaOp::ShareExistingVia(id);
            }
            // Admission updates earlier holders. The new holder also needs
            // its exits clipped against geometry staged before it in this trial.
            for &(net, rule, ref path) in &prior {
                if net != b.net && !b.exits.is_empty() {
                    let gap = w.clearance(net).max(w.clearance(&b.net));
                    b.exits
                        .retain(|e| !blocks(e, path, rule, gap, w.hole_copper(), j.rule.width));
                    if b.exits.is_empty() {
                        return Err(Rejection::ReservationConflict);
                    }
                }
            }
            let target = b
                .exits
                .first()
                .map_or(j.layers[0], |e| e.class.target_layer);
            let path = b.geometry.path(target);
            let next = admission(tx, w, &b.net, std::slice::from_ref(&path), j.rule)?;
            prior.push((&j.pad.net, j.rule, path));
            tx.stage_exits(next);
            let id = b.stage(tx, j.rule)?;
            if b.geometry.via_op == ViaOp::NewVia {
                created.push((i, a, id.ok_or(Rejection::InvalidObject)?))
            }
        }
        Ok(())
    })?;
    for obj in &tx.delta().added[start..] {
        if obj.kind == ObjectKind::Via {
            w.add_via(&obj.data)
        } else {
            w.add_track(&obj.data)
        }
    }
    Ok(())
}

fn plan(
    tx: &mut Transaction,
    w: &mut World,
    mut jobs: Vec<Job>,
    plane: Option<i64>,
    deadline: Instant,
    stats: &mut EscapeStats,
) -> usize {
    let req = tx.view().request();
    let rules = ResolvedRule::new(req, &crate::geometry::active(&req["board"]));
    let drill_gap = rules.same.max(rules.diff).max(rules.plated);
    let mut count = 0;
    for j in &mut jobs {
        if Instant::now() >= deadline {
            break;
        }
        j.refresh(w, &tx.view(), plane, deadline);
    }
    if Instant::now() >= deadline {
        relinquish(tx, "", true);
        return 0;
    }
    jobs.sort_by(|a, b| {
        a.pad
            .comp
            .cmp(&b.pad.comp)
            .then(a.pad.p.0.total_cmp(&b.pad.p.0))
            .then(a.pad.p.1.total_cmp(&b.pad.p.1))
            .then(a.owner.cmp(&b.owner))
    });
    let areas: Vec<_> = jobs.iter().map(envelope).collect();
    let mut pending: BTreeSet<_> = (0..jobs.len()).collect();
    let mut groups = vec![];
    while let Some(first) = pending.pop_first() {
        let mut group = vec![first];
        let mut k = 0;
        while k < group.len() {
            if Instant::now() >= deadline {
                relinquish(tx, "", true);
                return 0;
            }
            let i = group[k];
            k += 1;
            let u = &jobs[i];
            pending.retain(|&j| {
                let v = &jobs[j];
                let gap = drill_gap
                    .max(w.clearance(&u.pad.net))
                    .max(w.clearance(&v.pad.net))
                    + u.rule.diameter.max(v.rule.diameter);
                let expand = |b: Bounds| Bounds::around(b.0, b.1, gap);
                if expand(areas[i]).intersects(expand(areas[j])) {
                    group.push(j);
                    false
                } else {
                    true
                }
            });
        }
        group.sort_unstable();
        groups.extend(group.chunks(MAX_JOBS).map(|c| c.to_vec()));
    }
    let mut slots: Vec<_> = jobs.into_iter().map(Some).collect();
    let initial = tx.delta().added.len();
    for group in groups {
        if Instant::now() >= deadline {
            break;
        }
        let mut chunk: Vec<_> = group.iter().map(|&i| slots[i].take().unwrap()).collect();
        // Lazy invalidation also covers sites made shareable by an earlier chunk.
        for j in &mut chunk {
            if tx.delta().added[initial..].iter().any(|o| {
                let gap = drill_gap
                    .max(rules.hole_copper)
                    .max(w.clearance(&j.pad.net))
                    .max(w.clearance(s(&o.data["net"])));
                o.bounds.intersects(Bounds::around(
                    j.pad.p,
                    j.pad.p,
                    j.radius + gap + j.rule.diameter + j.rule.width,
                ))
            }) {
                j.refresh(w, &tx.view(), plane, deadline)
            }
        }
        let mut order = vec![(0, 0)];
        if chunk.len() > 1 {
            order = solve(&mut chunk, w, drill_gap, deadline, stats);
            if order.is_empty() {
                continue;
            }
            if commit(tx, w, &chunk, &order).is_ok() {
                count += order.len();
                stats.joint_escape_commits += 1;
                stats.joint_escape_pins_escaped += order.len();
                continue;
            }
            stats.rollbacks += 1;
        }
        let mut changed = false;
        for (i, a) in order {
            let preferred = if changed {
                let site = chunk[i].bundles[a].geometry.site();
                chunk[i].refresh(w, &tx.view(), plane, deadline);
                chunk[i]
                    .bundles
                    .iter()
                    .position(|b| distance(b.geometry.site(), site) <= 1e-6)
            } else {
                (a < chunk[i].bundles.len()).then_some(a)
            };
            let mut conflict = false;
            for k in preferred
                .into_iter()
                .chain((0..chunk[i].bundles.len()).filter(|&k| Some(k) != preferred))
            {
                if Instant::now() >= deadline {
                    break;
                }
                match commit(tx, w, &chunk, &[(i, k)]) {
                    Ok(()) => {
                        count += 1;
                        changed = true;
                        conflict = false;
                        break;
                    }
                    Err(Rejection::ReservationConflict) => conflict = true,
                    Err(_) => stats.rollbacks += 1,
                }
            }
            if conflict {
                stats.conflicts.push(chunk[i].pad.net.clone());
                denied(tx, &chunk[i].pad.net);
            }
        }
    }
    if Instant::now() >= deadline {
        relinquish(tx, "", true)
    }
    count
}

pub(crate) fn allocate(
    run: &mut Session,
    pads: &[&Pad],
    plane: Option<i64>,
    dense: &BTreeSet<String>,
    deadline: Instant,
) -> EscapeStats {
    if Instant::now() >= deadline {
        return EscapeStats::default();
    }
    let mut stats = EscapeStats::default();
    let realized = plane.filter(|_| crate::pour::enabled(run.req)).map(|l| {
        let pours = crate::pour::plane_pours(run.req, &run.world, &[l]);
        crate::pour::RealizedPlanes::build(run.req, &run.world, &pours)
    });
    let jobs: Vec<_> = pads
        .iter()
        .take_while(|_| Instant::now() < deadline)
        .filter_map(|&p| {
            Job::new(
                run,
                p,
                plane,
                pads,
                plane.is_none() && !dense.is_empty() && dense.contains(&key(p)),
            )
        })
        .take(if plane.is_some() {
            usize::MAX
        } else {
            MAX_JOBS + 1
        })
        .map(|mut j| {
            j.realized = realized.as_ref();
            j
        })
        .collect();
    // Speculative locks must fit one joint solve. Leave larger batches
    // to ordinary routing instead of locking a timing-dependent prefix.
    if plane.is_none() && jobs.len() > MAX_JOBS {
        return stats;
    }
    if jobs.is_empty() || Instant::now() >= deadline {
        return stats;
    }
    let mut base = ImmutableBase::resume(run.req, &run.escapes, Some((&run.tracks, &run.vias)));
    let mut tx = base.begin();
    let mut w = run.world.clone();
    let count = plan(&mut tx, &mut w, jobs, plane, deadline, &mut stats);
    let ids: BTreeSet<_> = tx.delta().added.iter().map(|o| o.id).collect();
    if tx.commit().is_err() {
        stats.rollbacks += count;
        stats.joint_escape_commits = 0;
        stats.joint_escape_pins_escaped = 0;
        return stats;
    }
    base.publish_ledger(&mut run.escapes);
    for obj in base
        .view()
        .visible_objects()
        .into_iter()
        .filter(|o| ids.contains(&o.id))
    {
        run.add(obj.data.clone(), obj.kind == ObjectKind::Via)
    }
    stats.commits = count;
    stats
}

/// Keep prospective neck copper out of both the routing index and the
/// electrical partition until its complete branch passes validation.
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    pub(crate) landing: Vertex,
    pub(crate) transition: Vertex,
}

pub(crate) fn prefers_neck(p: &Pad, r: Rule) -> bool {
    // Twice the centre inset gives the minor dimension even on rotated lands.
    let minor = -2. * crate::contact::gap(p, p.p);
    p.smd && r.neck_width.is_some() && minor > 0. && minor < r.width - 1e-4
}

pub(crate) fn transitions(
    w: &World,
    deadline: Instant,
    p: &Pad,
    r: Rule,
    width: f64,
    gap: f64,
) -> Vec<Entry> {
    let mut entries = Vec::new();
    let n = w.bind(&p.net);
    let radius = (r.neck_max_len - 0.02).min(0.95 * r.neck_max_len);
    if radius <= 0. {
        return entries;
    }
    let steps = ((radius / 0.04).ceil() as usize).clamp(1, 64);
    let narrow = Rule { width, ..r };
    let full = crate::terminal(p, w, r);
    let proactive = !full.is_empty() && prefers_neck(p, r);
    for q in crate::contact::contacts_with_clearance(p, w, narrow, gap) {
        // Prefer the first legal landing (centre first) on accessible pads.
        if proactive && !entries.is_empty() {
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        for &layer in &p.layers {
            for ray in 0..8 {
                let (dy, dx) = (ray as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
                for i in 1..=steps {
                    let len = radius * i as f64 / steps as f64;
                    let t = crate::overlay::rounded((q.0 + dx * len, q.1 + dy * len));
                    // Keep the nominal end cap outside the pad and its clearance.
                    if proactive && crate::contact::gap(p, t) < r.width * 0.5 + w.clearance(&p.net)
                    {
                        continue;
                    }
                    if !w.validate_track_with_clearance(n, layer, q, t, width, gap) {
                        break;
                    }
                    if distance(q, t) > 1e-7 && w.validate_track(n, layer, t, t, r.width) {
                        // A downstream search miss alone never authorizes
                        // narrowing a locally accessible full-width exit.
                        if !proactive
                            && (w.validate_track(n, layer, q, t, r.width)
                                || full.iter().any(|&(a, l)| {
                                    l == layer && w.validate_track(n, l, a, t, r.width)
                                }))
                        {
                            continue;
                        }
                        entries.push(Entry {
                            landing: (q, layer),
                            transition: (t, layer),
                        });
                        break;
                    }
                }
            }
        }
    }
    entries.sort_by(|a, b| {
        distance(a.landing.0, a.transition.0).total_cmp(&distance(b.landing.0, b.transition.0))
    });
    entries
}

fn publish_entry(
    run: &mut Session,
    state: (
        &mut ImmutableBase<'_>,
        &mut crate::views::ElectricalConnectivityView,
    ),
    pad: &Pad,
    pads: &[&Pad],
    r: Rule,
    trunk: &[Vertex],
    stubs: &[Entry],
) -> bool {
    use crate::views::ElectricalConnectivityView as View;
    let n = &pad.net;
    let (base, before) = state;
    let mut tx = base.begin();
    for (item, via) in run.path_objects(n, trunk, r) {
        let kind = if via {
            ObjectKind::Via
        } else {
            ObjectKind::Track
        };
        if tx.stage_add(kind, item).is_err() {
            return false;
        }
    }
    let mut swept = trunk.to_vec();
    for e in stubs {
        let ((a, layer), (b, _)) = (e.landing, e.transition);
        if tx
            .stage_add(
                ObjectKind::Track,
                json!({"net":n,"layer_id":layer,
            "start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1,
            "width_mm":r.neck_width}),
            )
            .is_err()
        {
            return false;
        }
        if swept.first() == Some(&e.transition) {
            swept.insert(0, e.landing);
        } else {
            if swept.is_empty() {
                swept.push(e.transition);
            }
            swept.push(e.landing);
        }
    }
    let after = View::on_net(&tx.view(), n);
    if !crate::connectivity::gained_endpoint(before, &after, pad, pads) {
        return false;
    }
    let ledger = run.escapes.clone();
    if !permit_path(run, n, &swept, r) {
        return false;
    }
    let additions = tx.delta().added.clone();
    if !tx.commit_before(run.deadline) {
        run.escapes = ledger;
        return false;
    }
    *before = after;
    // Rebuild to pick up certified neck margins and invalidate derived fills.
    let mut rebuilt = base.view().routing_world();
    rebuilt.inherit_negotiation(&run.world);
    rebuilt.congestion = run.world.congestion.take();
    run.world = rebuilt;
    for o in additions {
        run.ids.insert(s(&o.data["id"]).to_string());
        if o.kind == ObjectKind::Via {
            run.vias.push(o.data);
        } else {
            run.tracks.push(o.data);
        }
    }
    run.world.seed_demand(&run.tracks, &run.vias);
    true
}

pub(crate) fn recover_pad_entries(
    run: &mut Session,
    n: &str,
    pads: &[&Pad],
    missing: &[&Pad],
    r: Rule,
    listed_only: bool,
) -> bool {
    use crate::views::{pad_key, ElectricalConnectivityView as View};
    let Some(width) = r.neck_width else {
        return false;
    };
    let gap = r.neck_clearance.unwrap_or_else(|| run.world.clearance(n));
    let layers: Vec<_> = run
        .layers
        .iter()
        .copied()
        .filter(|&l| run.world.route_layer(n, l))
        .collect();
    // A successful transaction advances both base and view. Failed attempts
    // leave the connectivity snapshot valid for the next singleton.
    let mut base = ImmutableBase::from_routing(run.req, &run.tracks, &run.vias);
    let mut view = View::on_net(&base.view(), n);
    let mut roots = view.terminals();
    let mut counts = BTreeMap::new();
    for p in pads {
        *counts.entry(roots[&pad_key(p)]).or_insert(0usize) += 1;
    }
    let others = pads
        .iter()
        .filter(|p| !listed_only && !missing.iter().any(|q| std::ptr::eq(**p, *q)));
    let jobs: Vec<_> = missing
        .iter()
        .chain(others)
        .copied()
        .filter(|p| counts[&roots[&pad_key(p)]] == 1)
        .collect();
    for p in jobs {
        if Instant::now() >= run.deadline {
            break;
        }
        let root = roots[&pad_key(p)];
        let mut peers: Vec<_> = pads
            .iter()
            .copied()
            .filter(|q| roots[&pad_key(q)] != root)
            .collect();
        if peers.is_empty() {
            return true;
        }
        if peers.len() + 1 != pads.len() {
            continue;
        }
        peers.sort_by(|a, b| distance(p.p, a.p).total_cmp(&distance(p.p, b.p)));
        let mut taps = view.taps(n);
        let mut targets = vec![];
        for q in &peers {
            // Do not bypass another narrow pad's entry by targeting it at
            // nominal width. Prefer an existing trunk or a wider peer.
            if !prefers_neck(q, r) {
                targets.extend(crate::terminal(q, &run.world, r));
            }
            targets.extend(
                taps.remove(&roots[&pad_key(q)])
                    .into_iter()
                    .flatten()
                    .filter(|&(a, l)| {
                        run.world
                            .validate_track(run.world.bind(n), l, a, a, r.width)
                    }),
            );
        }
        let starts = transitions(&run.world, run.deadline, p, r, width, gap);
        let mut ends = vec![];
        if targets.is_empty() {
            ends = transitions(&run.world, run.deadline, peers[0], r, width, gap);
            targets.extend(ends.iter().map(|e| e.transition));
        }
        if !starts.is_empty() && !targets.is_empty() {
            let source: Vec<_> = starts.iter().map(|e| e.transition).collect();
            match run.search(n, r, &layers, 5).wire(&source, &targets) {
                Ok(route) => {
                    run.metrics.observe(route.metrics);
                    let path = route.vertices;
                    let mut stubs = vec![];
                    for (options, endpoint) in [(&starts, path.first()), (&ends, path.last())] {
                        if let Some(e) = options.iter().find(|e| Some(&e.transition) == endpoint) {
                            stubs.push(*e);
                        }
                    }
                    if stubs.len() == 1 + usize::from(!ends.is_empty())
                        && publish_entry(run, (&mut base, &mut view), p, pads, r, &path, &stubs)
                    {
                        roots = view.terminals();
                        continue;
                    }
                }
                Err(err) => {
                    run.metrics.observe(err.metrics);
                    run.failures.push(json!(err));
                }
            }
        }
        // Within one authorized length a second land can be reached directly,
        // even when neither land admits a nominal transition.
        let narrow = Rule { width, ..r };
        let from = crate::contact::contacts_with_clearance(p, &run.world, narrow, gap);
        'direct: for q in peers {
            if Instant::now() >= run.deadline {
                break;
            }
            for b in crate::contact::contacts_with_clearance(q, &run.world, narrow, gap) {
                for &a in &from {
                    let d = distance(a, b);
                    if d <= 1e-7 || d > (r.neck_max_len - 0.02).min(0.95 * r.neck_max_len) {
                        continue;
                    }
                    for &l in &p.layers {
                        let entry = Entry {
                            landing: (a, l),
                            transition: (b, l),
                        };
                        if q.layers.contains(&l)
                            && !run
                                .world
                                .validate_track(run.world.bind(n), l, a, b, r.width)
                            && run.world.validate_track_with_clearance(
                                run.world.bind(n),
                                l,
                                a,
                                b,
                                width,
                                gap,
                            )
                            && publish_entry(run, (&mut base, &mut view), p, pads, r, &[], &[entry])
                        {
                            roots = view.terminals();
                            break 'direct;
                        }
                    }
                }
            }
        }
    }
    pads.windows(2)
        .all(|pair| roots[&pad_key(pair[0])] == roots[&pad_key(pair[1])])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transaction::obs_snapshot;

    #[test]
    fn accessible_fine_pitch_entry_preserves_neighbor_escape() {
        let req = json!({"board":{"active_copper_layers":[1],"components":[
            {"id":"source","x_mm":2.,"y_mm":2.,"pads":[
                {"pad_id":"a","net":"feed","layer_id":1,"width_mm":0.25,"height_mm":0.25},
                {"pad_id":"b","net":"signal","layer_id":1,"rel_y_mm":0.5,"width_mm":0.25,"height_mm":0.25}]},
            {"id":"sink","x_mm":6.,"y_mm":2.,"pads":[
                {"pad_id":"a","net":"feed","layer_id":1,"width_mm":0.4,"height_mm":0.4},
                {"pad_id":"b","net":"signal","layer_id":1,"rel_y_mm":0.5,"width_mm":0.2,"height_mm":0.2}]}]},
            "contract":{"net_classes":[{"nets":["feed"],"width_mm":0.4,"clearance_mm":0.15,
                "width_profile":{"nominal_width_mm":0.4,"neck_down":{"min_width_mm":0.2,"max_length_mm":1.25}}},
                {"nets":["signal"],"width_mm":0.2,"clearance_mm":0.15}]},
            "placement":{},"target_nets":["feed","signal"]});
        let run = |r: Value| crate::route(serde_json::from_value(r).unwrap()).unwrap();
        let mut nominal = req.clone();
        nominal["contract"]["net_classes"][0]["width_profile"] = Value::Null;
        assert_eq!(run(nominal)["feedback"]["converged"], true);
        let result = run(req);
        assert_eq!(result["feedback"]["converged"], true, "{result}");
        let tracks = arr(&result["result"]["tracks"]);
        assert!(tracks.iter().any(|t| t["net"] == "signal"));
        assert!(tracks
            .iter()
            .any(|t| t["net"] == "feed" && t["width_mm"] == 0.4));
        let mut length = 0.;
        for t in tracks
            .iter()
            .filter(|t| t["net"] == "feed" && f(&t["width_mm"]) < 0.4)
        {
            assert_eq!(t["width_mm"], 0.2);
            let pts = crate::geometry::track_points(t);
            assert!(pts.contains(&(2., 2.)));
            length += distance(pts[0], pts[1]);
        }
        assert!(length > 0.4 && length <= 1.25, "{result}");
    }

    #[test]
    fn pad_entry_is_atomic_and_anchored() {
        let mut req = json!({"board":{"active_copper_layers":[1],"components":[
            {"id":"a","x_mm":2.,"y_mm":2.,"pads":[
                {"pad_id":"p","net":"n","layer_id":1,"width_mm":0.2,"height_mm":0.2},
                {"pad_id":"u","net":"guard","layer_id":1,"rel_y_mm":0.43,"width_mm":0.8,"height_mm":0.2},
                {"pad_id":"v","net":"guard","layer_id":1,"rel_y_mm":-0.43,"width_mm":0.8,"height_mm":0.2}]},
            {"id":"b","x_mm":6.,"y_mm":2.,"pads":[
                {"pad_id":"p","net":"n","layer_id":1,"width_mm":0.2,"height_mm":0.2}]}]},
            "contract":{"net_classes":[{"nets":["n"],"width_mm":0.4,"clearance_mm":0.15,
                "width_profile":{"nominal_width_mm":0.4,"neck_down":{"min_width_mm":0.2,"max_length_mm":1.}}}]},
            "placement":{},"target_nets":["n"]});
        let run = |r: &Value| crate::route(serde_json::from_value(r.clone()).unwrap()).unwrap();
        let result = run(&req);
        assert_eq!(result["feedback"]["converged"], true, "{result}");
        for w in [0.2, 0.4] {
            assert!(
                arr(&result["result"]["tracks"])
                    .iter()
                    .any(|t| t["width_mm"] == w),
                "{result}"
            );
        }
        let mut base = ImmutableBase::new(&req);
        let mut tx = base.begin();
        tx.stage_add(
            ObjectKind::Track,
            json!({"net":"n","width_mm":0.2,"layer_id":1,
            "start_x_mm":4.,"start_y_mm":2.,"end_x_mm":4.5,"end_y_mm":2.}),
        )
        .unwrap();
        assert!(matches!(tx.validate(), Err(Rejection::Constraint(_))));
        req["contract"]["net_classes"][0]["width_profile"]["neck_down"]["max_length_mm"] =
            json!(0.1);
        assert!(arr(&run(&req)["result"]["tracks"]).is_empty());
    }

    fn request() -> Value {
        json!({"board":{"components":[{"id":"U","pads":[
            {"pad_id":"a","net":"N","rel_x_mm":-2.,"width_mm":0.5,"height_mm":0.5,"layer_id":1},
            {"pad_id":"b","net":"N","rel_x_mm":2.,"width_mm":0.5,"height_mm":0.5,"layer_id":2}
        ]}],"tracks":[{"id":"rear","net":"N","layer_id":2,"width_mm":0.2,"start_x_mm":0.,
            "start_y_mm":0.,"end_x_mm":2.,"end_y_mm":0.}]},"resolved_rules":{"same_net_drill_clearance_mm":0.25}})
    }
    fn exit(x: f64) -> ExitAlternative {
        ExitAlternative {
            from: (0., 0.),
            to: (x, 0.),
            class: EscapeEquivClass {
                exit_quadrant: if x > 0. { 0 } else { 2 },
                via_region_bucket: (0, 0),
                target_layer: 2,
                bottleneck_id: "channel".into(),
            },
        }
    }
    fn bundle(owner: &str, via_op: ViaOp) -> EscapeBundle {
        EscapeBundle {
            owner: owner.into(),
            net: "N".into(),
            geometry: RequiredGeometry {
                contact_pt: (-2., 0.),
                layer: 1,
                stub_segments: vec![(0., 0.)],
                via_op,
            },
            exits: vec![exit(1.), exit(-1.)],
            truncated: false,
        }
    }
    #[test]
    fn f09_i3_i6_bundle_rejection_restores_joint_via_and_certain_partition() {
        let req = request();
        let r = rule(&req, "N");
        let mut base = ImmutableBase::new(&req);
        let original = obs_snapshot(&base.view());
        let mut tx = base.begin();
        let id = bundle("A", ViaOp::NewVia)
            .stage(&mut tx, r)
            .unwrap()
            .unwrap();
        tx.validate().unwrap();
        let before = obs_snapshot(&tx.view());
        assert_eq!(before.electrical_partition["N"].len(), 1);
        let result = tx.try_bundle(|t| {
            bundle("B", ViaOp::ShareExistingVia(id)).stage(t, r)?;
            assert_eq!(t.view().explicit_users(id).len(), 2);
            let mut collision = bundle("C", ViaOp::NewVia);
            collision.geometry.stub_segments = vec![(0.54, 0.)];
            collision.stage(t, r)
        });
        assert!(matches!(result, Err(Rejection::Conflict(_))));
        assert_eq!(before, obs_snapshot(&tx.view()));
        tx.stage_resource_change(ResourceChange::Unbind(id, "A".into()))
            .unwrap();
        assert!(!tx.view().visible_objects().iter().any(|o| o.id == id));
        assert!(tx.view().exits().is_empty());
        tx.rollback();
        assert_eq!(original, obs_snapshot(&base.view()));
    }
    #[test]
    fn shared_site_tolerates_roundoff_only() {
        let req = request();
        let mut base = ImmutableBase::new(&req);
        let mut tx = base.begin();
        let r = rule(&req, "N");
        let id = bundle("A", ViaOp::NewVia)
            .stage(&mut tx, r)
            .unwrap()
            .unwrap();
        let mut leg = bundle("B", ViaOp::ShareExistingVia(id));
        leg.geometry.stub_segments[0].0 = 5e-7;
        tx.try_bundle(|tx| leg.stage(tx, r)).unwrap();
        leg.geometry.stub_segments[0].0 = 2e-6;
        assert_eq!(
            tx.try_bundle(|tx| leg.stage(tx, r)),
            Err(Rejection::InvalidObject)
        );
        tx.commit().unwrap();
    }
    #[test]
    fn f22_committed_trunk_survives_rollback_of_both_bundles() {
        let mut req = request();
        req["board"]["vias"] =
            json!([{"id":"trunk","net":"N","x_mm":0.,"y_mm":0.,"diameter_mm":0.6,"drill_mm":0.3}]);
        let mut base = ImmutableBase::new(&req);
        let before = obs_snapshot(&base.view());
        let id = *before.resource_users.keys().next().unwrap();
        let mut tx = base.begin();
        for owner in ["A", "B"] {
            bundle(owner, ViaOp::ShareExistingVia(id))
                .stage(&mut tx, rule(&req, "N"))
                .unwrap();
        }
        assert_eq!(tx.view().explicit_users(id).len(), 2);
        tx.validate().unwrap();
        tx.rollback();
        assert_eq!(before, obs_snapshot(&base.view()));
    }
    #[test]
    fn f10_crossing_switches_exit_and_hard_leases_expire() {
        let req = json!({"board":{}});
        let mut base = ImmutableBase::new(&req);
        let w = World::new(&req);
        let r = rule(&req, "N");
        let mut tx = base.begin();
        let a = bundle("A", ViaOp::NewVia);
        a.stage(&mut tx, r).unwrap();
        assert_eq!(
            tx.view().exits()["A"].kind,
            ReservationKind::SoftReservation
        );
        let b = EscapeBundle {
            owner: "B".into(),
            net: "M".into(),
            geometry: RequiredGeometry {
                contact_pt: (1., -0.8),
                layer: 2,
                stub_segments: vec![(1., 0.8)],
                via_op: ViaOp::NewVia,
            },
            exits: vec![ExitAlternative {
                from: (1., 0.8),
                to: (1., 1.5),
                class: EscapeEquivClass {
                    target_layer: 1,
                    ..exit(1.).class
                },
            }],
            truncated: false,
        };
        let paths = [b.geometry.path(1)];
        let next = admission(&tx, &w, "M", &paths, r).unwrap();
        assert_eq!(next["A"].kind, ReservationKind::HardReservation);
        assert_eq!(next["A"].alternatives.len(), 1);
        assert_eq!(next["A"].alternatives[0].to, (-1., 0.));
        tx.stage_exits(next);
        b.stage(&mut tx, r).unwrap();
        tx.commit().unwrap();
        assert_eq!(
            base.view().exits()["A"].world_revision,
            base.view().version().0
        );
        assert_eq!(base.view().resource_users().len(), 2);
        let mut tx = base.begin();
        let mut cycle = ExitLeases::new();
        for name in ["A", "B", "C"] {
            cycle.insert(
                name.into(),
                ExitLease {
                    net: name.into(),
                    ..tx.view().exits()["A"].clone()
                },
            );
        }
        tx.stage_exits(cycle);
        for n in ["A", "B", "C"] {
            let path = vec![((-1., -1.), 2), ((-1., 1.), 2)];
            assert!(matches!(
                admission(&tx, &w, n, &[path], r),
                Err(Rejection::ReservationConflict)
            ));
        }
        for _ in 0..HARD_TTL {
            tx.stage_exits(admission(&tx, &w, "other", &[], r).unwrap());
        }
        assert!(tx.view().exits().is_empty());
    }
    #[test]
    fn f10_truncation_prevents_hardening() {
        let req = json!({"board":{}});
        let mut base = ImmutableBase::new(&req);
        let mut tx = base.begin();
        let mut b = bundle("A", ViaOp::NewVia);
        b.truncated = true;
        let r = rule(&req, "N");
        b.stage(&mut tx, r).unwrap();
        let path = vec![((1., -1.), 2), ((1., 1.), 2)];
        let next = admission(&tx, &World::new(&req), "other", &[path], r).unwrap();
        assert_eq!(next["A"].kind, ReservationKind::SoftReservation);
    }
    #[test]
    fn rejected_site_retries_without_publishing_its_stub() {
        let req = request();
        let pads = crate::geometry::pads(&req);
        let pad = &pads[0];
        let deadline = Instant::now() + std::time::Duration::from_secs(3);
        let mut w = World::new(&req);
        let r = rule(&req, &pad.net);
        let mut job = Job {
            realized: None,
            pad,
            owner: key(pad),
            share: false,
            rule: r,
            contacts: contacts(pad, &w, r),
            layers: vec![2],
            radius: 2.,
            bottleneck: String::new(),
            bundles: vec![],
        };
        // Simulate a stale candidate list. Only the transaction sees the
        // foreign track at the first proposed landing.
        let preview = ImmutableBase::new(&req);
        job.refresh(&w, &preview.view(), Some(2), deadline);
        let site = job.bundles[0].geometry.site();
        let obstacle = json!({"id":"guard","net":"foreign","layer_id":2,
            "start_x_mm":site.0,"start_y_mm":site.1,
            "end_x_mm":site.0 + 0.1,"end_y_mm":site.1,"width_mm":r.width});
        let mut base = ImmutableBase::from_routing(&req, &[obstacle], &[]);
        let mut tx = base.begin();
        let mut stats = EscapeStats::default();
        assert_eq!(
            plan(&mut tx, &mut w, vec![job], Some(2), deadline, &mut stats),
            1
        );
        assert!(stats.rollbacks > 0);
        let added = &tx.delta().added;
        assert_eq!(
            added.iter().filter(|o| o.kind == ObjectKind::Via).count(),
            1
        );
        assert_ne!(xy(&added.last().unwrap().data), site);
        assert!(added.iter().all(|o| o.kind != ObjectKind::Track
            || (f(&o.data["end_x_mm"]), f(&o.data["end_y_mm"])) != site));
        tx.commit().unwrap();
    }
    #[test]
    fn confined_planar_peers_do_not_need_pre_drilling() {
        let mut req = request();
        req["board"]["components"][0]["pads"][1]["layer_id"] = json!(1);
        let mut run = Session {
            req: &req,
            world: World::new(&req),
            tracks: vec![],
            vias: vec![],
            layers: vec![1, 2],
            pitch: 0.15,
            deadline: Instant::now() + std::time::Duration::from_secs(2),
            prices: vec![],
            ids: Default::default(),
            metrics: Default::default(),
            telemetry: Default::default(),
            failures: vec![],
            escapes: Default::default(),
        };
        for y in [-0.47, 0.47] {
            run.world
                .add_track(&json!({"id":format!("guard{y}"),"net":"guard","layer_id":1,
                "start_x_mm":-4.,"start_y_mm":y,"end_x_mm":4.,"end_y_mm":y,"width_mm":0.2}));
        }
        let pads = crate::geometry::pads(&req);
        let peers: Vec<_> = pads.iter().collect();
        assert_eq!(peers.len(), 2);
        assert!(Job::new(&run, peers[0], None, &[], false).is_some());
        assert!(Job::new(&run, peers[0], None, &peers, false).is_none());
    }
    #[test]
    fn plane_escapes_reuse_a_shared_junction_unless_independent() {
        for (delta, separate) in [(0.6, false), (1., false), (1., true)] {
            let req = json!({"board":{"active_copper_layers":[1,7,8,2],"plane_layer_nets":{"7":"link"},
                "components":[{"id":"u","x_mm":3.,"y_mm":4.,"pads":[
                  {"pad_id":"a","net":"link","width_mm":0.4,"height_mm":0.4,"layer_id":1},
                  {"pad_id":"b","net":"link","rel_x_mm":delta,"width_mm":0.4,"height_mm":0.4,"layer_id":1}]}]},
                "placement":{},"contract":{"net_classes":[{"nets":["link"],"width_mm":0.2,"clearance_mm":0.15,"independent_branches":separate}]}});
            let result = crate::route(serde_json::from_value(req).unwrap()).unwrap();
            assert_eq!(
                arr(&result["result"]["vias"]).len(),
                if separate { 2 } else { 1 },
                "{result}"
            );
            assert_eq!(result["feedback"]["converged"], true, "{result}");
        }
    }
}
