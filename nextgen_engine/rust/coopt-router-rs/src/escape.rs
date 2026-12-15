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
    net: String,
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
fn admission(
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

fn key(p: &Pad) -> String {
    format!("{}:{}:{}:{:.6}:{:.6}", p.comp, p.id, p.number, p.p.0, p.p.1)
}

fn independent(req: &Value, p: &Pad) -> bool {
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

struct Job<'a> {
    pad: &'a Pad,
    owner: String,
    share: bool,
    rule: Rule,
    contacts: Vec<Pt>,
    layers: Vec<i64>,
    radius: f64,
    bottleneck: String,
    bundles: Vec<EscapeBundle>,
    dof: usize,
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
    fn new(run: &Session, p: &'a Pad, plane: Option<i64>, peers: &[&Pad]) -> Option<Self> {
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
            .filter(|&k| k != l && plane.is_none_or(|z| z == k) && w.route_layer(&p.net, k))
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
        let radius = reach + 2. * r.diameter + 2. * w.clearance(&p.net);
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
            let threshold = if tight { 3 } else { 2 };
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
                    && crate::contact::quality(peer, peer.p, r.width)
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
            dof: 0,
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
        self.dof = 0;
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
        // First viable site per escape ray. Directional enumeration for
        // each chosen site is complete, even when radial retries are bounded.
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
            for i in 0..=10 {
                let b = if i == 0 {
                    self.contacts[0]
                } else {
                    shift(origin, d, step * i as f64)
                };
                if distance(b, p.p) > self.radius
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
                    self.bundles.push(bundle);
                    break;
                }
            }
        }
        let rank = |b: &EscapeBundle| match b.geometry.via_op {
            ViaOp::None => 0,
            ViaOp::ShareExistingVia(_) => 1,
            ViaOp::NewVia => 2,
        };
        self.bundles.sort_by(|a, b| {
            rank(a).cmp(&rank(b)).then_with(|| {
                distance(p.p, a.geometry.site()).total_cmp(&distance(p.p, b.geometry.site()))
            })
        });
        self.dof = self
            .bundles
            .iter()
            .flat_map(|b| b.exits.iter().map(|e| &e.class))
            .collect::<BTreeSet<_>>()
            .len()
            + self.bundles.iter().filter(|b| b.exits.is_empty()).count();
    }
}

// Both legs of a joint escape are staged in the same transaction. A
// neighbouring same-component pad may share this site only if the branch
// intent and both contact paths permit it.
fn cluster(
    j: &Job,
    others: &[Job],
    b: &EscapeBundle,
    w: &World,
) -> Option<(usize, RequiredGeometry)> {
    if !j.share || b.geometry.via_op == ViaOp::None {
        return None;
    }
    let p = j.pad;
    let site = b.geometry.site();
    others
        .iter()
        .enumerate()
        .filter(|(_, q)| {
            q.share
                && q.pad.comp == p.comp
                && q.pad.net == p.net
                && q.pad.layers == p.layers
                && distance(q.pad.p, site) <= q.radius
                && q.contacts
                    .iter()
                    .any(|&pt| gap_to(pt, &p.shape, p.radius) <= j.rule.width + w.clearance(&p.net))
        })
        .filter_map(|(i, q)| q.stub(w, site, ViaOp::None).map(|g| (i, g)))
        .min_by(|a, b| distance(a.1.contact_pt, site).total_cmp(&distance(b.1.contact_pt, site)))
}

fn plan(
    tx: &mut Transaction,
    w: &mut World,
    mut jobs: Vec<Job>,
    plane: Option<i64>,
    deadline: Instant,
    stats: &mut EscapeStats,
) -> usize {
    let mut count = 0;
    let req = tx.view().request();
    let rules = ResolvedRule::new(req, &crate::geometry::active(&req["board"]));
    let drill_gap = rules
        .same
        .max(rules.diff)
        .max(rules.plated)
        .max(rules.hole_copper);
    for j in &mut jobs {
        if Instant::now() >= deadline {
            break;
        }
        j.refresh(w, &tx.view(), plane, deadline)
    }
    while !jobs.is_empty() && Instant::now() < deadline {
        let idx = jobs
            .iter()
            .enumerate()
            .min_by_key(|(_, j)| (j.dof, &j.owner))
            .unwrap()
            .0;
        let job = jobs.swap_remove(idx);
        let mut conflict = false;
        let mut accepted = false;
        for b in &job.bundles {
            if Instant::now() >= deadline {
                break;
            }
            let target = b
                .exits
                .first()
                .map_or(job.layers[0], |e| e.class.target_layer);
            let mut paths = vec![b.geometry.path(target)];
            let partner = cluster(&job, &jobs, b, w);
            if let Some((_, g)) = &partner {
                paths.push(g.path(target))
            }
            let Ok(next) = admission(tx, w, &b.net, &paths, job.rule) else {
                conflict = true;
                continue;
            };
            let start = tx.delta().added.len();
            let staged = tx.try_bundle(|tx| {
                tx.stage_exits(next);
                let id = b.stage(tx, job.rule)?;
                if let Some((i, mut g)) = partner {
                    g.via_op = ViaOp::ShareExistingVia(id.ok_or(Rejection::InvalidObject)?);
                    let joint = EscapeBundle {
                        owner: jobs[i].owner.clone(),
                        geometry: g,
                        ..b.clone()
                    };
                    joint.stage(tx, job.rule)?;
                    return Ok(Some(i));
                }
                Ok(None)
            });
            let Ok(partner_index) = staged else {
                stats.rollbacks += 1;
                continue;
            };
            count += 1;
            if let Some(i) = partner_index {
                jobs.swap_remove(i);
                count += 1;
            }
            for obj in &tx.delta().added[start..] {
                if obj.kind == ObjectKind::Via {
                    w.add_via(&obj.data)
                } else {
                    w.add_track(&obj.data)
                }
            }
            // Invalidate only jobs whose site or launch neighbourhood can
            // intersect one of the added swept objects.
            for j in &mut jobs {
                let gap = w
                    .clearance(&b.net)
                    .max(w.clearance(&j.pad.net))
                    .max(drill_gap);
                let area = Bounds::around(
                    j.pad.p,
                    j.pad.p,
                    j.radius + gap + j.rule.diameter.max(j.rule.width) + j.rule.width,
                );
                if tx.delta().added[start..].iter().any(|obj| {
                    if !obj.bounds.intersects(area) {
                        return false;
                    }
                    // A new shareable site creates DOF even when it does
                    // not conflict with any previously sampled ray.
                    if obj.kind == ObjectKind::Via && j.share && j.pad.net == b.net {
                        return true;
                    }
                    let sweep = Bounds::around(
                        obj.bounds.0,
                        obj.bounds.1,
                        gap + j.rule.diameter.max(j.rule.width) * 0.5,
                    );
                    j.bundles.iter().any(|candidate| {
                        let g = &candidate.geometry;
                        sweep.intersects(Bounds::around(g.contact_pt, g.site(), 0.))
                            || candidate
                                .exits
                                .iter()
                                .any(|e| sweep.intersects(Bounds::around(e.from, e.to, 0.)))
                    })
                }) {
                    j.refresh(w, &tx.view(), plane, deadline)
                }
            }
            accepted = true;
            break;
        }
        if !accepted && conflict {
            stats.conflicts.push(job.pad.net.clone());
            denied(tx, &job.pad.net);
        }
    }
    if Instant::now() >= deadline {
        relinquish(tx, "", true)
    }
    count
}

pub(crate) fn allocate(run: &mut Session, pads: &[&Pad], plane: Option<i64>) -> EscapeStats {
    let mut stats = EscapeStats::default();
    let jobs: Vec<_> = pads
        .iter()
        .take_while(|_| Instant::now() < run.deadline)
        .filter_map(|&p| Job::new(run, p, plane, pads))
        .collect();
    if jobs.is_empty() || Instant::now() >= run.deadline {
        return stats;
    }
    let mut base = ImmutableBase::resume(run.req, &run.escapes, Some((&run.tracks, &run.vias)));
    let mut tx = base.begin();
    let mut w = run.world.clone();
    let count = plan(&mut tx, &mut w, jobs, plane, run.deadline, &mut stats);
    let ids: BTreeSet<_> = tx.delta().added.iter().map(|o| o.id).collect();
    if tx.commit().is_err() {
        stats.rollbacks += count;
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
    let radius = r.neck_max_len - 0.02;
    if radius <= 0. {
        return entries;
    }
    let steps = ((radius / 0.04).ceil() as usize).clamp(1, 64);
    let narrow = Rule { width, ..r };
    let full = crate::terminal(p, w, r);
    for q in crate::contact::contacts_with_clearance(p, w, narrow, gap) {
        if Instant::now() >= deadline {
            break;
        }
        for &layer in &p.layers {
            for ray in 0..8 {
                let (dy, dx) = (ray as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
                for i in 1..=steps {
                    let len = radius * i as f64 / steps as f64;
                    let t = crate::overlay::rounded((q.0 + dx * len, q.1 + dy * len));
                    if !w.validate_track_with_clearance(n, layer, q, t, width, gap) {
                        break;
                    }
                    if distance(q, t) > 1e-7 && w.validate_track(n, layer, t, t, r.width) {
                        // A downstream search miss alone never authorizes
                        // narrowing a locally accessible full-width exit.
                        if w.validate_track(n, layer, q, t, r.width)
                            || full
                                .iter()
                                .any(|&(a, l)| l == layer && w.validate_track(n, l, a, t, r.width))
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
    state: (&mut ImmutableBase<'_>, &mut crate::views::ElectricalConnectivityView),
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
    run: &mut Session, n: &str, pads: &[&Pad], missing: &[&Pad], r: Rule,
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
    let others = pads.iter().filter(|p| !missing.iter().any(|q| std::ptr::eq(**p, *q)));
    let jobs: Vec<_> = missing.iter().chain(others).copied()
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
            targets.extend(crate::terminal(q, &run.world, r));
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
                    if d <= 1e-7 || d > r.neck_max_len - 0.02 {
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
            pad,
            owner: key(pad),
            share: false,
            rule: r,
            contacts: contacts(pad, &w, r),
            layers: vec![2],
            radius: 2.,
            bottleneck: String::new(),
            bundles: vec![],
            dof: 0,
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
        assert!(Job::new(&run, peers[0], None, &[]).is_some());
        assert!(Job::new(&run, peers[0], None, &peers).is_none());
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
