//! A transaction exclusively borrows its base. Dropping it cancels all edits,
//! except the monotone ID allocations. Derived data borrows one immutable view.
pub use crate::geometry::Bounds;
use crate::{
    clearance::World,
    escape::{ExitLeases, Ledger},
    geometry::{active, ids, segment_distance, track_points, transform_pads, Pad, Polygon, Shape},
    protocol::{arr, f, preserved, s, via_land, xy},
    views::{ElectricalConnectivityView, IntendedTopologyView},
};
use rstar::{RTree, RTreeObject, AABB};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ObjectId(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageIndex(pub usize);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldRevision(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxnId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectKind {
    Pad,
    Zone,
    Track,
    Via,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MutationPolicy {
    Preserve,
    Replaceable,
    DerivedRebuildable,
}

#[derive(Clone, Debug)]
pub struct PhysicalObject {
    pub id: ObjectId,
    pub kind: ObjectKind,
    pub data: Value,
    pub pad: Option<Pad>,
    pub layers: Vec<i64>,
    pub policy: MutationPolicy,
    pub bounds: Bounds,
    pub drill: Option<Bounds>,
}

impl PhysicalObject {
    fn routed(id: ObjectId, kind: ObjectKind, data: Value, active: &[i64]) -> Self {
        let policy = if preserved(&data) {
            MutationPolicy::Preserve
        } else if data["mutation_policy"] == "derived_rebuildable" {
            MutationPolicy::DerivedRebuildable
        } else {
            MutationPolicy::Replaceable
        };
        let (layers, bounds, drill) = match kind {
            ObjectKind::Track => {
                let pts = track_points(&data);
                let mut b = Bounds(pts[0], pts[0]);
                for (x, y) in pts {
                    b.0 = ((b.0 .0).min(x), (b.0 .1).min(y));
                    b.1 = ((b.1 .0).max(x), (b.1 .1).max(y));
                }
                (
                    vec![data["layer_id"].as_i64().unwrap_or(1)],
                    Bounds::around(b.0, b.1, f(&data["width_mm"]) / 2.),
                    None,
                )
            }
            ObjectKind::Via => {
                let p = xy(&data);
                let d = f(&data["drill_mm"]) / 2.;
                let layers = active
                    .iter()
                    .copied()
                    .filter(|&l| {
                        if data["span_kind"] != "unknown_span" {
                            return via_land(&data, l);
                        }
                        let layers = arr(&data["layer_ids"]);
                        (layers.is_empty() || layers.iter().any(|id| *id == l || *id == 12))
                            && !arr(&data["unused_inner_layers"]).iter().any(|id| *id == l)
                    })
                    .collect();
                (
                    layers,
                    Bounds::around(p, p, f(&data["diameter_mm"]) / 2.),
                    (d > 0.).then(|| Bounds::around(p, p, d)),
                )
            }
            _ => unreachable!("static object"),
        };
        Self {
            id,
            kind,
            data,
            pad: None,
            layers,
            policy,
            bounds,
            drill,
        }
    }
    fn insert(&self, w: &mut World) {
        match self.kind {
            ObjectKind::Via => w.add_via(&self.data),
            ObjectKind::Track => w.add_track(&self.data),
            _ => (), // World::new already included static geometry
        }
    }
}

pub type ExplicitUsers = BTreeSet<String>;
pub type DeletionScope = BTreeSet<ObjectId>;
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Resource {
    pub owner: String,
    pub explicit_users: ExplicitUsers,
}
pub type ResourceUsers = BTreeMap<ObjectId, Resource>;
#[derive(Clone, Debug)]
pub enum ResourceChange {
    Bind(ObjectId, String),
    Unbind(ObjectId, String),
}
#[derive(Clone, Debug, Ord, PartialOrd, PartialEq, Eq)]
pub struct Reservation {
    pub key: String,
    pub owner: String,
    pub hard: bool,
}
pub type Reservations = BTreeSet<Reservation>;
#[derive(Clone, Debug)]
pub enum ReservationChange {
    Acquire(Reservation),
    Release(Reservation),
}

#[derive(Clone, Debug, PartialEq)]
struct Entry(StorageIndex, AABB<[f64; 2]>);
impl RTreeObject for Entry {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        self.1
    }
}
fn envelope(Bounds((x, y), (u, v)): Bounds) -> AABB<[f64; 2]> {
    AABB::from_corners([x, y], [u, v])
}
type DrillIndex = RTree<Entry>;

/// Indices are local to their own storage vector. Staged storage remains
/// append-only until publication, so no surviving entry ever needs rebasing.
#[derive(Clone, Debug, Default)]
struct OverlayIndex {
    copper: BTreeMap<i64, RTree<Entry>>,
    drills: DrillIndex,
    names: HashSet<String>,
}
impl OverlayIndex {
    fn update(&mut self, index: StorageIndex, object: &PhysicalObject, insert: bool) {
        let name = s(&object.data["id"]);
        if insert {
            self.names.insert(name.into());
        } else {
            self.names.remove(name);
        }
        let update = |tree: &mut RTree<Entry>, bounds| {
            let entry = Entry(index, envelope(bounds));
            if insert {
                tree.insert(entry);
            } else {
                let removed = tree.remove(&entry);
                debug_assert!(removed.is_some());
            }
        };
        for &layer in &object.layers {
            update(self.copper.entry(layer).or_default(), object.bounds);
        }
        if let Some(bounds) = object.drill {
            update(&mut self.drills, bounds);
        }
    }
}

pub struct ImmutableBase<'a> {
    request: &'a Value,
    static_rules: OnceLock<World>,
    layers: Vec<i64>,
    objects: Vec<PhysicalObject>,
    names: OnceLock<HashMap<String, Vec<ObjectId>>>,
    derived: BTreeMap<ObjectId, String>,
    copper: BTreeMap<i64, RTree<Entry>>,
    drills: DrillIndex,
    resource_users: ResourceUsers,
    reservations: Reservations,
    exit_leases: ExitLeases,
    preserved_fingerprints: BTreeMap<ObjectId, String>,
    world_revision: WorldRevision,
    next_object: u64,
    next_txn: u64,
}

impl<'a> ImmutableBase<'a> {
    pub fn new(req: &'a Value) -> Self {
        Self::from_routing(
            req,
            arr(&req["board"]["tracks"]),
            arr(&req["board"]["vias"]),
        )
    }
    pub fn from_routing(req: &'a Value, tracks: &[Value], vias: &[Value]) -> Self {
        let mut base = Self::empty(req);
        let board = &req["board"];
        base.load(board, tracks, vias);
        base
    }
    fn empty(req: &'a Value) -> Self {
        Self {
            request: req,
            static_rules: OnceLock::new(),
            layers: active(&req["board"]),
            objects: vec![],
            names: OnceLock::new(),
            derived: BTreeMap::new(),
            copper: BTreeMap::new(),
            drills: DrillIndex::new(),
            resource_users: BTreeMap::new(),
            reservations: Reservations::new(),
            exit_leases: ExitLeases::default(),
            preserved_fingerprints: BTreeMap::new(),
            world_revision: WorldRevision(0),
            next_object: 1,
            next_txn: 1,
        }
    }
    // Path admission can transact solely on leases. Routing transactions
    // restore explicit users by external ID, never by transient storage index.
    pub(crate) fn resume(
        req: &'a Value,
        ledger: &Ledger,
        routing: Option<(&[Value], &[Value])>,
    ) -> Self {
        let mut base = Self::empty(req);
        base.exit_leases = ledger.exits.clone();
        base.world_revision = WorldRevision(ledger.revision);
        if let Some((tracks, vias)) = routing {
            base.load(&req["board"], tracks, vias);
            for o in &base.objects {
                if let Some(r) = base.resource_users.get_mut(&o.id) {
                    if let Some(users) = ledger.users.get(s(&o.data["id"])) {
                        r.explicit_users.extend(users.iter().cloned());
                    }
                }
            }
        }
        base
    }
    pub(crate) fn publish_ledger(&self, ledger: &mut Ledger) {
        ledger.exits = self.exit_leases.clone();
        ledger.revision = self.world_revision.0;
        ledger.users.clear();
        for o in &self.objects {
            if let Some(r) = self.resource_users.get(&o.id) {
                ledger
                    .users
                    .insert(s(&o.data["id"]).into(), r.explicit_users.clone());
            }
        }
    }
    fn load(&mut self, board: &Value, tracks: &[Value], vias: &[Value]) {
        let req = self.request;
        let base = self;
        for pad in transform_pads(req, false) {
            let (a, b) = match &pad.shape {
                Shape::Segment(a, b) => (*a, *b),
                Shape::Area(poly) => (poly.bounds.0, poly.bounds.1),
            };
            let id = base.alloc();
            let data = json!({"id":pad.id,"comp_id":pad.comp,"net":pad.net});
            base.objects.push(PhysicalObject {
                id,
                kind: ObjectKind::Pad,
                data,
                layers: pad.layers.clone(),
                policy: MutationPolicy::Preserve,
                bounds: Bounds::around(a, b, pad.radius),
                drill: pad.drill.as_ref().map(|d| d.bounds()),
                pad: Some(pad),
            });
        }
        // Compute fill validity once for this immutable base. Storage order
        // does not change the physical inputs of a pour.
        let unchanged = |items: &[Value], old: &[Value]| {
            if items.len() != old.len() {
                return false;
            }
            let by_id: BTreeMap<_, _> = old.iter().map(|v| (s(&v["id"]), v)).collect();
            items.iter().all(|v| by_id.get(s(&v["id"])) == Some(&v))
        };
        let poses: BTreeMap<_, _> = arr(&req["placement"]["poses"])
            .iter()
            .map(|p| (s(&p["comp_id"]), p))
            .collect();
        let intact = unchanged(tracks, arr(&board["tracks"]))
            && unchanged(vias, arr(&board["vias"]))
            && arr(&board["components"]).iter().all(|c| {
                poses.get(s(&c["id"])).is_none_or(|p| {
                    ["layer", "angle_deg", "x_mm", "y_mm"]
                        .iter()
                        .all(|&k| c[k] == p[k])
                })
            });
        for r in arr(&board["geometry_regions"]) {
            let derived = matches!(s(&r["feature_role"]), "derived_fill" | "derived_teardrop");
            if derived && !intact {
                continue;
            }
            if r["kind"] != "copper_zone"
                || r["is_filled"] == false
                || r["feature_role"] == "pour_intent"
                || matches!(s(&r["fill_validity"]), "stale" | "missing")
                || (r["feature_role"] == "derived_fill"
                    && !matches!(s(&r["fill_validity"]), "valid" | "rebuilt"))
            {
                continue;
            }
            let mut layers = ids(&r["layer_ids"]);
            if layers.is_empty() || layers.contains(&12) {
                layers = base.layers.clone();
            }
            let id = base.alloc();
            if derived {
                base.derived.insert(id, s(&r["net"]).into());
            }
            base.objects.push(PhysicalObject {
                id,
                kind: ObjectKind::Zone,
                data: r.clone(),
                layers,
                policy: if derived {
                    MutationPolicy::DerivedRebuildable
                } else {
                    MutationPolicy::Preserve
                },
                bounds: Polygon::region(r).bounds,
                drill: None,
                pad: None,
            });
        }
        for (kind, items) in [(ObjectKind::Track, tracks), (ObjectKind::Via, vias)] {
            for item in items {
                let id = base.alloc();
                base.objects
                    .push(PhysicalObject::routed(id, kind, item.clone(), &base.layers));
                if kind == ObjectKind::Via {
                    base.resource_users.insert(
                        id,
                        Resource {
                            owner: s(&item["ownership"]).into(),
                            explicit_users: arr(&item["explicit_users"])
                                .iter()
                                .map(|v| s(v).into())
                                .collect(),
                        },
                    );
                }
            }
        }
        base.reindex();
    }
    fn alloc(&mut self) -> ObjectId {
        let id = ObjectId(self.next_object);
        self.next_object = self
            .next_object
            .checked_add(1)
            .expect("object ids exhausted");
        id
    }
    fn reindex(&mut self) {
        self.names.take();
        let mut layers = BTreeMap::<i64, Vec<Entry>>::new();
        let mut drills = vec![];
        self.preserved_fingerprints.clear();
        for (i, o) in self.objects.iter().enumerate() {
            for &l in &o.layers {
                layers
                    .entry(l)
                    .or_default()
                    .push(Entry(StorageIndex(i), envelope(o.bounds)))
            }
            if let Some(d) = o.drill {
                drills.push(Entry(StorageIndex(i), envelope(d)))
            }
            if o.policy == MutationPolicy::Preserve {
                self.preserved_fingerprints
                    .insert(o.id, format!("{}:{:?}", o.data, o.pad));
            }
        }
        self.copper = layers
            .into_iter()
            .map(|(l, v)| (l, RTree::bulk_load(v)))
            .collect();
        self.drills = RTree::bulk_load(drills);
    }
    pub fn view(&self) -> WorldView<'_> {
        WorldView {
            base: self,
            delta: None,
        }
    }
    /// Commits already remove dead objects. Release spare capacity and
    /// rebuild every storage reference without rewinding logical allocators.
    pub fn compact(&mut self) {
        self.objects.shrink_to_fit();
        self.reindex();
        self.advance_revision();
    }
    fn advance_revision(&mut self) {
        let old = self.world_revision;
        self.world_revision.0 = old.0.checked_add(1).expect("world revisions exhausted");
        for lease in self.exit_leases.values_mut() {
            if lease.world_revision == old {
                lease.world_revision = self.world_revision;
            }
        }
    }
    fn alloc_txn(&mut self) -> TxnId {
        let txn_id = TxnId(self.next_txn);
        self.next_txn = self
            .next_txn
            .checked_add(1)
            .expect("transaction ids exhausted");
        txn_id
    }
    pub fn begin(&mut self) -> Transaction<'_, 'a> {
        let delta = TransactionDelta {
            txn_id: self.alloc_txn(),
            base_revision: self.world_revision,
            added: vec![],
            index: OverlayIndex::default(),
            exterior_stubs: BTreeMap::new(),
            preserve_islands: BTreeSet::new(),
            tombstones: HashSet::new(),
            resource_changes: vec![],
            reservation_changes: vec![],
            exit_leases: None,
            dirty_nets: BTreeSet::new(),
            dirty_constraints: BTreeSet::new(),
            generation: 0,
        };
        Transaction {
            base: self,
            parent: None,
            delta,
            scope: DeletionScope::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TransactionDelta {
    pub txn_id: TxnId,
    pub base_revision: WorldRevision,
    pub added: Vec<PhysicalObject>,
    index: OverlayIndex,
    exterior_stubs: BTreeMap<ObjectId, ObjectId>,
    preserve_islands: BTreeSet<ObjectId>,
    pub tombstones: HashSet<ObjectId>,
    pub resource_changes: Vec<ResourceChange>,
    pub reservation_changes: Vec<ReservationChange>,
    exit_leases: Option<ExitLeases>,
    pub dirty_nets: BTreeSet<String>,
    pub dirty_constraints: BTreeSet<String>,
    generation: u64,
}
pub struct WorldView<'a> {
    base: &'a ImmutableBase<'a>,
    delta: Option<&'a TransactionDelta>,
}
impl<'a> WorldView<'a> {
    pub fn request(&self) -> &'a Value {
        self.base.request
    }
    fn static_rules(&self) -> &World {
        self.base
            .static_rules
            .get_or_init(|| World::with_fills(self.request(), false))
    }
    fn certify_necks(&self, w: &mut World) {
        for class in arr(&self.request()["contract"]["net_classes"]) {
            if !class["width_profile"]["neck_down"].is_object() {
                continue;
            }
            for net in arr(&class["nets"]).iter().map(s) {
                let rule = crate::protocol::rule(self.request(), net);
                let gap = rule.neck_clearance.unwrap_or_else(|| w.clearance(net));
                for id in ElectricalConnectivityView::on_net(self, net).certified_necks(net, rule) {
                    w.certified_necks.insert(id, gap);
                }
            }
        }
    }
    pub fn routing_world(&self) -> World {
        // Derived fills are invalidated together on any routing edit.
        let mut world = if self.base.derived.keys().any(|&id| self.visible(id)) {
            World::new(self.request())
        } else {
            self.static_rules().clone()
        };
        self.certify_necks(&mut world);
        for object in self.visible_objects() {
            object.insert(&mut world);
        }
        world
    }
    // Restrict the dynamic exact-rule projection to an over-approximation
    // of the changed neighbourhood. Include every manufacturing layer,
    // even where the proposed through drill omits an inner annulus.
    fn validation_world(&self, candidates: &[PhysicalObject]) -> World {
        let mut w = self.static_rules().clone();
        self.certify_necks(&mut w);
        let radius = w.clearance_bound();
        // The prefix validator inserts staged objects in sequence below.
        let mut seen: HashSet<_> = candidates.iter().map(|o| o.id).collect();
        for obj in candidates.iter().filter(|o| self.visible(o.id)) {
            let area = Bounds::around(obj.bounds.0, obj.bounds.1, radius);
            for other in self
                .base
                .layers
                .iter()
                .flat_map(|&l| self.query_copper(l, area))
                .chain(self.query_drills(area))
            {
                if seen.insert(other.id) {
                    other.insert(&mut w);
                }
            }
        }
        w
    }
    /// Recheck a retained via without colliding with its own land/drill.
    /// A staged via is already certified by the ordered prefix validator at commit.
    pub(crate) fn reusable_via(&self, via: &PhysicalObject) -> bool {
        if via.kind != ObjectKind::Via || !self.visible(via.id) {
            return false;
        }
        if self.added().iter().any(|o| o.id == via.id) {
            return true;
        }
        let data = &via.data;
        let w = self.validation_world(std::slice::from_ref(via));
        w.validate_via(
            w.bind(s(&data["net"])),
            xy(data),
            f(&data["diameter_mm"]),
            f(&data["drill_mm"]),
        )
    }
    pub fn version(&self) -> (WorldRevision, Option<TxnId>, u64) {
        (
            self.base.world_revision,
            self.delta.map(|d| d.txn_id),
            self.delta.map_or(0, |d| d.generation),
        )
    }
    fn visible(&self, id: ObjectId) -> bool {
        !self.delta.is_some_and(|d| d.tombstones.contains(&id))
    }
    fn added(&self) -> &'a [PhysicalObject] {
        self.delta.map_or(&[], |d| d.added.as_slice())
    }
    pub fn visible_objects(&self) -> Vec<&'a PhysicalObject> {
        self.base
            .objects
            .iter()
            .chain(self.added())
            .filter(|o| self.visible(o.id))
            .collect()
    }
    fn query(
        &self,
        tree: Option<&RTree<Entry>>,
        bounds: Bounds,
        overlay: Option<&RTree<Entry>>,
    ) -> Vec<&'a PhysicalObject> {
        let area = envelope(bounds);
        let mut result: Vec<_> = tree
            .into_iter()
            .flat_map(|t| t.locate_in_envelope_intersecting(&area))
            .map(|entry| &self.base.objects[entry.0 .0])
            .filter(|o| self.visible(o.id))
            .collect();
        result.extend(
            overlay
                .into_iter()
                .flat_map(|t| t.locate_in_envelope_intersecting(&area))
                .map(|entry| &self.added()[entry.0 .0])
                .filter(|o| self.visible(o.id)),
        );
        result.sort_unstable_by_key(|o| o.id);
        result.dedup_by_key(|o| o.id);
        result
    }
    pub fn query_copper(&self, layer: i64, bounds: Bounds) -> Vec<&'a PhysicalObject> {
        self.query(
            self.base.copper.get(&layer),
            bounds,
            self.delta.and_then(|d| d.index.copper.get(&layer)),
        )
    }
    pub fn query_drills(&self, bounds: Bounds) -> Vec<&'a PhysicalObject> {
        self.query(
            Some(&self.base.drills),
            bounds,
            self.delta.map(|d| &d.index.drills),
        )
    }
    pub fn explicit_users(&self, id: ObjectId) -> ExplicitUsers {
        if !self.visible(id) {
            return ExplicitUsers::new();
        }
        let mut users = self
            .base
            .resource_users
            .get(&id)
            .map(|r| r.explicit_users.clone())
            .unwrap_or_default();
        for change in self.delta.into_iter().flat_map(|d| &d.resource_changes) {
            match change {
                ResourceChange::Bind(i, u) if *i == id => {
                    users.insert(u.clone());
                }
                ResourceChange::Unbind(i, u) if *i == id => {
                    users.remove(u);
                }
                _ => (),
            }
        }
        users
    }
    pub fn resource_users(&self) -> ResourceUsers {
        self.visible_objects()
            .into_iter()
            .filter(|o| o.kind == ObjectKind::Via)
            .map(|o| {
                (
                    o.id,
                    Resource {
                        owner: s(&o.data["ownership"]).into(),
                        explicit_users: self.explicit_users(o.id),
                    },
                )
            })
            .collect()
    }
    pub fn reservations(&self) -> Reservations {
        let mut out = self.base.reservations.clone();
        for change in self.delta.into_iter().flat_map(|d| &d.reservation_changes) {
            match change {
                ReservationChange::Acquire(r) => {
                    out.insert(r.clone());
                }
                ReservationChange::Release(r) => {
                    out.remove(r);
                }
            }
        }
        out
    }
    pub(crate) fn exits(&self) -> &'a ExitLeases {
        self.delta
            .and_then(|d| d.exit_leases.as_ref())
            .unwrap_or(&self.base.exit_leases)
    }
    pub fn constraint_ids(&self, net: &str) -> BTreeSet<String> {
        let contract = &self.request()["contract"];
        let mut out = BTreeSet::from([format!("connectivity:{net}")]);
        for class in arr(&contract["net_classes"]) {
            if arr(&class["nets"]).iter().any(|n| n == net) {
                out.insert(format!("net_class:{}", s(&class["name"])));
            }
        }
        for pair in arr(&contract["diff_pairs"]) {
            if pair["positive_net"] == net
                || pair["negative_net"] == net
                || arr(&pair["stages"])
                    .iter()
                    .any(|stage| arr(&stage["endpoint_refs"]).iter().any(|r| r["net"] == net))
            {
                out.insert(format!("diff_pair:{}", s(&pair["name"])));
            }
        }
        for (i, cap) in arr(&contract["decoupling"]).iter().enumerate() {
            if cap["power_net"] == net
                || cap["cap_endpoint"]["net"] == net
                || cap["target_endpoint"]["net"] == net
            {
                out.insert(format!("decoupling:{i}"));
            }
        }
        out
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Rejection {
    InvalidObject,
    UnknownObject,
    OutsideScope,
    Protected,
    InUse,
    PhysicalDependency,
    Conflict(ObjectId),
    ReservationConflict,
    Constraint(String),
}

pub struct Transaction<'b, 'a> {
    base: &'b mut ImmutableBase<'a>,
    parent: Option<&'b mut TransactionDelta>,
    delta: TransactionDelta,
    scope: DeletionScope,
}

impl<'a> Transaction<'_, 'a> {
    pub fn view(&self) -> WorldView<'_> {
        WorldView {
            base: self.base,
            delta: Some(&self.delta),
        }
    }
    pub fn delta(&self) -> &TransactionDelta {
        &self.delta
    }
    /// Fork the cumulative overlay only, never the board. A child borrows
    /// its parent exclusively, so publication is a single delta swap and
    /// rollback (including drop) cannot leak edits or deletion authority.
    pub fn begin_sub(&mut self) -> Transaction<'_, 'a> {
        let mut delta = self.delta.clone();
        delta.txn_id = self.base.alloc_txn();
        Transaction {
            base: self.base,
            parent: Some(&mut self.delta),
            delta,
            scope: self.scope.clone(),
        }
    }
    pub fn try_bundle<R>(
        &mut self,
        stage: impl FnOnce(&mut Transaction<'_, 'a>) -> Result<R, Rejection>,
    ) -> Result<R, Rejection> {
        let mut trial = self.begin_sub();
        let value = stage(&mut trial)?;
        trial.commit()?;
        Ok(value)
    }
    pub fn authorize_deletion(&mut self, scope: DeletionScope) {
        self.scope.extend(scope);
    }
    pub(crate) fn preserve_islands(&mut self, ids: &BTreeSet<ObjectId>) {
        self.delta.preserve_islands.extend(ids);
    }
    fn dirty(&mut self, net: String) {
        self.delta.generation += 1;
        self.delta
            .dirty_constraints
            .extend(self.base.view().constraint_ids(&net));
        self.delta.dirty_nets.insert(net);
    }
    fn refresh_fills(&mut self) {
        if self.base.derived.is_empty() {
            return;
        }
        let pending = &self.delta;
        let edited = pending
            .added
            .iter()
            .any(|o| !pending.tombstones.contains(&o.id))
            || pending.tombstones.iter().any(|id| {
                !self.base.derived.contains_key(id) && !pending.added.iter().any(|o| o.id == *id)
            });
        for (&id, net) in &self.base.derived {
            if edited {
                self.delta.tombstones.insert(id);
                self.delta.dirty_nets.insert(net.clone());
                self.delta
                    .dirty_constraints
                    .extend(self.base.view().constraint_ids(net));
            } else {
                self.delta.tombstones.remove(&id);
            }
        }
    }
    fn lookup(&self, id: ObjectId) -> Result<&PhysicalObject, Rejection> {
        self.stored(id)
            .filter(|_| self.view().visible(id))
            .ok_or(Rejection::UnknownObject)
    }
    fn stored(&self, id: ObjectId) -> Option<&PhysicalObject> {
        // Allocation is monotone and compaction retains insertion order.
        [&self.delta.added, &self.base.objects]
            .into_iter()
            .find_map(|objects| {
                objects
                    .binary_search_by_key(&id, |o| o.id)
                    .ok()
                    .map(|i| &objects[i])
            })
    }
    fn name_in_use(&self, name: &str) -> bool {
        let names = self.base.names.get_or_init(|| {
            let mut names = HashMap::<String, Vec<ObjectId>>::new();
            for o in &self.base.objects {
                if matches!(o.kind, ObjectKind::Track | ObjectKind::Via) {
                    names.entry(s(&o.data["id"]).into()).or_default().push(o.id);
                }
            }
            names
        });
        self.delta.index.names.contains(name)
            || names
                .get(name)
                .is_some_and(|ids| ids.iter().any(|&id| self.view().visible(id)))
    }
    /// Only through vias can currently be emitted by the canonical writer.
    pub fn stage_add(&mut self, kind: ObjectKind, mut data: Value) -> Result<ObjectId, Rejection> {
        let via = match kind {
            ObjectKind::Track => false,
            ObjectKind::Via => true,
            _ => return Err(Rejection::Protected),
        };
        let fields: &[&str] = if via {
            &["x_mm", "y_mm", "diameter_mm", "drill_mm"]
        } else {
            &[
                "start_x_mm",
                "start_y_mm",
                "end_x_mm",
                "end_y_mm",
                "width_mm",
            ]
        };
        if fields.iter().any(|k| data[*k].as_f64().is_none())
            || s(&data["net"]).is_empty()
            || preserved(&data)
            || (via
                && (f(&data["drill_mm"]) <= 0.
                    || f(&data["diameter_mm"]) <= f(&data["drill_mm"])
                    || data["span_kind"] == "known_span"
                    || data["plated"] == false
                    || ["layer_ids", "physical_drill_span", "conductive_span"]
                        .iter()
                        .any(|k| {
                            let span = ids(&data[*k]);
                            !span.is_empty() && !span.contains(&12) && span != self.base.layers
                        })))
            || (!via
                && (f(&data["width_mm"]) <= 0.
                    || f(&data["arc_angle_deg"]).abs() >= 360.
                    || data["layer_id"].as_i64().is_none()))
        {
            return Err(Rejection::InvalidObject);
        }
        let mut id = self.base.alloc();
        if s(&data["id"]).is_empty() {
            // A resumed request can contain output from a previous allocator.
            loop {
                let name = format!("tx{:014x}", id.0);
                if !self.name_in_use(&name) {
                    data["id"] = Value::String(name);
                    break;
                }
                id = self.base.alloc();
            }
        } else if self.name_in_use(s(&data["id"])) {
            return Err(Rejection::InvalidObject);
        }
        self.view().static_rules().generated(&mut data, via);
        self.dirty(s(&data["net"]).to_string());
        let object = PhysicalObject::routed(id, kind, data, &self.base.layers);
        self.delta
            .index
            .update(StorageIndex(self.delta.added.len()), &object, true);
        self.delta.added.push(object);
        self.refresh_fills();
        Ok(id)
    }
    /// A certified subsegment can be retained outside the search window.
    /// This exemption only concerns the search boundary, never board DFM.
    pub(crate) fn stage_exterior_stub(
        &mut self,
        source: ObjectId,
        data: Value,
    ) -> Result<ObjectId, Rejection> {
        let old = self.stored(source).ok_or(Rejection::UnknownObject)?;
        if !self.delta.tombstones.contains(&source)
            || old.kind != ObjectKind::Track
            || old.policy != MutationPolicy::Replaceable
            || f(&old.data["arc_angle_deg"]) != 0.
            || f(&data["arc_angle_deg"]) != 0.
            || old.data["net"] != data["net"]
            || old.data["layer_id"] != data["layer_id"]
            || f(&old.data["width_mm"]) != f(&data["width_mm"])
        {
            return Err(Rejection::OutsideScope);
        }
        let points = track_points(&old.data);
        let stub = track_points(&data);
        if stub.len() != 2
            || points.len() != 2
            || stub[0] == stub[1]
            || !stub.iter().any(|p| points.contains(p))
            || stub
                .iter()
                .any(|&p| segment_distance(p, p, points[0], points[1]) > 1e-9)
        {
            return Err(Rejection::OutsideScope);
        }
        let id = self.stage_add(ObjectKind::Track, data)?;
        self.delta.exterior_stubs.insert(id, source);
        Ok(id)
    }
    pub fn stage_tombstone(&mut self, id: ObjectId) -> Result<(), Rejection> {
        let o = self.lookup(id)?;
        if o.policy != MutationPolicy::Replaceable || self.delta.exterior_stubs.contains_key(&id) {
            return Err(Rejection::Protected);
        }
        let unpublished = self.delta.added.binary_search_by_key(&id, |a| a.id);
        if unpublished.is_err() && !self.scope.contains(&id) {
            return Err(Rejection::OutsideScope);
        }
        if !self.view().explicit_users(id).is_empty() {
            return Err(Rejection::InUse);
        }
        let net = s(&o.data["net"]).to_string();
        // ResourceDependencyView uses this same constraint_ids(net) closure.
        // Rebuild the actual graph once at validation, not once per tombstone.
        self.dirty(net);
        if let Ok(i) = unpublished {
            self.delta
                .index
                .update(StorageIndex(i), &self.delta.added[i], false);
        }
        self.delta.tombstones.insert(id);
        self.refresh_fills();
        Ok(())
    }
    pub fn stage_resource_change(&mut self, change: ResourceChange) -> Result<(), Rejection> {
        let (id, user, bind) = match &change {
            ResourceChange::Bind(i, u) => (*i, u, true),
            ResourceChange::Unbind(i, u) => (*i, u, false),
        };
        let o = self.lookup(id)?;
        if o.kind != ObjectKind::Via
            || user.is_empty()
            || (!bind && !self.view().explicit_users(id).contains(user))
        {
            return Err(Rejection::InvalidObject);
        }
        self.dirty(s(&o.data["net"]).to_string());
        if !bind && self.view().exits().contains_key(user) {
            let mut remaining = self.view().exits().clone();
            remaining.remove(user);
            self.stage_exits(remaining);
        }
        self.delta.resource_changes.push(change);
        // An empty set is never a reason to GC a committed via.
        if !bind
            && self.delta.added.iter().any(|o| o.id == id)
            && self.view().explicit_users(id).is_empty()
        {
            self.stage_tombstone(id)?;
        }
        Ok(())
    }
    pub fn stage_reservation_change(&mut self, change: ReservationChange) -> Result<(), Rejection> {
        let current = self.view().reservations();
        match &change {
            ReservationChange::Acquire(r)
                if current.iter().any(|other| {
                    other.key == r.key && other.owner != r.owner && (r.hard || other.hard)
                }) =>
            {
                return Err(Rejection::ReservationConflict)
            }
            ReservationChange::Release(r) if !current.contains(r) => {
                return Err(Rejection::UnknownObject)
            }
            _ => (),
        }
        self.delta.reservation_changes.push(change);
        self.delta.generation += 1;
        Ok(())
    }
    pub(crate) fn stage_exits(&mut self, leases: ExitLeases) {
        self.delta.exit_leases = Some(leases);
        self.delta.generation += 1;
    }
    pub(crate) fn replay_additions(&self, mut w: World) -> Result<(), Rejection> {
        let view = self.view();
        // Replay the visible prefix through the production exact-rule checker.
        // Each accepted candidate becomes an obstacle for every subsequent
        // candidate, including siblings of the same proposed escape bundle.
        for o in self.delta.added.iter().filter(|o| view.visible(o.id)) {
            let v = &o.data;
            let net = w.bind(s(&v["net"]));
            let window = w.window();
            if self.delta.exterior_stubs.contains_key(&o.id) {
                w.set_window(None);
            }
            let ok = match o.kind {
                ObjectKind::Track => {
                    let gap = w
                        .certified_necks
                        .get(s(&v["id"]))
                        .copied()
                        .unwrap_or_else(|| w.clearance(s(&v["net"])));
                    track_points(v).windows(2).all(|p| {
                        w.validate_track_with_clearance(
                            net,
                            o.layers[0],
                            p[0],
                            p[1],
                            crate::geometry::swept_width(v),
                            gap,
                        )
                    })
                }
                ObjectKind::Via => {
                    w.validate_via(net, xy(v), f(&v["diameter_mm"]), f(&v["drill_mm"]))
                }
                _ => false,
            };
            w.set_window(window);
            if !ok {
                return Err(Rejection::Conflict(o.id));
            }
            o.insert(&mut w);
        }
        for class in arr(&view.request()["contract"]["net_classes"]) {
            if view.added().iter().any(|o| {
                view.visible(o.id)
                    && o.kind == ObjectKind::Track
                    && arr(&class["nets"]).contains(&o.data["net"])
                    && f(&o.data["width_mm"]) + 1e-7
                        < class["width_profile"]["nominal_width_mm"]
                            .as_f64()
                            .unwrap_or_else(|| f(&class["width_mm"]))
                    && !w.certified_necks.contains_key(s(&o.data["id"]))
            }) {
                return Err(Rejection::Constraint(format!(
                    "net_class:{}",
                    s(&class["name"])
                )));
            }
        }
        Ok(())
    }
    pub fn validate(&self) -> Result<(), Rejection> {
        self.validate_changes(false)
    }

    fn validate_changes(&self, cleanup: bool) -> Result<(), Rejection> {
        let view = self.view();
        if self.delta.added.is_empty() && self.delta.tombstones.is_empty() {
            return Ok(());
        }
        self.replay_additions(view.validation_world(view.added()))?;
        let before = ElectricalConnectivityView::new(&self.base.view());
        let after = ElectricalConnectivityView::new(&view);
        if (!self.delta.exterior_stubs.is_empty() || !self.delta.preserve_islands.is_empty())
            && !before.same_boundary_connections(
                &after,
                &self.delta.exterior_stubs,
                &self.delta.preserve_islands,
            )
        {
            return Err(Rejection::Constraint("boundary_connectivity".into()));
        }
        for obj in self.base.objects.iter().filter(|o| !view.visible(o.id)) {
            if obj.kind == ObjectKind::Via
                && !self.delta.preserve_islands.contains(&obj.id)
                && before
                    .dependencies
                    .physical_dependents(obj.id)
                    .iter()
                    .any(|&id| view.visible(id))
            {
                return Err(Rejection::PhysicalDependency);
            }
        }
        // A change can invalidate a derived fill outside the edited net.
        for (key, status) in &before.constraints {
            if status == "ok" && after.constraints.get(key) != Some(status) {
                return Err(Rejection::Constraint(key.clone()));
            }
        }
        if cleanup {
            // Removing overlapping end caps changes the measured centerline
            // even for identical copper. Require every edited budget to pass
            // on the final representation, including previously missing ones.
            if before.partition != after.partition
                || before.compat_partition != after.compat_partition
            {
                return Err(Rejection::Constraint("cleanup_connectivity".into()));
            }
            for (i, cap) in arr(&view.request()["contract"]["decoupling"])
                .iter()
                .enumerate()
            {
                let key = format!("decoupling:{i}");
                if self
                    .delta
                    .dirty_nets
                    .contains(s(&cap["cap_endpoint"]["net"]))
                    && after.constraints.get(&key).is_none_or(|v| v != "ok")
                {
                    return Err(Rejection::Constraint(key));
                }
            }
        } else if let Some(i) = crate::length_budget::regression(&before.measured, &after.measured)
        {
            return Err(Rejection::Constraint(format!("decoupling:{i}")));
        }
        // An incomplete net can still lose a previously connected group.
        for (net, groups) in &before.partition {
            let new = after
                .partition
                .get(net)
                .map(Vec::as_slice)
                .unwrap_or_default();
            if groups == new {
                continue;
            }
            let island: BTreeMap<_, _> = new
                .iter()
                .enumerate()
                .flat_map(|(i, g)| g.iter().map(move |pin| (pin, i)))
                .collect();
            if groups.iter().any(|g| {
                g.iter()
                    .any(|pin| !island.contains_key(pin) || island.get(pin) != island.get(&g[0]))
            }) {
                return Err(Rejection::Constraint(format!("connectivity:{net}")));
            }
        }
        let contract = &view.request()["contract"];
        for pair in arr(&contract["diff_pairs"]) {
            let key = format!("diff_pair:{}", s(&pair["name"]));
            if after
                .constraints
                .get(&key)
                .is_none_or(|status| status != "failed")
            {
                continue;
            }
            // Even an already failing pair cannot acquire another bypass,
            // missing stage, or increased via overrun.
            let a = IntendedTopologyView::check(&before, pair);
            let b = IntendedTopologyView::check(&after, pair);
            let count = |w: &WorldView, net: &Value| {
                w.visible_objects()
                    .into_iter()
                    .filter(|o| o.kind == ObjectKind::Via && o.data["net"] == *net)
                    .count()
            };
            let limit = pair["max_vias"].as_u64().unwrap_or(2) as usize;
            if ["positive_net", "negative_net"]
                .iter()
                .any(|&k| count(&view, &pair[k]) > limit.max(count(&self.base.view(), &pair[k])))
                || introduces(&a.bypass_violations, &b.bypass_violations)
                || introduces(&a.order_violations, &b.order_violations)
                || introduces(&a.polarity_crossings, &b.polarity_crossings)
            {
                return Err(Rejection::Constraint(key));
            }
        }
        Ok(())
    }
    pub fn commit(self) -> Result<WorldRevision, Rejection> {
        self.validate()?;
        Ok(self.publish())
    }
    pub(crate) fn commit_before(self, deadline: std::time::Instant) -> bool {
        if std::time::Instant::now() >= deadline
            || self.validate().is_err()
            || std::time::Instant::now() >= deadline
        {
            return false;
        }
        self.publish();
        true
    }
    pub(crate) fn preserves_centerlines(&self) -> bool {
        crate::topology::preserved(&self.base.view(), &self.view(), &self.delta.dirty_nets)
    }
    pub(crate) fn commit_cleanup(self, deadline: std::time::Instant) -> bool {
        if std::time::Instant::now() >= deadline
            || !self.preserves_centerlines()
            || self.validate_changes(true).is_err()
            || std::time::Instant::now() >= deadline
        {
            return false;
        }
        self.publish();
        true
    }

    fn publish(mut self) -> WorldRevision {
        if let Some(parent) = self.parent {
            self.delta.txn_id = parent.txn_id;
            self.delta.generation += 1;
            *parent = self.delta;
            return self.base.world_revision;
        }
        self.base.resource_users = self.view().resource_users();
        self.base.reservations = self.view().reservations();
        if let Some(exits) = self.delta.exit_leases {
            self.base.exit_leases = exits;
        } else if !self.delta.added.is_empty() || !self.delta.tombstones.is_empty() {
            // A writer that did not revalidate leases invalidates them.
            self.base.exit_leases.clear();
        }
        let previous = self.base.world_revision;
        self.base
            .exit_leases
            .retain(|_, l| l.world_revision == previous);
        self.base.objects.extend(self.delta.added);
        self.base
            .objects
            .retain(|o| !self.delta.tombstones.contains(&o.id));
        self.base
            .derived
            .retain(|id, _| !self.delta.tombstones.contains(id));
        self.base.reindex();
        self.base.advance_revision();
        self.base.world_revision
    }
    pub fn rollback(self) {} // exclusive borrow ends, base was never mutated
}

fn introduces<T: Ord>(before: &[T], after: &[T]) -> bool {
    let mut remaining = BTreeMap::new();
    for id in before {
        *remaining.entry(id).or_insert(0_usize) += 1;
    }
    for id in after {
        let count = remaining.entry(id).or_default();
        if *count == 0 {
            return true;
        }
        *count -= 1;
    }
    false
}

/// Fixed query probes keyed by object and layer. None denotes a drill probe.
#[derive(Debug, PartialEq, Eq)]
pub struct ObservableState {
    pub visible_objects: BTreeMap<ObjectId, String>,
    pub spatial_query_results: BTreeMap<(ObjectId, Option<i64>), Vec<ObjectId>>,
    pub electrical_partition: BTreeMap<String, Vec<Vec<String>>>,
    pub constraint_results: BTreeMap<String, String>,
    pub resource_users: ResourceUsers,
    pub reservations: Reservations,
    pub exit_leases: BTreeMap<String, String>,
    pub preserved_fingerprints: BTreeMap<ObjectId, String>,
}

pub fn obs_snapshot(view: &WorldView) -> ObservableState {
    let graph = ElectricalConnectivityView::new(view);
    let mut visible_objects = BTreeMap::new();
    let mut spatial_query_results = BTreeMap::new();
    for o in view.visible_objects() {
        visible_objects.insert(o.id, format!("{:?}:{}:{:?}", o.kind, o.data, o.pad));
        for &l in &o.layers {
            spatial_query_results.insert(
                (o.id, Some(l)),
                view.query_copper(l, o.bounds)
                    .iter()
                    .map(|p| p.id)
                    .collect(),
            );
        }
        spatial_query_results.insert(
            (o.id, None),
            view.query_drills(o.drill.unwrap_or(o.bounds))
                .iter()
                .map(|p| p.id)
                .collect(),
        );
    }
    ObservableState {
        visible_objects,
        spatial_query_results,
        electrical_partition: graph.partition,
        constraint_results: graph.constraints,
        resource_users: view.resource_users(),
        reservations: view.reservations(),
        exit_leases: view
            .exits()
            .iter()
            .map(|(id, l)| {
                // Compaction rebases live leases without changing their
                // validity, TTL or ownership. Observe validity, not epoch.
                let mut lease = l.clone();
                lease.world_revision =
                    WorldRevision(u64::from(l.world_revision != view.version().0));
                (id.clone(), format!("{lease:?}"))
            })
            .collect(),
        preserved_fingerprints: view.base.preserved_fingerprints.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn via(x: f64) -> Value {
        json!({"net":"N","x_mm":x,"y_mm":0.,"drill_mm":0.3,"diameter_mm":0.6})
    }
    fn track(layer: i64, x: f64) -> Value {
        json!({"net":"N","start_x_mm":x,"start_y_mm":0.,"end_x_mm":0.,"end_y_mm":0.,"layer_id":layer,"width_mm":0.15})
    }
    fn req() -> Value {
        json!({"board":{"components":[{"id":"U","pads":[
            {"pad_id":"a","net":"N","rel_x_mm":-2.,"width_mm":0.5,"height_mm":0.5,"layer_id":1},
            {"pad_id":"b","net":"N","rel_x_mm":2.,"width_mm":0.5,"height_mm":0.5,"layer_id":2}
        ]}]},"resolved_rules":{"same_net_drill_clearance_mm":0.25}})
    }
    #[test]
    fn nested_visibility_atomic_merge_and_explicit_compaction() {
        let request = json!({"board":{"vias":[via(-4.),via(4.)]}});
        let mut base = ImmutableBase::new(&request);
        let initial = obs_snapshot(&base.view());
        let old = base.view().visible_objects()[0].id;
        let survivor = base.view().visible_objects()[1].id;
        let mut tx = base.begin();
        let parent_id = tx.stage_add(ObjectKind::Via, via(0.)).unwrap();
        let parent_obs = obs_snapshot(&tx.view());
        let parent_version = tx.view().version();
        let mut sub = tx.begin_sub();
        assert_ne!(parent_version.1, sub.view().version().1);
        sub.authorize_deletion([old].into());
        sub.stage_tombstone(old).unwrap();
        sub.stage_tombstone(parent_id).unwrap();
        let probe = Bounds((-5., -1.), (1., 1.));
        assert!(sub.view().query_drills(probe).is_empty());
        let mut nested = sub.begin_sub();
        let cancelled = nested.stage_add(ObjectKind::Via, via(-2.)).unwrap();
        nested
            .stage_resource_change(ResourceChange::Bind(cancelled, "branch".into()))
            .unwrap();
        nested
            .stage_reservation_change(ReservationChange::Acquire(Reservation {
                key: "terminal".into(),
                owner: "branch".into(),
                hard: true,
            }))
            .unwrap();
        let inner = obs_snapshot(&nested.view());
        nested.commit().unwrap();
        assert_eq!(inner, obs_snapshot(&sub.view()));
        sub.rollback();
        assert_eq!(parent_version, tx.view().version());
        assert_eq!(parent_obs, obs_snapshot(&tx.view()));
        assert_eq!(tx.stage_tombstone(old), Err(Rejection::OutsideScope));
        let mut sub = tx.begin_sub();
        sub.authorize_deletion([old].into());
        sub.stage_tombstone(old).unwrap();
        let replacement = sub.stage_add(ObjectKind::Via, via(-3.)).unwrap();
        assert!(replacement > cancelled);
        let staged = obs_snapshot(&sub.view());
        sub.commit().unwrap();
        assert_eq!(staged, obs_snapshot(&tx.view()));
        assert_eq!(tx.view().version().1, parent_version.1);
        assert!(tx.view().version().2 > parent_version.2);
        let revision = tx.commit().unwrap();
        assert_ne!(initial, staged);
        base.compact();
        assert!(base.view().version().0 .0 > revision.0);
        assert_eq!(staged, obs_snapshot(&base.view()));
        assert_eq!(base.view().visible_objects()[0].id, survivor);
        let mut tx = base.begin();
        let discarded = tx.stage_add(ObjectKind::Via, via(2.)).unwrap();
        tx.rollback();
        base.compact();
        assert_eq!(staged, obs_snapshot(&base.view()));
        assert!(base.begin().stage_add(ObjectKind::Via, via(2.)).unwrap() > discarded);
    }

    #[test]
    fn indexed_overlay_matches_brute_force_after_removals() {
        let request = req();
        let mut base = ImmutableBase::new(&request);
        let mut tx = base.begin();
        let mut ids = Vec::new();
        for i in 0..96 {
            ids.push(tx.stage_add(ObjectKind::Via, via(i as f64 + 5.)).unwrap());
        }
        for &id in ids.iter().step_by(23) {
            tx.stage_tombstone(id).unwrap();
        }
        let view = tx.view();
        let all = view.visible_objects();
        for i in 0..112 {
            let p = (i as f64, 0.);
            let area = Bounds::around(p, p, 1.8);
            let actual =
                |objects: Vec<&PhysicalObject>| objects.iter().map(|o| o.id).collect::<Vec<_>>();
            assert_eq!(
                actual(view.query_drills(area)),
                all.iter()
                    .filter(|o| o.drill.is_some_and(|d| d.intersects(area)))
                    .map(|o| o.id)
                    .collect::<Vec<_>>()
            );
            for &layer in &tx.base.layers {
                assert_eq!(
                    actual(view.query_copper(layer, area)),
                    all.iter()
                        .filter(|o| o.layers.contains(&layer) && o.bounds.intersects(area))
                        .map(|o| o.id)
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn stricter_incumbent_and_drill_spacing_survive_local_projection() {
        let mut incumbent = via(0.);
        incumbent["net"] = json!("isolated");
        for rule in [
            json!({"contract":{"net_classes":[{"nets":["isolated"],"clearance_mm":1.2}]}}),
            json!({"resolved_rules":{"diff_net_drill_clearance_mm":1.2}}),
            json!({"resolved_rules":{"hole_to_copper_clearance_mm":1.2}}),
            json!({"resolved_rules":{"hole_to_hole_plated_mm":1.2}}),
        ] {
            let mut base =
                ImmutableBase::from_routing(&rule, &[], std::slice::from_ref(&incumbent));
            let mut tx = base.begin();
            let new = tx.stage_add(ObjectKind::Via, via(1.4)).unwrap();
            assert_eq!(tx.validate(), Err(Rejection::Conflict(new)));
        }
    }

    #[test]
    fn window_only_exempts_certified_exterior_geometry() {
        let request =
            json!({"local_window":{"min_x_mm":-1.,"max_x_mm":1.,"min_y_mm":-1.,"max_y_mm":1.}});
        let layer = active(&request["board"])[0];
        let old = track(layer, -3.);
        let mut base = ImmutableBase::from_routing(&request, std::slice::from_ref(&old), &[]);
        let id = base.view().visible_objects()[0].id;
        let mut tx = base.begin();
        tx.authorize_deletion([id].into());
        tx.stage_tombstone(id).unwrap();
        let mut stub = old.clone();
        stub["end_x_mm"] = json!(-1.);
        stub["end_y_mm"] = json!(0.1);
        assert_eq!(
            tx.stage_exterior_stub(id, stub.clone()),
            Err(Rejection::OutsideScope)
        );
        stub["end_y_mm"] = json!(0.);
        tx.stage_exterior_stub(id, stub).unwrap();
        tx.stage_add(ObjectKind::Track, track(layer, -1.)).unwrap();
        tx.validate().unwrap();
        let outside = tx.stage_add(ObjectKind::Track, old).unwrap();
        assert_eq!(tx.validate(), Err(Rejection::Conflict(outside)));
    }
    #[test]
    fn i2_invalidated_fill_disappears_from_queries_and_graph_together() {
        let mut request = req();
        request["board"]["geometry_regions"] = json!([{"kind":"copper_zone","region_id":"pour",
            "feature_role":"derived_fill","fill_validity":"valid","layer_ids":[1],"net":"N",
            "outer_ring_mm":[[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]]}]);
        let mut base = ImmutableBase::new(&request);
        let area = Bounds((-0.1, -0.1), (0.1, 0.1));
        let before = obs_snapshot(&base.view());
        assert_eq!(base.view().query_copper(1, area).len(), 1);
        let mut t = base.begin();
        t.stage_add(ObjectKind::Via, via(4.)).unwrap();
        assert!(t.view().query_copper(1, area).is_empty());
        assert!(!ElectricalConnectivityView::new(&t.view()).islands["N"]
            .iter()
            .flatten()
            .any(|id| id == "pour"));
        t.rollback();
        assert_eq!(obs_snapshot(&base.view()), before);
    }
    #[test]
    fn a3_sibling_drills_and_non_reused_ids() {
        let req = req();
        let mut base = ImmutableBase::new(&req);
        let before = obs_snapshot(&base.view());
        let mut t = base.begin();
        let a = t.stage_add(ObjectKind::Via, via(0.)).unwrap();
        let b = t.stage_add(ObjectKind::Via, via(0.54)).unwrap();
        assert_eq!(t.validate(), Err(Rejection::Conflict(b)));
        assert_eq!(t.commit(), Err(Rejection::Conflict(b)));
        assert_eq!(before, obs_snapshot(&base.view()));
        let mut t = base.begin();
        let c = t.stage_add(ObjectKind::Via, via(0.)).unwrap();
        assert!(a < b && b < c);
        t.commit().unwrap();
        let mut t = base.begin();
        let d = t.stage_add(ObjectKind::Via, via(0.54)).unwrap();
        assert_eq!(t.validate(), Err(Rejection::Conflict(d)));
    }

    #[test]
    fn nested_escape_failure_restores_parent_overlay() {
        let req = req();
        let mut base = ImmutableBase::new(&req);
        let mut t = base.begin();
        let id = t.stage_add(ObjectKind::Via, via(0.)).unwrap();
        t.stage_resource_change(ResourceChange::Bind(id, "first".into()))
            .unwrap();
        t.stage_add(ObjectKind::Track, track(1, -2.)).unwrap();
        t.stage_add(ObjectKind::Track, track(2, 2.)).unwrap();
        let parent = obs_snapshot(&t.view());
        assert_eq!(parent.electrical_partition["N"].len(), 1);
        let outcome = t.try_bundle(|trial| {
            trial.stage_resource_change(ResourceChange::Bind(id, "other".into()))?;
            trial.stage_add(ObjectKind::Via, via(0.4))
        });
        assert!(matches!(outcome, Err(Rejection::Conflict(_))));
        assert_eq!(parent, obs_snapshot(&t.view()));
        t.commit().unwrap();
        assert_eq!(parent, obs_snapshot(&base.view()));
    }
    #[test]
    fn f09_shared_escapes_and_rollback_observation() {
        let req = req();
        let mut base = ImmutableBase::new(&req);
        let mut t = base.begin();
        let id = t.stage_add(ObjectKind::Via, via(0.)).unwrap();
        t.stage_resource_change(ResourceChange::Bind(id, "A".into()))
            .unwrap();
        t.stage_add(ObjectKind::Track, track(1, -2.)).unwrap();
        t.stage_add(ObjectKind::Track, track(2, 2.)).unwrap();
        t.commit().unwrap();
        let before = obs_snapshot(&base.view());
        assert_eq!(before.electrical_partition["N"].len(), 1);
        let mut t = base.begin();
        t.stage_resource_change(ResourceChange::Bind(id, "B".into()))
            .unwrap();
        t.stage_add(ObjectKind::Track, track(1, 1.)).unwrap();
        t.stage_reservation_change(ReservationChange::Acquire(Reservation {
            key: "exit".into(),
            owner: "B".into(),
            hard: true,
        }))
        .unwrap();
        assert_eq!(t.view().explicit_users(id).len(), 2);
        assert_eq!(t.stage_tombstone(id), Err(Rejection::OutsideScope));
        assert_ne!(obs_snapshot(&t.view()), before);
        t.validate().unwrap();
        t.rollback();
        assert_eq!(obs_snapshot(&base.view()), before);
    }
    #[test]
    fn f22_unbinding_committed_trunk_never_collects_it() {
        let req = req();
        let mut base =
            ImmutableBase::from_routing(&req, &[track(1, -2.), track(2, 2.)], &[via(0.)]);
        let before = obs_snapshot(&base.view());
        let id = *before.resource_users.keys().next().unwrap();
        let mut t = base.begin();
        for user in ["A", "B"] {
            t.stage_resource_change(ResourceChange::Bind(id, user.into()))
                .unwrap();
        }
        t.commit().unwrap();
        let mut t = base.begin();
        t.authorize_deletion([id].into());
        assert_eq!(t.stage_tombstone(id), Err(Rejection::InUse));
        for user in ["B", "A"] {
            t.stage_resource_change(ResourceChange::Unbind(id, user.into()))
                .unwrap();
        }
        t.commit().unwrap();
        assert_eq!(obs_snapshot(&base.view()), before);
        let mut t = base.begin();
        t.authorize_deletion([id].into());
        t.stage_tombstone(id).unwrap();
        assert_eq!(t.validate(), Err(Rejection::PhysicalDependency));
        t.rollback();
        assert_eq!(obs_snapshot(&base.view()), before);
    }
    #[test]
    fn addition_rechecks_topology_without_rejecting_inherited_defects() {
        let mut components = vec![];
        let mut stages = vec![];
        for (name, x) in [("a", -2), ("b", 0), ("c", 2)] {
            let mut pads = vec![];
            let mut refs = vec![];
            for (net, pol, y) in [("P", "pos", 0), ("N", "neg", 2)] {
                pads.push(json!({"pad_id":net,"pad_number":net,"net":net,"rel_y_mm":y,
                    "width_mm":0.5,"height_mm":0.5,"layer_id":1}));
                for direction in ["in", "out"] {
                    if (x == -2 && direction == "in") || (x == 2 && direction == "out") {
                        continue;
                    }
                    refs.push(
                        json!({"comp_id":name,"net":net,"pad_id":net,"pad_number":net,
                        "role":format!("diff_{pol}_{direction}")}),
                    );
                }
            }
            components.push(json!({"id":name,"x_mm":x,"pads":pads}));
            stages.push(json!({"comp_id":name,"endpoint_refs":refs}));
        }
        let line = |net: &str, x: i32, y: i32, u: i32, v: i32| {
            json!({"net":net,"layer_id":1,
            "start_x_mm":x,"start_y_mm":y,"end_x_mm":u,"end_y_mm":v,"width_mm":0.15})
        };
        let req = json!({"board":{"components":components,"tracks":[line("P",-2,0,2,0),line("N",-2,2,2,2)]},
            "contract":{"diff_pairs":[{"name":"D","positive_net":"P","negative_net":"N","stages":stages}],
                "net_classes":[{"name":"wide","nets":["N"],"width_mm":0.2}]}
        });
        let mut base = ImmutableBase::new(&req);
        let before = obs_snapshot(&base.view());
        assert_eq!(before.constraint_results["diff_pair:D"], "ok");
        assert_eq!(before.constraint_results["net_class:wide"], "failed");
        let mut t = base.begin();
        t.stage_add(ObjectKind::Track, line("P", -2, 0, -2, -1))
            .unwrap();
        t.validate().expect("unchanged inherited width violation");
        t.stage_add(ObjectKind::Track, line("P", -2, -1, 2, -1))
            .unwrap();
        t.stage_add(ObjectKind::Track, line("P", 2, -1, 2, 0))
            .unwrap();
        assert_eq!(t.commit(), Err(Rejection::Constraint("diff_pair:D".into())));
        assert_eq!(before, obs_snapshot(&base.view()));
        let mut t = base.begin();
        t.stage_add(ObjectKind::Track, line("N", -2, 2, -2, 3))
            .unwrap();
        assert_eq!(
            t.validate(),
            Err(Rejection::Constraint("net_class:wide".into()))
        );
    }
    #[test]
    fn i2_tombstone_replacement_and_compaction() {
        let req = json!({"board":{"vias":[via(0.),via(3.)]}});
        let mut base = ImmutableBase::new(&req);
        let before = obs_snapshot(&base.view());
        let area = Bounds((-0.5, -0.5), (0.5, 0.5));
        let old = base.view().query_drills(area)[0].id;
        let survivor = base.view().visible_objects()[1].id;
        let mut t = base.begin();
        t.authorize_deletion([old].into());
        t.stage_tombstone(old).unwrap();
        assert!(t.view().query_copper(1, area).is_empty());
        assert!(t.view().query_drills(area).is_empty());
        let cancelled = t.stage_add(ObjectKind::Via, via(0.)).unwrap();
        assert_eq!(t.view().query_drills(area)[0].id, cancelled);
        t.validate().unwrap();
        t.rollback();
        assert_eq!(before, obs_snapshot(&base.view()));
        let mut t = base.begin();
        t.authorize_deletion([old].into());
        t.stage_tombstone(old).unwrap();
        let replacement = t.stage_add(ObjectKind::Via, via(0.)).unwrap();
        assert!(replacement > cancelled);
        let staged = obs_snapshot(&t.view());
        t.commit().unwrap();
        assert_eq!(staged, obs_snapshot(&base.view()));
        assert_eq!(base.view().visible_objects()[0].id, survivor);
        assert_eq!(base.view().query_drills(area)[0].id, replacement);
        assert_eq!(base.view().query_copper(1, area)[0].id, replacement);
    }
    #[test]
    fn i2_visible_copper_and_drill_indexes_follow_unpublished_gc() {
        let req = json!({"board":{"active_copper_layers":[1,3,2]}});
        let mut base = ImmutableBase::new(&req);
        let mut t = base.begin();
        let mut v = via(0.);
        v["unused_inner_layers"] = json!([3]);
        let a = t.stage_add(ObjectKind::Via, v).unwrap();
        let b = Bounds((-1., -1.), (1., 1.));
        t.stage_resource_change(ResourceChange::Bind(a, "A".into()))
            .unwrap();
        t.stage_resource_change(ResourceChange::Bind(a, "B".into()))
            .unwrap();
        t.stage_resource_change(ResourceChange::Unbind(a, "A".into()))
            .unwrap();
        assert_eq!(t.view().query_copper(1, b)[0].id, a);
        assert!(t.view().query_copper(3, b).is_empty());
        assert_eq!(t.view().query_drills(b)[0].id, a);
        t.stage_resource_change(ResourceChange::Unbind(a, "B".into()))
            .unwrap();
        assert!(t.view().query_copper(1, b).is_empty());
        assert!(t.view().query_drills(b).is_empty());
        t.commit().unwrap();
        assert!(base.view().visible_objects().is_empty());
        assert!(base.view().resource_users().is_empty());
    }
}
