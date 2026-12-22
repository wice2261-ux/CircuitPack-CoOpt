//! Derived views share one indexed, immutable snapshot. Nodes are electrical
//! pieces: a zone and an unplated pad have distinct nodes on each layer.
use crate::{
    geometry::{
        label, list, num, segment_distance, track_points, Bounds, DrillShape, Pad, Polygon, Pt,
        Shape,
    },
    protocol::{xy, ContactEvidence, PhysicalState},
    transaction::{
        ImmutableBase, ObjectId, ObjectKind, PhysicalObject, TxnId, WorldRevision, WorldView,
    },
};
use serde_json::{json, Value};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, VecDeque},
};

const CONTACT_TOL_MM: f64 = 0.002;
pub(crate) const WRITEBACK_ERROR_MM: f64 = 0.0005;
pub(crate) fn uncertainty(r: f64, arc: bool) -> f64 {
    WRITEBACK_ERROR_MM
        + r * (1. - (std::f64::consts::PI / 128.).cos())
        + if arc { 0.0005 } else { 0. }
}

pub(crate) fn pad_key(p: &Pad) -> String {
    format!("{}:{}:{}", p.comp, p.number, p.id)
}
type Version = (WorldRevision, Option<TxnId>, u64);
type Partition = BTreeMap<String, Vec<Vec<String>>>;

#[derive(Clone)]
struct Piece {
    id: ObjectId,
    name: String,
    net: String,
    kind: ObjectKind,
    pad_comp: Option<String>,
    layers: Vec<i64>,
    path: Vec<Pt>,
    area: Option<Polygon>,
    hole: Option<DrillShape>,
    center: Pt,
    radius: f64,
    error: f64,
    scale: f64,
    original: bool,
}

impl Piece {
    fn fingerprint(&self) -> String {
        // Stable geometry only. ObjectId and storage order are deliberately absent.
        let payload = format!(
            "{:?}",
            (
                &self.name,
                &self.net,
                self.kind,
                &self.layers,
                &self.path,
                &self.area,
                &self.hole,
                self.center,
                self.radius,
                self.scale,
                self.error
            )
        );
        crate::signature::sha256(payload.as_bytes())
    }
    fn new(o: &PhysicalObject, original: bool) -> Self {
        let v = &o.data;
        let mut result = Self {
            id: o.id,
            name: label(&v["id"]).into(),
            net: label(&v["net"]).into(),
            kind: o.kind,
            pad_comp: None,
            layers: o.layers.clone(),
            path: vec![],
            area: None,
            hole: None,
            center: (0., 0.),
            radius: 0.,
            error: 0.,
            scale: 1.,
            original,
        };
        match o.kind {
            ObjectKind::Track => {
                result.path = track_points(v);
                result.radius = num(&v["width_mm"]) * 0.5;
                let sweep = num(&v["arc_angle_deg"]).to_radians().abs();
                if sweep > 0. {
                    let chord = dist(result.path[0], *result.path.last().unwrap());
                    let len: f64 = result.path.windows(2).map(|e| dist(e[0], e[1])).sum();
                    if len > 0. {
                        result.scale = chord * sweep / (2. * (sweep * 0.5).sin() * len);
                    }
                }
            }
            ObjectKind::Pad => {
                let p = o.pad.as_ref().unwrap();
                result.pad_comp = Some(p.comp.clone());
                result.name = pad_key(p);
                result.center = p.p;
                result.radius = p.radius;
                result.hole = p.drill.clone();
                match &p.shape {
                    Shape::Area(poly) => result.area = Some(poly.clone()),
                    Shape::Segment(a, b) => result.path = vec![*a, *b],
                }
            }
            ObjectKind::Zone => {
                result.name = label(&v["region_id"]).into();
                result.area = Some(Polygon::region(v));
            }
            ObjectKind::Via => {
                let p = xy(v);
                result.radius = num(&v["diameter_mm"]) * 0.5;
                result.center = p;
                result.path = vec![p, p];
                result.hole = Some(DrillShape::Circle(p, num(&v["drill_mm"]) * 0.5));
            }
        }
        result.error = uncertainty(
            o.pad
                .as_ref()
                .map_or(result.radius, |p| p.tessellation_radius),
            num(&v["arc_angle_deg"]) != 0.,
        );
        if v["exact"] == false {
            result.error += num(&v["approximation_tol_mm"]);
        }
        if let Some(DrillShape::Circle(_, r) | DrillShape::Slot(_, _, r)) = result.hole {
            result.error = result
                .error
                .max(WRITEBACK_ERROR_MM + r * (1. - (std::f64::consts::PI / 512.).cos()));
        }
        result
    }
    fn bounds(&self, margin: f64) -> Bounds {
        let b = if let Some(poly) = &self.area {
            poly.bounds
        } else {
            self.path
                .iter()
                .fold(Bounds(self.path[0], self.path[0]), |Bounds(a, b), p| {
                    Bounds((a.0.min(p.0), a.1.min(p.1)), (b.0.max(p.0), b.1.max(p.1)))
                })
        };
        Bounds::around(b.0, b.1, self.radius + margin)
    }
    fn edges(&self) -> impl Iterator<Item = (Pt, Pt)> + '_ {
        self.path
            .windows(2)
            .map(|e| (e[0], e[1]))
            .chain(self.area.iter().flat_map(|p| p.edges.iter().copied()))
    }

    // If all of the other primitive is in the cavity, even an intersection
    // with the outer disk cannot certify an electrical contact.
    fn cavity_gap(&self, other: &Piece) -> f64 {
        let Some(hole) = &self.hole else {
            return f64::NEG_INFINITY;
        };
        let gap = |p| match hole {
            DrillShape::Circle(c, r) => r - dist(*c, p),
            DrillShape::Slot(a, b, r) => r - segment_distance(*a, *b, p, p),
            DrillShape::Profile(poly) => -poly.signed_distance(p),
        };
        other
            .edges()
            .map(|(a, b)| gap(a).min(gap(b)))
            .fold(f64::INFINITY, f64::min)
            - other.radius
    }
    /// Filled zones can be split by a slot or a drill across a narrow neck.
    /// Give every resulting connected polygon a distinct graph vertex.
    fn cut_zone(self, cutter: &DrillShape) -> Vec<Self> {
        let Some(area) = self.area.as_ref() else {
            return vec![self];
        };
        if !area.bounds.intersects(cutter.bounds()) {
            return vec![self];
        }
        let hole = match cutter {
            DrillShape::Profile(poly) => poly.clone(),
            DrillShape::Circle(p, radius) => capsule(*p, *p, *radius),
            DrillShape::Slot(a, b, radius) => capsule(*a, *b, *radius),
        };
        subtract(area, &hole)
            .into_iter()
            .map(|poly| Piece {
                area: Some(poly),
                ..self.clone()
            })
            .collect()
    }

    /// Clip a stroke against a hole or a stage footprint. A real hole must
    /// span the stroke to split it. A stage removes its entire contact range.
    /// Keep separate subpaths so taps on either side remain independently usable.
    fn cut(self, cutter: &DrillShape, stage: bool) -> Vec<Self> {
        if self.kind != ObjectKind::Track || !self.bounds(0.).intersects(cutter.bounds()) {
            return vec![self];
        }
        let signed = |p| match cutter {
            DrillShape::Circle(c, r) => dist(p, *c) - r,
            DrillShape::Slot(a, b, r) => segment_distance(p, p, *a, *b) - r,
            DrillShape::Profile(poly) => poly.signed_distance(p),
        };
        let mut pieces = vec![];
        let mut run = vec![];
        let mut flush = |run: &mut Vec<Pt>| {
            if run.len() > 1 {
                pieces.push(Piece {
                    path: std::mem::take(run),
                    ..self.clone()
                })
            }
            run.clear();
        };
        for (a, b) in self.edges() {
            let value = |t| signed(mix(a, b, t));
            // Convex drill profiles have a unimodal distance along a segment.
            let mut lo = 0.;
            let mut hi = 1.;
            for _ in 0..56 {
                let u = (2. * lo + hi) / 3.;
                let v = (lo + 2. * hi) / 3.;
                if value(u) < value(v) {
                    hi = v
                } else {
                    lo = u
                }
            }
            if run.is_empty() {
                run.push(a)
            }
            let mid = (lo + hi) * 0.5;
            if value(mid) > if stage { self.radius } else { -self.radius } + 1e-10 {
                run.push(b);
                continue;
            }
            let boundary = |mut out, mut inside| {
                for _ in 0..52 {
                    let t = (out + inside) * 0.5;
                    if value(t) > self.radius {
                        out = t
                    } else {
                        inside = t
                    }
                }
                mix(a, b, out)
            };
            if value(0.) > self.radius {
                run.push(boundary(0., mid))
            }
            flush(&mut run);
            if value(1.) > self.radius {
                run.push(boundary(1., mid));
                run.push(b)
            }
        }
        flush(&mut run);
        pieces
    }
    fn relative_error(&self, other: &Piece) -> f64 {
        // Pads on one rigid footprint share the pose writeback displacement.
        if self.pad_comp.is_some() && self.pad_comp == other.pad_comp {
            (self.error - WRITEBACK_ERROR_MM) + (other.error - WRITEBACK_ERROR_MM)
        } else {
            self.error + other.error
        }
    }
    fn gap(&self, other: &Piece) -> f64 {
        let bound = self.relative_error(other);
        let mut gap = f64::INFINITY;
        for (a, b) in self.edges() {
            for (c, d) in other.edges() {
                gap = gap.min(segment_distance(a, b, c, d));
                if gap == 0. {
                    break;
                }
            }
            if gap == 0. {
                break;
            }
        }
        // An edge may be wholly inside a polygon, or cross another polygon
        // with all vertices outside it. Probe interiors between crossings.
        for (subject, clip) in [(self, other), (other, self)] {
            if let Some(poly) = &clip.area {
                if gap == 0. && self.radius + other.radius > bound {
                    break;
                }
                for (a, b) in subject.edges() {
                    for p in [a, b, mix(a, b, 0.5)] {
                        gap = gap.min(poly.signed_distance(p));
                    }
                    if gap < -bound {
                        break;
                    }
                    if gap <= 0. && subject.area.is_some() {
                        let mut ts = vec![0., 1.];
                        for &(c, d) in &poly.edges {
                            if let Some((t, _)) = intersection(a, b, c, d) {
                                ts.push(t)
                            }
                        }
                        ts.sort_by(f64::total_cmp);
                        for w in ts.windows(2) {
                            gap = gap.min(poly.signed_distance(mix(a, b, (w[0] + w[1]) * 0.5)));
                        }
                    }
                }
            }
        }
        if gap == 0. && self.area.is_some() && other.area.is_some() {
            for p in [self, other] {
                let Bounds(a, b) = p.bounds(0.);
                let c = mix(a, b, 0.5);
                let depth = self
                    .area
                    .as_ref()
                    .unwrap()
                    .signed_distance(c)
                    .max(other.area.as_ref().unwrap().signed_distance(c));
                gap = gap.min(depth);
            }
        }
        (gap - self.radius - other.radius)
            .max(self.cavity_gap(other))
            .max(other.cavity_gap(self))
    }
}

impl WorldView<'_> {
    /// Return every same-net candidate within the uncertainty band once.
    /// The indexed probe covers the entire swept path, including arc extrema.
    fn intersecting_copper(
        &self,
        l: i64,
        i: usize,
        nodes: &[Piece],
        lookup: &HashMap<(ObjectId, i64), Vec<usize>>,
        max_error: f64,
    ) -> Vec<(usize, f64)> {
        let a = &nodes[i];
        let bounds = a.bounds(CONTACT_TOL_MM.max(a.error + max_error));
        self.query_copper(l, bounds)
            .into_iter()
            .flat_map(|o| lookup.get(&(o.id, l)).into_iter().flatten().copied())
            .filter(|&j| j > i && a.id != nodes[j].id && a.net == nodes[j].net)
            .filter_map(|j| {
                let gap = a.gap(&nodes[j]);
                (gap <= CONTACT_TOL_MM.max(a.relative_error(&nodes[j])) + 1e-12).then_some((j, gap))
            })
            .collect()
    }
}

pub(crate) fn classify(gap: f64, bound: f64) -> PhysicalState {
    if gap < -bound {
        PhysicalState::CertainContact
    } else if gap <= bound.max(CONTACT_TOL_MM) + 1e-12 {
        PhysicalState::NumericallyAmbiguous
    } else {
        PhysicalState::CertainSeparation
    }
}

#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct RemovalImpact {
    pub explicit_users: BTreeSet<String>,
    pub physical_dependents: BTreeSet<ObjectId>,
    pub affected_constraints: BTreeSet<String>,
}
pub struct ResourceDependencyView {
    pub version: Version,
    impacts: BTreeMap<ObjectId, RemovalImpact>,
}
impl ResourceDependencyView {
    pub fn removal_impact(&self, id: ObjectId) -> RemovalImpact {
        self.impacts.get(&id).cloned().unwrap_or_default()
    }
    pub fn physical_dependents(&self, id: ObjectId) -> BTreeSet<ObjectId> {
        self.removal_impact(id).physical_dependents
    }
    pub fn affected_constraints(&self, id: ObjectId) -> BTreeSet<String> {
        self.removal_impact(id).affected_constraints
    }
}

type Graph = Vec<BTreeSet<usize>>;
fn components(graph: &Graph, plane_links: &HashMap<usize, Vec<usize>>) -> Vec<usize> {
    let mut result = vec![usize::MAX; graph.len()];
    for i in 0..graph.len() {
        if result[i] != usize::MAX {
            continue;
        }
        result[i] = i;
        let mut stack = vec![i];
        while let Some(j) = stack.pop() {
            for &k in graph[j]
                .iter()
                .chain(plane_links.get(&j).into_iter().flatten())
            {
                if result[k] == usize::MAX {
                    result[k] = i;
                    stack.push(k)
                }
            }
        }
    }
    result
}
fn partition(nodes: &[Piece], roots: &[usize], pads_only: bool) -> Partition {
    let mut groups: BTreeMap<_, Vec<String>> = BTreeMap::new();
    for (n, &r) in nodes.iter().zip(roots) {
        if n.net.is_empty() || (!pads_only && n.layers.is_empty()) {
            continue;
        }
        if !pads_only || n.kind == ObjectKind::Pad {
            groups.entry((&n.net, r)).or_default().push(n.name.clone())
        }
    }
    let mut result = Partition::new();
    for ((net, _), mut group) in groups {
        group.sort();
        result.entry(net.clone()).or_default().push(group);
    }
    for groups in result.values_mut() {
        groups.sort()
    }
    result
}

pub struct ElectricalConnectivityView {
    pub(crate) plane_islands: usize,
    pub(crate) plane_splits: usize,
    pub version: Version,
    pub partition: Partition,
    pub compat_partition: Partition,
    pub islands: Partition,
    pub constraints: BTreeMap<String, String>,
    pub(crate) over_length: Vec<(usize, f64, f64)>,
    pub(crate) measured: BTreeMap<usize, f64>,
    pub dependencies: ResourceDependencyView,
    pub evidence: Vec<ContactEvidence>,
    pub g_certain: Graph,
    pub g_compat: Graph,
    ambiguous: Vec<(usize, usize)>,
    nodes: Vec<Piece>,
    roots: Vec<usize>,
}
impl ElectricalConnectivityView {
    pub fn new(world: &WorldView) -> Self {
        Self::build(world, None)
    }
    /// Candidate scoring only. Commit still checks the entire visible world.
    pub(crate) fn on_net(world: &WorldView, net: &str) -> Self {
        Self::build(world, Some(net))
    }
    fn build(world: &WorldView, only_net: Option<&str>) -> Self {
        Self::project(world, only_net, &BTreeSet::new(), &[])
    }

    /// A cut is scored without mutating the original transaction. Every stub
    /// lies inside its source envelope, so the existing spatial index remains
    /// a conservative broad phase. The narrow phase sees only the cut pieces.
    pub(crate) fn project(
        world: &WorldView,
        only_net: Option<&str>,
        removed: &BTreeSet<ObjectId>,
        stubs: &[(ObjectId, PhysicalObject)],
    ) -> Self {
        let version = world.version();
        let req = world.request();
        let board = &req["board"];
        let original: HashMap<_, _> = ["tracks", "vias"]
            .into_iter()
            .flat_map(|k| list(&board[k]))
            .map(|v| (label(&v["id"]), v))
            .collect();
        let poses: HashMap<_, _> = list(&req["placement"]["poses"])
            .iter()
            .map(|p| (label(&p["comp_id"]), p))
            .collect();
        let moved: BTreeSet<_> = list(&board["components"])
            .iter()
            .filter_map(|c| {
                let id = label(&c["id"]);
                poses
                    .get(id)
                    .is_some_and(|p| {
                        ["layer", "x_mm", "y_mm", "angle_deg"]
                            .iter()
                            .any(|&k| c[k] != p[k])
                    })
                    .then_some(id)
            })
            .collect();
        let mut dependencies = ResourceDependencyView {
            version,
            impacts: BTreeMap::new(),
        };
        let mut nodes = vec![];
        let mut lookup: HashMap<(ObjectId, i64), Vec<usize>> = HashMap::new();
        let mut max_error = 0_f64;
        let objects = world
            .visible_objects()
            .into_iter()
            .filter(|o| {
                !removed.contains(&o.id)
                    && (removed.is_empty()
                        || o.kind != ObjectKind::Zone
                        || o.policy != crate::transaction::MutationPolicy::DerivedRebuildable)
            })
            .map(|o| (o.id, o))
            .chain(stubs.iter().map(|(source, stub)| (*source, stub)));
        let unchanged = |o: &PhysicalObject| {
            original
                .get(label(&o.data["id"]))
                .is_some_and(|v| **v == o.data)
        };
        // Project exactly the transaction's visible copper, including foreign
        // drills even when only one net's terminals are being scored.
        let preview = crate::pour::enabled(req);
        let mut plane_world = (preview
            && only_net.is_none_or(|net| {
                list(&board["geometry_regions"])
                    .iter()
                    .any(|r| r["feature_role"] == "pour_intent" && r["net"] == net)
            }))
        .then(|| crate::clearance::World::with_fills(req, false));
        for (index_id, o) in objects {
            if let Some(w) = &mut plane_world {
                match o.kind {
                    ObjectKind::Track => w.add_track(&o.data),
                    ObjectKind::Via => w.add_via(&o.data),
                    _ => {}
                }
            }
            if preview && o.data["feature_role"] == "derived_fill" {
                continue;
            }
            if only_net.is_some_and(|n| o.data["net"] != n) {
                continue;
            }
            let baseline = match o.kind {
                ObjectKind::Pad => !moved.contains(o.pad.as_ref().unwrap().comp.as_str()),
                ObjectKind::Zone => true,
                _ => unchanged(o),
            };
            let n = Piece::new(o, baseline);
            max_error = max_error.max(n.error);
            dependencies.impacts.insert(
                o.id,
                RemovalImpact {
                    explicit_users: world.explicit_users(o.id),
                    affected_constraints: world.constraint_ids(&n.net),
                    ..RemovalImpact::default()
                },
            );
            let mut parts = vec![n];
            if matches!(o.kind, ObjectKind::Track | ObjectKind::Zone) {
                for drill in world.query_drills(o.bounds) {
                    let cut = match &drill.pad {
                        Some(p) if !p.plated => p.drill.clone(),
                        None if drill.data["feature_role"] == "mounting_hole" => Some(
                            DrillShape::Circle(xy(&drill.data), num(&drill.data["drill_mm"]) * 0.5),
                        ),
                        _ => None,
                    };
                    if let Some(c) = cut {
                        parts = parts
                            .into_iter()
                            .flat_map(|n| {
                                if n.kind == ObjectKind::Zone {
                                    n.cut_zone(&c)
                                } else {
                                    n.cut(&c, false)
                                }
                            })
                            .collect()
                    }
                }
            }
            for n in parts {
                let split = o.kind == ObjectKind::Zone
                    || o.pad.as_ref().is_some_and(|p| !p.plated)
                    || o.data["span_kind"] == "unknown_span"
                    || o.data["feature_role"] == "mounting_hole";
                if split && !n.layers.is_empty() {
                    for &l in &n.layers {
                        lookup.entry((index_id, l)).or_default().push(nodes.len());
                        nodes.push(Piece {
                            layers: vec![l],
                            ..n.clone()
                        });
                    }
                } else {
                    for &l in &n.layers {
                        lookup.entry((index_id, l)).or_default().push(nodes.len());
                    }
                    nodes.push(n);
                }
            }
        }
        let mut g_certain = vec![BTreeSet::new(); nodes.len()];
        let mut g_compat = g_certain.clone();
        let mut evidence = vec![];
        let mut ambiguous = vec![];
        for (i, a) in nodes.iter().enumerate() {
            if a.net.is_empty() {
                continue;
            }
            for &l in &a.layers {
                for (j, gap) in world.intersecting_copper(l, i, &nodes, &lookup, max_error) {
                    let b = &nodes[j];
                    let bound = a.relative_error(b);
                    let state = classify(gap, bound);
                    if state == PhysicalState::CertainSeparation {
                        continue;
                    }
                    let certain = state == PhysicalState::CertainContact;
                    let historical = !certain && a.original && b.original;
                    if !certain {
                        ambiguous.push((i, j))
                    }
                    if certain {
                        g_certain[i].insert(j);
                        g_certain[j].insert(i);
                        for (x, y) in [(a, b), (b, a)] {
                            dependencies
                                .impacts
                                .get_mut(&x.id)
                                .unwrap()
                                .physical_dependents
                                .insert(y.id);
                        }
                    }
                    if certain || historical {
                        g_compat[i].insert(j);
                        g_compat[j].insert(i);
                    }
                    evidence.push(ContactEvidence {
                        a_id: a.name.clone(),
                        b_id: b.name.clone(),
                        layer_id: l,
                        physical_state: state,
                        distance_mm: gap.max(0.),
                        uncertainty_bound_mm: bound,
                        overlap_width_mm: (-gap).max(0.),
                        baseline_contact_id: historical.then(|| {
                            let mut pair = [a.fingerprint(), b.fingerprint()];
                            pair.sort();
                            crate::signature::sha256(
                                format!("{}:{}:{}", l, pair[0], pair[1]).as_bytes(),
                            )
                        }),
                    });
                }
            }
        }
        // Plane edges affect the partition only. They must never appear
        // as zero-length tracks in the length or topology graphs.
        let mut plane_islands = 0;
        let mut plane_splits = 0;
        let mut links = HashMap::<usize, Vec<usize>>::new();
        if let Some(w) = plane_world {
            let mut pours = crate::pour::plane_pours(req, &w, &crate::geometry::active(board));
            pours.retain(|p| only_net.is_none_or(|net| p.net == net));
            let realized = crate::pour::RealizedPlanes::build(req, &w, &pours);
            plane_islands = realized.islands_count;
            for p in pours {
                let mut anchors = BTreeMap::<usize, usize>::new();
                for (i, n) in nodes.iter().enumerate() {
                    if n.net != p.net
                        || !n.layers.contains(&p.layer)
                        || !matches!(n.kind, ObjectKind::Pad | ObjectKind::Via)
                    {
                        continue;
                    }
                    let radius = n
                        .area
                        .as_ref()
                        .map_or(n.radius, |a| (-a.signed_distance(n.center)).max(0.));
                    if let Some(id) = realized.attach_island(p.layer, &n.net, n.center, radius) {
                        if let Some(j) = anchors.insert(id, i) {
                            links.entry(i).or_default().push(j);
                            links.entry(j).or_default().push(i);
                        }
                    }
                }
                plane_splits += usize::from(anchors.len() > 1);
            }
        }
        let roots = components(&g_certain, &links);
        let compat_roots = components(&g_compat, &links);
        let mut result = Self {
            plane_islands,
            plane_splits,
            version,
            partition: partition(&nodes, &roots, true),
            compat_partition: partition(&nodes, &compat_roots, true),
            islands: partition(&nodes, &roots, false),
            constraints: BTreeMap::new(),
            over_length: Vec::new(),
            measured: BTreeMap::new(),
            dependencies,
            evidence,
            g_certain,
            g_compat,
            ambiguous,
            nodes,
            roots,
        };
        result.constraints = result.evaluate(&req["contract"], only_net);
        result
    }

    /// Split zones and non-plated cutouts can yield more than one component.
    pub fn object_roots(&self, id: ObjectId) -> BTreeSet<usize> {
        self.nodes
            .iter()
            .zip(&self.roots)
            .filter_map(|(piece, &root)| (piece.id == id).then_some(root))
            .collect()
    }

    /// Preserve even padless exterior branches. Every surviving piece in a
    /// pre-cut component must still reach each of its replacement stubs.
    pub(crate) fn same_boundary_connections(
        &self,
        after: &Self,
        stubs: &BTreeMap<ObjectId, ObjectId>,
        removed: &BTreeSet<ObjectId>,
    ) -> bool {
        let pieces = |view: &Self| {
            let mut by_id = BTreeMap::<ObjectId, Vec<usize>>::new();
            for (piece, &root) in view.nodes.iter().zip(&view.roots) {
                by_id.entry(piece.id).or_default().push(root);
            }
            by_id
        };
        let old = pieces(self);
        let new = pieces(after);
        let mut required = BTreeMap::new();
        for (stub, source) in stubs {
            let (Some(&[a]), Some(&[b])) = (
                old.get(source).map(Vec::as_slice),
                new.get(stub).map(Vec::as_slice),
            ) else {
                return false;
            };
            if required.insert(a, b).is_some_and(|prior| prior != b) {
                return false;
            }
        }
        // A fully interior cut has no stubs. Anchor each affected old root
        // at its first surviving piece and require every other piece to follow.
        let affected: BTreeSet<_> = removed
            .iter()
            .filter_map(|id| old.get(id))
            .flatten()
            .copied()
            .collect();
        // Unmodified pieces retain their per-object order across a rebuild,
        // including the distinct layers of an unplated pad or a zone.
        old.iter().all(|(id, roots)| {
            new.get(id).is_none_or(|survivors| {
                roots.iter().enumerate().all(|(i, root)| {
                    if affected.contains(root) {
                        let Some(&r) = survivors.get(i) else {
                            return false;
                        };
                        required.entry(*root).or_insert(r);
                    }
                    required
                        .get(root)
                        .is_none_or(|r| survivors.get(i) == Some(r))
                })
            })
        })
    }

    /// Only certain track-to-track edges carry neck authorization. A via
    /// or a nominal trunk cannot extend the pad-entry length allowance.
    pub(crate) fn certified_necks(
        &self,
        net: &str,
        rule: crate::protocol::Rule,
    ) -> BTreeSet<String> {
        let Some(min) = rule.neck_width else {
            return BTreeSet::new();
        };
        let mut pending: BTreeSet<_> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                let width = 2. * n.radius + 1e-7;
                (n.net == net && n.kind == ObjectKind::Track && width >= min && width < rule.width)
                    .then_some(i)
            })
            .collect();
        let mut valid = BTreeSet::new();
        let mut invalid = BTreeSet::new();
        while let Some(start) = pending.pop_first() {
            let mut stack = vec![start];
            let mut names = vec![];
            let mut anchored = false;
            let mut len = 0.;
            while let Some(i) = stack.pop() {
                let p = &self.nodes[i];
                names.push(p.name.clone());
                len += p.scale * p.edges().map(|(a, b)| dist(a, b)).sum::<f64>();
                for &j in &self.g_certain[i] {
                    anchored |= self.nodes[j].kind == ObjectKind::Pad;
                    if pending.remove(&j) {
                        stack.push(j);
                    }
                }
            }
            if anchored && len <= rule.neck_max_len + 1e-7 {
                valid.extend(names);
            } else {
                invalid.extend(names);
            }
        }
        valid.retain(|id| !invalid.contains(id));
        valid
    }

    pub(crate) fn terminals(&self) -> HashMap<String, usize> {
        let mut result = HashMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            if n.kind == ObjectKind::Pad {
                result.entry(n.name.clone()).or_insert(self.roots[i]);
            }
        }
        result
    }
    pub(crate) fn taps(&self, net: &str) -> BTreeMap<usize, crate::Group> {
        let mut groups = BTreeMap::new();
        for (i, n) in
            self.nodes.iter().enumerate().filter(|(_, p)| {
                p.net == net && matches!(p.kind, ObjectKind::Via | ObjectKind::Track)
            })
        {
            let g = groups.entry(self.roots[i]).or_default();
            for &l in &n.layers {
                for (a, b) in n.edges() {
                    crate::sample(g, a, b, l);
                }
            }
        }
        groups
    }
}

fn dist(a: Pt, b: Pt) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}
fn mix(a: Pt, b: Pt, t: f64) -> Pt {
    (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
}
fn capsule(a: Pt, b: Pt, r: f64) -> Polygon {
    let angle = (b.1 - a.1).atan2(b.0 - a.0);
    let mut ring = vec![];
    for (p, offset) in [(b, -0.5), (a, 0.5)] {
        for i in 0..=256 {
            let (s, c) = (angle + std::f64::consts::PI * (offset + i as f64 / 256.)).sin_cos();
            ring.push((p.0 + r * c, p.1 + r * s));
        }
    }
    Polygon::new([ring])
}

/// Split both boundaries at intersections, retaining copper outside the drill
/// and the drill boundary inside copper. Ring parity assigns retained holes.
fn subtract(copper: &Polygon, drill: &Polygon) -> Vec<Polygon> {
    type Key = (i64, i64);
    let key = |p: Pt| (ticks(p.0), ticks(p.1));
    let mut edges = BTreeMap::<Key, BTreeSet<Key>>::new();
    for (subject, mask, inside) in [(copper, drill, false), (drill, copper, true)] {
        for &(a, b) in &subject.edges {
            let mut events = vec![0., 1.];
            if mask.bounds.intersects(Bounds::around(a, b, 0.)) {
                for &(c, d) in &mask.edges {
                    if let Some((t, _)) = intersection(a, b, c, d) {
                        events.push(t);
                    }
                }
            }
            events.sort_by(f64::total_cmp);
            for span in events.windows(2) {
                let u = key(mix(a, b, span[0]));
                let v = key(mix(a, b, span[1]));
                if u == v {
                    continue;
                }
                let probe = mix(a, b, (span[0] + span[1]) * 0.5);
                if (mask.bounds.intersects(Bounds(probe, probe)) && mask.contains(probe)) == inside
                {
                    edges.entry(u).or_default().insert(v);
                    edges.entry(v).or_default().insert(u);
                }
            }
        }
    }
    let mut rings = vec![];
    while let Some(&start) = edges.keys().next() {
        let mut ring = vec![];
        let mut at = start;
        loop {
            ring.push((at.0 as f64 / UNITS, at.1 as f64 / UNITS));
            let Some(next) = edges.get_mut(&at).and_then(BTreeSet::pop_first) else {
                edges.remove(&at);
                break;
            };
            if edges[&at].is_empty() {
                edges.remove(&at);
            }
            if let Some(back) = edges.get_mut(&next) {
                back.remove(&at);
                if back.is_empty() {
                    edges.remove(&next);
                }
            }
            at = next;
            if at == start {
                if ring.len() >= 3 {
                    rings.push(ring);
                }
                break;
            }
        }
    }
    let borders: Vec<_> = rings.iter().map(|r| Polygon::new([r.clone()])).collect();
    let depth: Vec<_> = rings
        .iter()
        .enumerate()
        .map(|(i, r)| {
            borders
                .iter()
                .enumerate()
                .filter(|(j, b)| *j != i && b.contains(r[0]))
                .count()
        })
        .collect();
    let mut parts = vec![];
    for (i, border) in borders.iter().enumerate() {
        if depth[i] % 2 == 1 {
            continue;
        }
        let holes = rings
            .iter()
            .enumerate()
            .filter(|(j, r)| depth[*j] == depth[i] + 1 && border.contains(r[0]));
        parts.push(Polygon::new(
            std::iter::once(rings[i].clone()).chain(holes.map(|(_, r)| r.clone())),
        ));
    }
    parts
}

fn project(p: Pt, a: Pt, b: Pt) -> f64 {
    let l = dist(a, b);
    if l == 0. {
        0.
    } else {
        (((p.0 - a.0) * (b.0 - a.0) + (p.1 - a.1) * (b.1 - a.1)) / (l * l)).clamp(0., 1.)
    }
}
fn intersection(a: Pt, b: Pt, c: Pt, d: Pt) -> Option<(f64, f64)> {
    let (x, y, u, v) = (b.0 - a.0, b.1 - a.1, d.0 - c.0, d.1 - c.1);
    let det = x * v - y * u;
    if det.abs() <= 1e-12 * dist(a, b) * dist(c, d) {
        return None;
    }
    let t = ((c.0 - a.0) * v - (c.1 - a.1) * u) / det;
    let s = ((c.0 - a.0) * y - (c.1 - a.1) * x) / det;
    ((0.0..=1.).contains(&t) && (0.0..=1.).contains(&s)).then_some((t, s))
}

// Fixed precision offsets give stable event keys and deterministic shortest
// paths, including reversed collinear runs.
const UNITS: f64 = 1e9;
fn ticks(x: f64) -> i64 {
    (x * UNITS).round() as i64
}
type Event = (usize, i64);
type Edges = BTreeMap<Event, Vec<(Event, i64)>>;
fn link(edges: &mut Edges, a: Event, b: Event, cost: i64) {
    edges.entry(a).or_default().push((b, cost));
    edges.entry(b).or_default().push((a, cost));
}
#[derive(Clone, Copy)]
struct Span {
    a: Pt,
    b: Pt,
    offset: f64,
    length: f64,
}
impl Span {
    fn at(&self, t: f64) -> i64 {
        ticks(self.offset + t * self.length)
    }
}
fn spans(n: &Piece) -> Vec<Span> {
    if n.kind != ObjectKind::Track {
        return vec![Span {
            a: n.center,
            b: n.center,
            offset: 0.,
            length: 0.,
        }];
    }
    let mut offset = 0.;
    n.edges()
        .map(|(a, b)| {
            let length = dist(a, b) * n.scale;
            let span = Span {
                a,
                b,
                offset,
                length,
            };
            offset += length;
            span
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Interval {
    target: usize,
    lo: i64,
    hi: i64,
    start: i64,
    sign: i64,
}
impl Interval {
    fn project(self, x: i64) -> Option<Event> {
        (self.lo <= x && x <= self.hi)
            .then_some((self.target, self.start + self.sign * (x - self.lo)))
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LengthMeasurement {
    pub length_mm: Option<f64>,
    pub uncertain: bool,
}
pub struct RoutedLengthView {
    possible: Vec<usize>,
    pub version: Version,
    edges: Edges,
    names: BTreeMap<String, Vec<usize>>,
}
impl RoutedLengthView {
    pub fn new(view: &ElectricalConnectivityView) -> Self {
        let mut names: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut edges = Edges::new();
        let mut intervals = vec![vec![]; view.nodes.len()];
        for (i, a) in view.nodes.iter().enumerate() {
            if a.kind == ObjectKind::Zone {
                continue;
            }
            names.entry(a.name.clone()).or_default().push(i);
            for &j in &view.g_certain[i] {
                let b = &view.nodes[j];
                if i >= j || b.kind == ObjectKind::Zone {
                    continue;
                }
                let mut nearest = (f64::INFINITY, 0, 0);
                let mut exact = false;
                let other = spans(b);
                for u in spans(a) {
                    for v in &other {
                        if let Some((t, s)) = intersection(u.a, u.b, v.a, v.b) {
                            link(&mut edges, (i, u.at(t)), (j, v.at(s)), 0);
                            exact = true;
                            continue;
                        }
                        let t0 = project(v.a, u.a, u.b);
                        let t1 = project(v.b, u.a, u.b);
                        let s0 = project(u.a, v.a, v.b);
                        let s1 = project(u.b, v.a, v.b);
                        for (t, s) in [(t0, 0.), (t1, 1.), (0., s0), (1., s1)] {
                            let gap = dist(mix(u.a, u.b, t), mix(v.a, v.b, s));
                            if gap < nearest.0 {
                                nearest = (gap, u.at(t), v.at(s))
                            }
                        }
                        let cross =
                            (u.b.0 - u.a.0) * (v.b.1 - v.a.1) - (u.b.1 - u.a.1) * (v.b.0 - v.a.0);
                        if (t0 - t1).abs() > 1e-12
                            && (s0 - s1).abs() > 1e-12
                            && cross.abs() <= 1e-12 * u.length * v.length
                            && segment_distance(u.a, u.b, v.a, v.b)
                                < a.radius + b.radius - a.error - b.error
                        {
                            let (lo, hi) = (u.at(t0.min(t1)), u.at(t0.max(t1)));
                            let sign = if t1 > t0 { 1 } else { -1 };
                            let start = v.at(s0);
                            let end = start + sign * (hi - lo);
                            intervals[i].push(Interval {
                                target: j,
                                lo,
                                hi,
                                start,
                                sign,
                            });
                            intervals[j].push(Interval {
                                target: i,
                                lo: start.min(end),
                                hi: start.max(end),
                                start: if sign > 0 { lo } else { hi },
                                sign,
                            });
                            link(&mut edges, (i, lo), (j, start), 0);
                            link(&mut edges, (i, hi), (j, end), 0);
                            exact = true;
                        }
                    }
                }
                if !exact {
                    link(&mut edges, (i, nearest.1), (j, nearest.2), 0);
                }
            }
        }
        // Propagate all taps along a bundle of parallel contacts. A visited
        // object guard per seed avoids accumulating rounding errors in cycles.
        let seeds: Vec<_> = edges.keys().copied().collect();
        for seed in seeds {
            if intervals[seed.0].is_empty() {
                continue;
            }
            let mut queue = VecDeque::from([seed]);
            let mut seen = BTreeSet::from([seed.0]);
            while let Some(e) = queue.pop_front() {
                for &interval in &intervals[e.0] {
                    if let Some(next) = interval.project(e.1) {
                        if seen.insert(next.0) {
                            link(&mut edges, e, next, 0);
                            queue.push_back(next)
                        }
                    }
                }
            }
        }
        let ordered: Vec<_> = edges.keys().copied().collect();
        for w in ordered.windows(2) {
            if w[0].0 == w[1].0 {
                link(&mut edges, w[0], w[1], w[1].1 - w[0].1)
            }
        }
        // Include all ambiguous contacts only to diagnose missing lengths.
        // Plane travel is excluded even in this diagnostic graph.
        let mut possible = vec![BTreeSet::new(); view.nodes.len()];
        for (i, neighbors) in view.g_certain.iter().enumerate() {
            if view.nodes[i].kind != ObjectKind::Zone {
                possible[i].extend(
                    neighbors
                        .iter()
                        .filter(|&&j| view.nodes[j].kind != ObjectKind::Zone)
                        .copied(),
                );
            }
        }
        for &(i, j) in &view.ambiguous {
            if view.nodes[i].kind != ObjectKind::Zone && view.nodes[j].kind != ObjectKind::Zone {
                possible[i].insert(j);
                possible[j].insert(i);
            }
        }
        Self {
            version: view.version,
            possible: components(&possible, &HashMap::new()),
            names,
            edges,
        }
    }
    fn search(&self, sources: &[usize]) -> BTreeMap<Event, i64> {
        let mut best = BTreeMap::new();
        let mut queue = BinaryHeap::new();
        for &i in sources {
            best.insert((i, 0), 0);
            queue.push(Reverse((0, (i, 0))));
        }
        while let Some(Reverse((d, node))) = queue.pop() {
            if d != best[&node] {
                continue;
            }
            if let Some(neighbors) = self.edges.get(&node) {
                for &(n, cost) in neighbors {
                    let next = d + cost;
                    if next < *best.get(&n).unwrap_or(&i64::MAX) {
                        best.insert(n, next);
                        queue.push(Reverse((next, n)));
                    }
                }
            }
        }
        best
    }
    fn possible_path(&self, from: &str, to: &str) -> bool {
        let (Some(a), Some(b)) = (self.names.get(from), self.names.get(to)) else {
            return false;
        };
        a.iter()
            .any(|&i| b.iter().any(|&j| self.possible[i] == self.possible[j]))
    }
    pub fn measure(&self, from: &str, to: &str) -> LengthMeasurement {
        let length_mm = self.routed_distance(from, to);
        LengthMeasurement {
            length_mm,
            uncertain: length_mm.is_none() && self.possible_path(from, to),
        }
    }
    /// None includes paths that require historical ambiguity or plane travel.
    /// All reachable contacts for a residual budget, in one Dijkstra pass.
    pub(crate) fn distances_from(&self, from: &str) -> BTreeMap<&str, f64> {
        let Some(ids) = self.names.get(from) else {
            return BTreeMap::new();
        };
        let best = self.search(ids);
        self.names
            .iter()
            .filter_map(|(name, ids)| {
                ids.iter()
                    .filter_map(|&id| best.get(&(id, 0)))
                    .min()
                    .map(|&ticks| (name.as_str(), ticks as f64 / UNITS))
            })
            .collect()
    }
    pub fn routed_distance(&self, from: &str, to: &str) -> Option<f64> {
        let best = self.search(self.names.get(from)?);
        self.names
            .get(to)?
            .iter()
            .filter_map(|&i| best.get(&(i, 0)))
            .min()
            .map(|d| *d as f64 / UNITS)
    }
}

#[derive(Debug, Default)]
pub struct IntendedTopologyView {
    pub bypass_violations: Vec<usize>,
    pub order_violations: Vec<usize>,
    pub polarity_crossings: Vec<String>,
}
impl IntendedTopologyView {
    /// Each stage is a group of legal duplicate terminals for one lane.
    pub fn new(view: &ElectricalConnectivityView, stages: &[Vec<String>]) -> Self {
        let mut result = Self::default();
        let mut ids: HashMap<_, Vec<_>> = HashMap::new();
        for (i, p) in view.nodes.iter().enumerate() {
            if p.kind == ObjectKind::Pad {
                ids.entry(&p.name).or_default().push(i)
            }
        }
        let groups: Vec<Vec<usize>> = stages
            .iter()
            .map(|stage| {
                stage
                    .iter()
                    .filter_map(|key| ids.get(key))
                    .flatten()
                    .copied()
                    .collect()
            })
            .collect();
        // Re-test only previously certified edges adjacent to the cut.
        // No new adjacency can appear by removing copper. Preserve distant
        // taps on long strokes on both sides of a stage.
        let reachable = |starts: &[usize], goals: &[usize], excluded: Vec<usize>| {
            let mut cuts: HashMap<usize, Vec<Piece>> = HashMap::new();
            for stage in excluded {
                let pad = &view.nodes[stage];
                cuts.insert(stage, vec![]);
                let cutter = if let Some(poly) = &pad.area {
                    DrillShape::Profile(poly.clone())
                } else {
                    DrillShape::Slot(pad.path[0], pad.path[1], pad.radius)
                };
                for &j in &view.g_certain[stage] {
                    let n = &view.nodes[j];
                    if n.kind == ObjectKind::Track {
                        let parts = cuts.remove(&j).unwrap_or_else(|| vec![n.clone()]);
                        cuts.insert(
                            j,
                            parts
                                .into_iter()
                                .flat_map(|n| n.cut(&cutter, true))
                                .collect(),
                        );
                    } else if n.kind == ObjectKind::Zone {
                        let parts = cuts.remove(&j).unwrap_or_else(|| vec![n.clone()]);
                        cuts.insert(
                            j,
                            parts
                                .into_iter()
                                .flat_map(|n| n.cut_zone(&cutter))
                                .collect(),
                        );
                    } else if n.kind == ObjectKind::Via {
                        cuts.insert(j, vec![]);
                    }
                }
            }
            let pieces = |i: usize| {
                cuts.get(&i)
                    .map_or(std::slice::from_ref(&view.nodes[i]), Vec::as_slice)
            };
            let mut stack: Vec<_> = starts.iter().map(|&i| (i, 0)).collect();
            let mut seen = BTreeSet::new();
            while let Some((i, k)) = stack.pop() {
                if !seen.insert((i, k)) {
                    continue;
                }
                let Some(a) = pieces(i).get(k) else { continue };
                if goals.contains(&i) {
                    return true;
                }
                for &j in &view.g_certain[i] {
                    for (l, b) in pieces(j).iter().enumerate() {
                        if !cuts.contains_key(&i) && !cuts.contains_key(&j)
                            || classify(a.gap(b), a.relative_error(b))
                                == PhysicalState::CertainContact
                        {
                            stack.push((j, l));
                        }
                    }
                }
            }
            false
        };
        for (i, pair) in groups.windows(2).enumerate() {
            let excluded = groups
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i && *j != i + 1)
                .flat_map(|(_, g)| g.iter().copied())
                .collect::<Vec<_>>();
            let pins = pair.concat();
            if pair.iter().any(Vec::is_empty)
                || pins
                    .windows(2)
                    .any(|w| !reachable(&w[..1], &w[1..], excluded.clone()))
            {
                result.order_violations.push(i);
            }
        }
        for i in 1..groups.len().saturating_sub(1) {
            if !groups[i].is_empty()
                && reachable(
                    &groups[..i].concat(),
                    &groups[i + 1..].concat(),
                    groups[i].clone(),
                )
            {
                result.bypass_violations.push(i);
            }
        }
        result
    }
}

impl ElectricalConnectivityView {
    fn endpoint(&self, reference: &Value) -> Option<String> {
        let prefix = format!(
            "{}:{}:",
            label(&reference["comp_id"]),
            label(&reference["pad_number"])
        );
        let suffix = label(&reference["pad_id"]);
        let mut names = self
            .nodes
            .iter()
            .filter(|p| {
                p.kind == ObjectKind::Pad
                    && p.net == reference["net"]
                    && p.name
                        .strip_prefix(&prefix)
                        .is_some_and(|id| suffix.is_empty() || id == suffix)
            })
            .map(|n| &n.name);
        let name = names.next()?;
        names.all(|other| other == name).then(|| name.clone())
    }
    fn evaluate(&mut self, contract: &Value, only_net: Option<&str>) -> BTreeMap<String, String> {
        let mut results = BTreeMap::new();
        let status = |pass: bool| String::from(if pass { "ok" } else { "failed" });
        for (net, p) in &self.partition {
            results.insert(format!("connectivity:{net}"), status(p.len() <= 1));
        }
        for class in list(&contract["net_classes"]) {
            let rule = crate::protocol::class_rule(class);
            let mut necks = HashMap::new();
            let ok = self
                .nodes
                .iter()
                .filter(|o| {
                    o.kind == ObjectKind::Track && list(&class["nets"]).iter().any(|n| *n == o.net)
                })
                .all(|o| {
                    2. * o.radius + 1e-7 >= rule.width
                        || necks
                            .entry(&o.net)
                            .or_insert_with(|| self.certified_necks(&o.net, rule))
                            .contains(&o.name)
                });
            results.insert(format!("net_class:{}", label(&class["name"])), status(ok));
        }
        if !list(&contract["decoupling"]).is_empty() {
            let length = RoutedLengthView::new(self);
            for (i, cap) in list(&contract["decoupling"]).iter().enumerate() {
                if only_net.is_some_and(|n| cap["cap_endpoint"]["net"] != n) {
                    continue;
                }
                let value = if let (Some(a), Some(b)) = (
                    self.endpoint(&cap["cap_endpoint"]),
                    self.endpoint(&cap["target_endpoint"]),
                ) {
                    let center =
                        |id: &str| self.nodes.iter().find(|o| o.name == id).unwrap().center;
                    let limit = cap["max_routed_len_mm"]
                        .as_f64()
                        .or(cap["max_dist_mm"].as_f64())
                        .unwrap_or(2.5);
                    let measured = length.routed_distance(&a, &b);
                    if let Some(d) = measured {
                        self.measured.insert(i, d);
                    }
                    if let Some(d) = measured.filter(|&d| d > limit + 1e-9) {
                        self.over_length.push((i, d, limit));
                    }
                    status(
                        dist(center(&a), center(&b))
                            <= cap["max_dist_mm"].as_f64().unwrap_or(2.5) + 1e-9
                            && measured.is_some_and(|d| d <= limit + 1e-9),
                    )
                } else {
                    "unverified".into()
                };
                results.insert(format!("decoupling:{i}"), value);
            }
        }
        if only_net.is_some() {
            return results;
        }
        for pair in list(&contract["diff_pairs"]) {
            let t = IntendedTopologyView::check(self, pair);
            let vias = ["positive_net", "negative_net"]
                .iter()
                .map(|&key| {
                    self.nodes
                        .iter()
                        .filter(|o| o.kind == ObjectKind::Via && pair[key] == o.net)
                        .map(|o| o.id)
                        .collect::<BTreeSet<_>>()
                        .len()
                })
                .max()
                .unwrap_or(0);
            results.insert(
                format!("diff_pair:{}", label(&pair["name"])),
                status(
                    vias <= pair["max_vias"].as_u64().unwrap_or(2) as usize
                        && t.order_violations.is_empty()
                        && t.bypass_violations.is_empty()
                        && t.polarity_crossings.is_empty(),
                ),
            );
        }
        results
    }
}

impl IntendedTopologyView {
    pub fn check(view: &ElectricalConnectivityView, pair: &Value) -> Self {
        let mut result = Self::default();
        let chain = list(&pair["flow_chain"]);
        let stages = list(&pair["stages"]);
        if !chain.is_empty()
            && (chain.len() != stages.len()
                || chain
                    .iter()
                    .zip(stages)
                    .any(|(id, s)| *id != s["comp_id"] && *id != s["designator"]))
        {
            result.order_violations.push(0);
        }
        for (pol, net) in [
            ("pos", &pair["positive_net"]),
            ("neg", &pair["negative_net"]),
        ] {
            let mut groups = vec![];
            for (i, s) in stages.iter().enumerate() {
                let mut pins = vec![];
                for direction in ["in", "out"] {
                    let role = format!("diff_{pol}_{direction}");
                    let mut found = false;
                    for r in list(&s["endpoint_refs"])
                        .iter()
                        .filter(|r| r["role"] == role)
                    {
                        found = true;
                        let opposite = if pol == "pos" {
                            &pair["negative_net"]
                        } else {
                            &pair["positive_net"]
                        };
                        let mut swapped = r.clone();
                        swapped["net"] = opposite.clone();
                        if r["net"] == *opposite
                            || (view.endpoint(r).is_none() && view.endpoint(&swapped).is_some())
                        {
                            result.polarity_crossings.push(format!("{i}:{role}"));
                        }
                        if let Some(key) = view
                            .endpoint(r)
                            .filter(|_| r["net"] == *net && s["comp_id"] == r["comp_id"])
                        {
                            pins.push(key)
                        } else {
                            result.order_violations.push(i)
                        }
                    }
                    if !found
                        && (if direction == "in" {
                            i > 0
                        } else {
                            i + 1 < stages.len()
                        })
                    {
                        result.order_violations.push(i);
                    }
                }
                groups.push(pins);
            }
            let lane = Self::new(view, &groups);
            result.bypass_violations.extend(lane.bypass_violations);
            result.order_violations.extend(lane.order_violations);
        }
        result
    }
}

pub fn inspect(req: &Value, tracks: &[Value], vias: &[Value]) -> Value {
    let base = ImmutableBase::from_routing(req, tracks, vias);
    let v = ElectricalConnectivityView::new(&base.view());
    let lengths = RoutedLengthView::new(&v);
    let mut distances = BTreeMap::new();
    let mut uncertain_lengths = BTreeMap::new();
    for groups in v.partition.values() {
        let pins: Vec<_> = groups.iter().flatten().collect();
        for &a in &pins {
            let best = lengths.search(&lengths.names[a]);
            let mut row = BTreeMap::new();
            let mut uncertain = BTreeMap::new();
            for &b in &pins {
                let d = lengths.names[b]
                    .iter()
                    .filter_map(|&i| best.get(&(i, 0)))
                    .min()
                    .map(|d| *d as f64 / UNITS);
                row.insert(b, d);
                uncertain.insert(b, d.is_none() && lengths.possible_path(a, b));
            }
            distances.insert(a, row);
            uncertain_lengths.insert(a, uncertain);
        }
    }
    json!({"partition":v.partition,"compat_partition":v.compat_partition,"islands":v.islands,
        "constraints":v.constraints,"evidence":v.evidence,"distances":distances,"uncertain_lengths":uncertain_lengths})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn track(name: &str, layer: i64, a: Pt, b: Pt) -> Value {
        json!({"id":name,"layer_id":layer,"net":"n","width_mm":0.2,
            "start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1})
    }
    fn pad(name: &str, x: f64, y: f64, l: i64) -> Value {
        json!({"id":name,"x_mm":x,"y_mm":y,"pads":[{"pad_number":"1","net":"n","layer_id":l,
            "width_mm":0.4,"height_mm":0.4,"corner_radius_mm":0.09}]})
    }
    #[test]
    fn f07_rounded_lands_arc_and_all_midspan_zones() {
        let mut arc = track("arc", 1, (0., 0.), (2., 0.));
        arc["arc_angle_deg"] = json!(180.);
        let tracks = [arc, track("spoke", 1, (1., -1.), (5., -1.))];
        let zone = |id: &str, x: f64| {
            json!({"kind":"copper_zone","layer_ids":[1],"net":"n","region_id":id,
            "outer_ring_mm":[[x,-1.1],[x+0.3,-1.1],[x+0.3,-0.1],[x,-0.1]]})
        };
        let req = json!({"board":{"components":[pad("A",0.,0.,1),pad("B",3.,0.,1),pad("C",4.,0.,1),pad("D",0.3,0.,1)],
            "geometry_regions":[zone("one",3.),zone("two",4.)]}});
        let report = inspect(&req, &tracks, &[]);
        assert_eq!(
            report["islands"]["n"],
            json!([["A:1:", "B:1:", "C:1:", "D:1:", "arc", "one", "spoke", "two"]])
        );
        assert!(report["distances"]["A:1:"]["C:1:"].is_null());
    }
    #[test]
    fn rigid_pad_overlap_excludes_only_shared_writeback() {
        for (offset, radius, certain) in [
            (0.39995, 0., true),
            (0.4, 0., false),
            (0.40005, 0., false),
            (0.39995, 0.1, false),
            (0.3998, 0.1, true),
        ] {
            let mut comp = pad("U", 0., 0., 1);
            comp["pads"][0]["corner_radius_mm"] = json!(radius);
            let mut second = comp["pads"][0].clone();
            second["pad_number"] = json!("2");
            second["rel_x_mm"] = json!(offset);
            comp["pads"].as_array_mut().unwrap().push(second);
            let req = json!({"board":{"components":[comp]}});
            let report = inspect(&req, &[], &[]);
            assert_eq!(
                list(&report["partition"]["n"]).len(),
                if certain { 1 } else { 2 }
            );
            let bound = num(&report["evidence"][0]["uncertainty_bound_mm"]);
            assert!((bound - 2. * (uncertainty(radius, false) - WRITEBACK_ERROR_MM)).abs() < 1e-12);
        }
    }
    #[test]
    fn f08_uncertainty_depends_on_discretization() {
        use PhysicalState::*;
        let straight = 2. * uncertainty(0.1, false);
        assert_eq!(classify(-0.0012, straight), CertainContact);
        assert_eq!(
            classify(-0.0012, uncertainty(0.1, true) + straight * 0.5),
            NumericallyAmbiguous
        );
        assert_eq!(classify(0.002, straight), NumericallyAmbiguous);
        assert_eq!(classify(0.00201, straight), CertainSeparation);
    }
    #[test]
    fn f19_only_identical_baseline_pair_can_inherit_gap() {
        let old = track("old", 1, (0., 0.), (1., 0.));
        let new = track("new", 1, (1.2015, 0.), (3., 0.));
        let req =
            json!({"board":{"components":[pad("A",0.,0.,1),pad("B",3.,0.,1)],"tracks":[old,new]}});
        let mut tracks = list(&req["board"]["tracks"]).to_vec();
        let report = inspect(&req, &tracks, &[]);
        assert_eq!(list(&report["partition"]["n"]).len(), 2);
        assert_eq!(list(&report["compat_partition"]["n"]).len(), 1);
        tracks[1]["end_x_mm"] = json!(3.1);
        let changed = inspect(&req, &tracks, &[]);
        assert_eq!(list(&changed["compat_partition"]["n"]).len(), 2);
        assert!(changed["distances"]["A:1:"]["B:1:"].is_null());
        assert_eq!(changed["uncertain_lengths"]["A:1:"]["B:1:"], json!(true));
        assert_eq!(report["uncertain_lengths"]["A:1:"]["B:1:"], json!(true));
    }
    #[test]
    fn i7_parallel_transfer_preserves_tee_and_via_events() {
        let req = json!({"board":{"components":[pad("A",5.,-3.,1),pad("B",9.,2.15,2)]}});
        let tracks = [
            track("long", 1, (0., 0.), (10., 0.)),
            track("parallel", 1, (12., 0.15), (2., 0.15)),
            track("tee", 1, (5., 0.), (5., -3.)),
            track("tail", 2, (9., 0.15), (9., 2.15)),
        ];
        let vias =
            [json!({"id":"v","net":"n","x_mm":9,"y_mm":0.15,"diameter_mm":0.6,"drill_mm":0.3})];
        assert_eq!(
            inspect(&req, &tracks, &vias)["distances"]["A:1:"]["B:1:"],
            json!(9.0)
        );
    }
    #[test]
    fn f07_drill_severs_zone_neck_but_not_wide_plane() {
        for (half, count) in [(0.15, 2), (1., 1)] {
            let req = json!({"board":{"geometry_regions":[{"kind":"copper_zone","region_id":"plane","net":"n",
                "layer_ids":[1],"outer_ring_mm":[[-2.,-half],[2.,-half],[2.,half],[-2.,half]]}]}});
            let hole = json!({"id":"npth","feature_role":"mounting_hole","x_mm":0.,"y_mm":0.,
                            "diameter_mm":0.6,"drill_mm":0.6});
            let result = inspect(&req, &[], &[hole]);
            assert_eq!(list(&result["islands"]["n"]).len(), count);
        }
    }
    #[test]
    fn f07_no_conduction_inside_void_or_on_missing_land() {
        let req = json!({"board":{"active_copper_layers":[1,8,2]}});
        let vias = [
            json!({"id":"v","net":"n","diameter_mm":0.8,"drill_mm":0.5,"unused_inner_layers":[8]}),
        ];
        let tracks = [
            track("inside", 1, (0., 0.), (0.01, 0.)),
            track("inner", 8, (-1., 0.), (1., 0.)),
        ];
        assert_eq!(
            list(&inspect(&req, &tracks, &vias)["islands"]["n"]).len(),
            3
        );
    }
    #[test]
    fn f23_remove_stage_footprint_without_erasing_distant_taps() {
        let req =
            json!({"board":{"components":[pad("A",0.,0.,1),pad("B",5.,0.,1),pad("C",10.,0.,1)]}});
        let groups = vec![
            vec!["A:1:".into()],
            vec!["B:1:".into()],
            vec!["C:1:".into()],
        ];
        let tracks = vec![
            track("straight", 1, (0., 0.), (10., 0.)),
            track("up", 1, (2., 0.), (2., 1.)),
            track("loop", 1, (2., 1.), (8., 1.)),
            track("down", 1, (8., 1.), (8., 0.)),
        ];
        let view = |tracks: &[Value]| {
            ElectricalConnectivityView::new(&ImmutableBase::from_routing(&req, tracks, &[]).view())
        };
        let simple = view(&tracks[..1]);
        assert!(IntendedTopologyView::new(&simple, &groups)
            .bypass_violations
            .is_empty());
        assert_eq!(
            IntendedTopologyView::new(&view(&tracks), &groups).bypass_violations,
            [1]
        );
        let mut swapped = groups;
        swapped.swap(1, 2);
        assert_eq!(
            IntendedTopologyView::new(&simple, &swapped).order_violations,
            [0]
        );
    }
    #[test]
    fn f07_nonplated_hole_splits_tracks() {
        let req = json!({"board":{"components":[pad("A",0.,0.,1),pad("C",10.,0.,1),
            {"id":"hole","x_mm":5,"pads":[{"plated":false,"hole_mm":1}]}]}});
        let report = inspect(&req, &[track("cross", 1, (0., 0.), (10., 0.))], &[]);
        assert_eq!(list(&report["partition"]["n"]).len(), 2);
    }
}
