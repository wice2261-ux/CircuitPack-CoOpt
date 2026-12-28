//! Per-layer physical copper and swept-segment legality tests.
use crate::geometry::{
    active, ids, label, list, num, segment_sq, track_points, transform_pads, Bounds, Polygon, Pt,
    Shape,
};
use rstar::{RTree, RTreeObject, AABB};
use serde_json::Value;
use std::collections::HashMap;

// Leave room for writeback rounding while allowing exact class-pitch lanes.
// After subtracting this tolerance we must still reject physical contact.
pub(crate) const EPS: f64 = 1e-8;
// An unauthorized bore must *clear* the pad after millimetre quantization.
const BORE_PAD_MARGIN: f64 = 1e-3;

pub(crate) fn prohibits(flags: &[Value], kind: &str) -> bool {
    flags.is_empty()
        || flags
            .iter()
            .any(|flag| label(flag).eq_ignore_ascii_case(kind))
}

use crate::geometry::{segment_distance, DrillShape};
use crate::protocol::{via_land, LayerOperationPolicy, Permission, ResolvedRule, Vip};

/// Bind string-keyed class and policy selectors once before a search.
#[derive(Clone, Copy)]
pub struct Net<'a> {
    name: &'a str,
    clearance: f64,
    selector: usize,
}
#[derive(Clone)]
struct DrillItem {
    antipad_land: f64,
    shape: DrillShape,
    physical_drill_span: Vec<i64>,
    net: String,
    plated: bool,
    approved_structure_id: String,
    obj_id: String,
}
impl RTreeObject for DrillItem {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        envelope(self.shape.bounds())
    }
}

#[derive(Default, Clone)]
struct DrillIndex(RTree<DrillItem>);
enum Probe<'a> {
    Trace(i64),
    Through { land: f64, structure: &'a str },
}
impl DrillIndex {
    /// Return the incumbent identity to allow an independent diagnostic query.
    fn conflict(
        &self,
        net: &str,
        a: Pt,
        b: Pt,
        r: f64,
        probe: Probe,
        rules: &ResolvedRule,
    ) -> Option<&str> {
        let reach = match probe {
            Probe::Trace(_) => r + rules.hole_copper,
            Probe::Through { land, .. } => {
                (land + rules.hole_copper).max(r + rules.same.max(rules.diff).max(rules.plated))
            }
        };
        let area = envelope(Bounds::around(a, b, reach));
        self.0
            .locate_in_envelope_intersecting(&area)
            .find_map(|hole| {
                let same = !net.is_empty() && hole.net == net;
                let threshold = match probe {
                    Probe::Trace(layer) => {
                        if !hole.physical_drill_span.contains(&layer) || (same && hole.plated) {
                            return None;
                        }
                        r + rules.hole_copper
                    }
                    Probe::Through { land, structure } => {
                        // Generated through drills intersect every existing machining span.
                        if same
                            && !structure.is_empty()
                            && structure == hole.approved_structure_id
                            && rules.approved.contains(&hole.approved_structure_id)
                        {
                            return None;
                        }
                        let mut gap = if same { rules.same } else { rules.diff };
                        if hole.plated {
                            gap = gap.max(rules.plated);
                        }
                        if same && hole.plated {
                            r + gap
                        } else {
                            (r + gap).max(land + rules.hole_copper)
                        }
                    }
                };
                hole.shape
                    .violates(a, b, threshold)
                    .then_some(hole.obj_id.as_str())
            })
    }
}

#[derive(Clone, Copy)]
struct Smd {
    authorized: Option<bool>,
    expansion: Option<f64>,
}

#[derive(PartialEq, Debug)]
enum Relation {
    Outside,
    Intersect,
    Inside,
}
#[derive(PartialEq, Debug)]
enum Mask {
    Unknown,
    Sufficient,
    Insufficient,
}
#[derive(Debug)]
struct ViaPadInteraction {
    copper_relation: Relation,
    drill_relation: Relation,
    mask_relation: Mask,
    authorization: bool,
}
impl ViaPadInteraction {
    fn permitted(&self) -> bool {
        match (
            &self.drill_relation,
            &self.copper_relation,
            &self.mask_relation,
        ) {
            (Relation::Inside | Relation::Intersect, _, _) => self.authorization,
            (_, _, Mask::Insufficient) => false,
            // Unknown mask semantics are left for independent audit, not certified.
            _ => true,
        }
    }
}
impl Copper {
    fn interaction(
        &self,
        p: Pt,
        r: f64,
        d: f64,
        mask: Option<f64>,
        rules: &ResolvedRule,
        smd: Smd,
    ) -> ViaPadInteraction {
        let gap = match &self.shape {
            Shape::Segment(a, b) => segment_distance(*a, *b, p, p),
            Shape::Area(poly) => poly.signed_distance(p),
        } - self.radius;
        let relation = |radius| {
            if gap + radius <= 0. {
                Relation::Inside
            } else if gap <= radius {
                Relation::Intersect
            } else {
                Relation::Outside
            }
        };
        let mask_relation = match (smd.expansion, mask) {
            (Some(a), Some(b)) if rules.mask_bridge > 0. => {
                if r + b > 0. && gap - r - a - b + EPS < rules.mask_bridge {
                    Mask::Insufficient
                } else {
                    Mask::Sufficient
                }
            }
            _ => Mask::Unknown,
        };
        let authorization =
            rules.vip != Vip::Forbidden && smd.authorized.unwrap_or(rules.vip == Vip::Allow);
        ViaPadInteraction {
            copper_relation: relation(r),
            drill_relation: if !authorization && gap > d && gap - d <= BORE_PAD_MARGIN + EPS {
                Relation::Intersect
            } else {
                relation(d)
            },
            mask_relation,
            authorization,
        }
    }
}

#[derive(Clone, Copy)]
enum Primitive {
    Pad,
    Track,
    Via,
    Zone,
}

#[derive(Clone)]
struct Copper {
    object_id: String,
    routed: bool,
    replaceable: bool,
    envelope: AABB<[f64; 2]>,
    shape: Shape,
    radius: f64,
    net: String,
    clearance: f64,
    zone: Option<usize>,
    smd: Option<Smd>,
}

impl RTreeObject for Copper {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        self.envelope
    }
}

fn envelope(Bounds((x, y), (u, v)): Bounds) -> AABB<[f64; 2]> {
    AABB::from_corners([x, y], [u, v])
}

#[derive(Clone, Default)]
struct Layer {
    copper: RTree<Copper>,
    policies: Vec<LayerOperationPolicy>,
    legacy_plane: Option<String>,
    mask: Option<f64>,
    keepins: Vec<Polygon>,
    track_exclusions: Vec<Polygon>,
    via_exclusions: Vec<Polygon>,
}

impl Layer {
    fn permission(
        &self,
        net: Net,
        a: Pt,
        b: Pt,
        r: f64,
        op: impl Fn(&LayerOperationPolicy) -> Permission,
    ) -> Permission {
        let sweep = Bounds::around(a, b, r);
        if self.policies.is_empty() {
            return Permission::Allow;
        }
        let mut cost = 1.0_f64;
        for rule in self
            .policies
            .iter()
            .rev()
            .filter(|rule| rule.matches(net.selector))
        {
            let gate = op(rule);
            let full = rule.area.is_none_or(|rect| rect.covers(sweep));
            if !full {
                let region = rule.area.unwrap();
                if !region.intersects(sweep) {
                    continue;
                }
                let Bounds((x, y), (u, v)) = region;
                let corners = [(x, y), (u, y), (u, v), (x, v), (x, y)];
                if !region.covers(Bounds(a, a))
                    && !corners
                        .windows(2)
                        .any(|e| segment_sq(a, b, e[0], e[1]) <= r * r)
                {
                    continue;
                }
            }
            if !gate.permits() {
                return gate;
            }
            if let Permission::Avoid(scale) = gate {
                cost = cost.max(scale);
            }
            // Local allow cannot authorize the part of a sweep outside its region.
            if full {
                break;
            }
        }
        if cost > 1. {
            Permission::Avoid(cost)
        } else {
            Permission::Allow
        }
    }
    fn clear(
        &self,
        net: Net,
        a: Pt,
        b: Pt,
        r: f64,
        via: Option<(f64, Option<f64>, &ResolvedRule)>,
        mut overlaps: Option<&mut usize>,
    ) -> bool {
        let allowed = if let Some((drill, _, _)) = via {
            self.permission(net, a, b, r, |op| op.land).permits()
                && self.permission(net, a, b, drill, |op| op.drill).permits()
        } else {
            self.permission(net, a, b, r, |op| op.track).permits()
                && self
                    .legacy_plane
                    .as_ref()
                    .is_none_or(|name| name == net.name)
        };
        if !allowed {
            return false;
        }
        let own = net.clearance;
        let exclusions = if via.is_some() {
            &self.via_exclusions
        } else {
            &self.track_exclusions
        };
        if exclusions.iter().any(|poly| poly.touches(a, b, r + EPS))
            || (!self.keepins.is_empty() && !self.keepins.iter().any(|poly| poly.covers(a, b, r)))
        {
            return false;
        }
        // Indexed AABBs include the incumbent's clearance. The query includes
        // our own. The exact distance check uses their maximum, never their sum.
        let drill_reach = via.map_or(0., |(d, _, rules)| d + rules.hole_copper);
        let mask_reach = via.map_or(0., |(_, m, rules)| {
            r + m.unwrap_or_default() + rules.mask_bridge
        });
        let area = envelope(Bounds::around(
            a,
            b,
            (r + own).max(drill_reach + BORE_PAD_MARGIN).max(mask_reach) + EPS,
        ));
        self.copper
            .locate_in_envelope_intersecting(&area)
            .all(|item| {
                if let (Some((d, mask, rules)), Some(smd)) = (via, item.smd) {
                    if !item.interaction(a, r, d, mask, rules, smd).permitted() {
                        return false;
                    }
                }
                let same = item.net == net.name && !net.name.is_empty();
                if same && self.permission(net, a, b, r, |op| op.attach).permits() {
                    return true;
                }
                let threshold = item.radius
                    + if same {
                        r + EPS
                    } else {
                        (r + (own.max(item.clearance) - EPS).max(EPS)).max(drill_reach - EPS)
                    };
                if !same && item.replaceable {
                    if let (Some(count), Shape::Segment(c, d)) =
                        (overlaps.as_deref_mut(), &item.shape)
                    {
                        let sq = segment_sq(a, b, *c, *d);
                        // Only annular copper can negotiate. The proposed bore
                        // still needs hole-to-copper clearance on every layer.
                        if via.is_some() && sq <= (item.radius + drill_reach - EPS).powi(2) {
                            return false;
                        }
                        *count += usize::from(sq <= threshold * threshold);
                        return true;
                    }
                }
                match &item.shape {
                    Shape::Segment(c, d) => segment_sq(a, b, *c, *d) > threshold * threshold,
                    Shape::Area(poly) => !poly.touches(a, b, threshold),
                }
            })
    }
}

#[derive(Clone)]
pub struct World {
    pub(crate) density: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    pub(crate) present_factor: Option<f64>,
    targets: std::sync::Arc<std::collections::BTreeSet<String>>,
    pub(crate) congestion: Option<std::sync::Arc<crate::congestion::CongestionMap>>,
    layers: Vec<(i64, Layer)>,
    window: Option<Bounds>,
    pub(crate) outlines: Vec<Polygon>,
    pub(crate) cutouts: Vec<Polygon>,
    classes: HashMap<String, f64>,
    // Written only after validating entire narrow components in a physical view.
    pub(crate) certified_necks: HashMap<String, f64>,
    selectors: HashMap<String, usize>,
    drills: DrillIndex,
    rules: ResolvedRule,
    pub legacy_planes: bool,
    default_clearance: f64,
    clearance_bound: f64,
}

impl World {
    /// Build static board geometry. The routing session adds its selected
    /// locked and frozen tracks/vias before making the first search.
    pub fn new(request: &Value) -> Self {
        Self::with_fills(request, true)
    }
    pub(crate) fn with_fills(request: &Value, keep_derived: bool) -> Self {
        let board = &request["board"];
        let mut classes = HashMap::new();
        for class in list(&request["contract"]["net_classes"]) {
            for net in list(&class["nets"]) {
                let entry = classes.entry(label(net).to_owned()).or_insert(0.0f64);
                *entry = entry.max(num(&class["clearance_mm"]));
            }
        }
        let active = active(board);
        let rules = ResolvedRule::new(request, &active);
        let default_clearance = board["default_clearance_mm"].as_f64().unwrap_or(0.15);
        // Upper bound for queries on raw geometry (unexpanded R-tree entries).
        // Layer::clear also includes the incumbent's margin in each envelope.
        let via_mask = rules.mask.iter().flatten().copied().fold(0., f64::max);
        let mut pad_mask = 0.0_f64;
        let clearance_bound = classes
            .values()
            .copied()
            .fold(default_clearance, f64::max)
            .max(rules.native_track)
            .max(rules.native_contact)
            .max(rules.same)
            .max(rules.diff)
            .max(rules.plated)
            .max(rules.hole_copper)
            .max(BORE_PAD_MARGIN);
        let mut world = Self {
            density: (request["ablation"]["ablate_density_field"] != true).then(Default::default),
            congestion: None,
            present_factor: None,
            targets: Default::default(),
            layers: active
                .iter()
                .map(|&layer| (layer, Layer::default()))
                .collect(),
            window: request["local_window"]
                .as_object()
                .map(|_| Bounds::parse(&request["local_window"])),
            outlines: vec![],
            cutouts: vec![],
            classes,
            certified_necks: HashMap::new(),
            selectors: HashMap::new(),
            drills: DrillIndex::default(),
            rules,
            legacy_planes: !crate::pour::enabled(request)
                && list(&board["layer_operation_policies"]).is_empty()
                && list(&request["contract"]["layer_policies"]).is_empty(),
            default_clearance,
            clearance_bound,
        };
        for (id, layer) in &mut world.layers {
            let spec = list(&board["layer_stack"])
                .iter()
                .find(|v| v["layer_id"] == *id);
            layer.mask = match spec.map(|v| label(&v["side"])) {
                Some("OUTER_TOP") => world.rules.mask[0],
                Some("OUTER_BOTTOM") => world.rules.mask[1],
                None if *id == 1 => world.rules.mask[0],
                None if *id == 2 => world.rules.mask[1],
                _ => None,
            };
            if world.legacy_planes {
                layer.legacy_plane = board["plane_layer_nets"][id.to_string()]
                    .as_str()
                    .map(str::to_owned);
            }
            for op in list(&board["layer_operation_policies"])
                .iter()
                .chain(list(&request["contract"]["layer_policies"]))
            {
                if op["layer_id"] == *id {
                    layer
                        .policies
                        .push(LayerOperationPolicy::compile(op, &mut world.selectors));
                }
            }
        }
        for pad in transform_pads(request, false) {
            pad_mask = pad_mask.max(pad.mask.unwrap_or_default());
            let pad_id = crate::views::pad_key(&pad);
            if let Some(shape) = pad.drill {
                world.drills.0.insert(DrillItem {
                    shape,
                    antipad_land: 0.,
                    physical_drill_span: active.clone(),
                    net: pad.net.clone(),
                    plated: pad.plated,
                    approved_structure_id: String::new(),
                    obj_id: format!("{}:{}", pad.comp, pad.id),
                });
            }
            world.insert(
                (&pad_id, Primitive::Pad, false),
                &pad.net,
                &pad.layers,
                pad.shape,
                pad.radius,
                None,
                pad.smd.then_some(Smd {
                    authorized: pad.via_in_pad,
                    expansion: pad.mask,
                }),
            );
        }
        for (id, region) in list(&board["geometry_regions"]).iter().enumerate() {
            if crate::pour::enabled(request) && region["feature_role"] == "derived_fill" {
                continue;
            }
            if !keep_derived
                && matches!(
                    label(&region["feature_role"]),
                    "derived_fill" | "derived_teardrop"
                )
            {
                continue;
            }
            let shape = Polygon::region(region);
            let mut layers = ids(&region["layer_ids"]);
            if layers.is_empty() || layers.contains(&12) {
                layers = active.clone();
            }
            match label(&region["kind"]) {
                "board_outline" => world.outlines.push(shape),
                "cutout" => world.cutouts.push(shape),
                "copper_zone"
                    if region["is_filled"] != false
                        && region["feature_role"] != "pour_intent"
                        && !matches!(label(&region["fill_validity"]), "stale" | "missing")
                        && (region["feature_role"] != "derived_fill"
                            || matches!(label(&region["fill_validity"]), "valid" | "rebuilt")) =>
                {
                    world.insert(
                        (label(&region["region_id"]), Primitive::Zone, false),
                        label(&region["net"]),
                        &layers,
                        Shape::Area(shape),
                        0.0,
                        Some(id),
                        None,
                    )
                }
                "keepout" | "route_keepin" => {
                    let flags = list(&region["prohibit_types"]);
                    for (n, layer) in &mut world.layers {
                        if !layers.contains(n) {
                            continue;
                        }
                        if region["kind"] == "route_keepin" {
                            layer.keepins.push(shape.clone());
                        } else {
                            if prohibits(flags, "TRACK") {
                                layer.track_exclusions.push(shape.clone());
                            }
                            if prohibits(flags, "VIA") {
                                layer.via_exclusions.push(shape.clone());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if world.outlines.is_empty() && board["board_outline_bbox"].is_object() {
            let Bounds((x, y), (u, v)) = Bounds::parse(&board["board_outline_bbox"]);
            world.outlines.push(Polygon::region(
                &serde_json::json!({"outer_ring_mm":[[x,y],[u,y],[u,v],[x,v]]}),
            ));
        }
        world.clearance_bound =
            clearance_bound.max(pad_mask + via_mask + world.rules.mask_bridge) + EPS;
        world
    }

    pub(crate) fn layer_ids(&self) -> impl Iterator<Item = i64> + '_ {
        self.layers.iter().map(|(id, _)| *id)
    }
    // The base world already contains immutable and outside-window copper.
    // Only subsequent insertions for participating targets can negotiate.
    pub(crate) fn begin_negotiation(&mut self, targets: &std::collections::BTreeSet<String>) {
        self.targets = std::sync::Arc::new(targets.clone());
    }
    pub(crate) fn negotiating_multiple_nets(&self) -> bool {
        self.congestion.is_some() && self.targets.len() > 1
    }

    /// Restore the session's mutable partition after a transactional rebuild.
    /// Certified neck geometry is re-indexed by the transaction view, but the
    /// base (including movable-looking objects outside the window) stays hard.
    pub(crate) fn inherit_negotiation(&mut self, old: &Self) {
        self.density.clone_from(&old.density);
        if old.targets.is_empty() {
            return;
        }
        self.targets = old.targets.clone();
        self.present_factor = old.present_factor;
        let frozen: std::collections::HashSet<_> = old
            .layers
            .iter()
            .flat_map(|(_, layer)| layer.copper.iter())
            .filter(|c| c.routed && !c.replaceable)
            .map(|c| c.object_id.as_str())
            .collect();
        for (_, layer) in &mut self.layers {
            for item in layer.copper.iter_mut() {
                item.replaceable = item.routed
                    && !item.net.is_empty()
                    && self.targets.contains(&item.net)
                    && !frozen.contains(item.object_id.as_str());
            }
        }
    }
    pub(crate) fn relaxed(&self) -> Self {
        let mut world = self.clone();
        world.present_factor = Some(0.);
        world.congestion = None;
        world.window = None;
        world
    }
    pub fn clearance_bound(&self) -> f64 {
        self.clearance_bound
    }

    pub fn set_window(&mut self, window: Option<Bounds>) {
        self.window = window;
    }

    pub fn clearance(&self, net: &str) -> f64 {
        self.classes
            .get(net)
            .copied()
            .unwrap_or(self.default_clearance)
            .max(self.rules.native_track)
    }

    /// All filled regions intersecting a swept segment, including mid-span hits.
    pub fn zones(&self, net: &str, layer: i64, a: Pt, b: Pt, radius: f64) -> Vec<usize> {
        let Some((_, layer)) = self.layers.iter().find(|(l, _)| *l == layer) else {
            return vec![];
        };
        let area = envelope(Bounds::around(a, b, radius));
        let mut ids: Vec<_> = layer
            .copper
            .locate_in_envelope_intersecting(&area)
            .filter_map(|item| match &item.shape {
                Shape::Area(poly) if item.net == net && poly.touches(a, b, radius) => item.zone,
                _ => None,
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    /// Point lookup for legacy search heuristics. Connectivity uses full geometry.
    pub fn zone(&self, net: &str, layer: i64, p: Pt) -> Option<usize> {
        self.zones(net, layer, p, p, 0.).into_iter().next()
    }
    pub(crate) fn local_copper(
        &self,
        layer: i64,
        area: Bounds,
    ) -> Vec<(&str, &str, &Shape, f64, f64, bool)> {
        let Some((_, plane)) = self.layers.iter().find(|(l, _)| *l == layer) else {
            return Vec::new();
        };
        plane
            .copper
            .locate_in_envelope_intersecting(&envelope(area))
            .map(|c| {
                (
                    c.object_id.as_str(),
                    c.net.as_str(),
                    &c.shape,
                    c.radius,
                    c.clearance,
                    c.routed,
                )
            })
            .collect()
    }
    /// Weighted supports for a single-layer wire or a through via. These
    /// approximate the feasible set. Full policy checks still gate every site.
    pub(crate) fn density_supports(
        &self,
        name: &str,
        layer: i64,
        area: Bounds,
        radius: f64,
        bore: Option<f64>,
        mut add: impl FnMut(Pt, Pt, f64),
    ) {
        let rules = &self.rules;
        let mut own = self.clearance(name);
        if bore.is_some() {
            own = own.max(rules.native_contact);
        }
        let query = envelope(area);
        for (l, plane) in &self.layers {
            if bore.is_none() && *l != layer {
                continue;
            }
            for c in plane.copper.locate_in_envelope_intersecting(&query) {
                let same = name == c.net && !name.is_empty();
                if same && (bore.is_none() || c.smd.is_none()) {
                    continue;
                }
                let mut margin = radius + if same { 0. } else { own.max(c.clearance) };
                if let Some(d) = bore {
                    if !same {
                        margin = margin.max(d + rules.hole_copper)
                    }
                    if let Some(smd) = c.smd {
                        if let (Some(a), Some(b)) = (smd.expansion, plane.mask) {
                            if rules.mask_bridge > 0. {
                                margin = margin.max(radius + a + b + rules.mask_bridge)
                            }
                        }
                    }
                }
                match &c.shape {
                    Shape::Segment(a, b) => add(*a, *b, margin + c.radius),
                    Shape::Area(poly) => {
                        for &(a, b) in &poly.edges {
                            add(a, b, margin + c.radius)
                        }
                    }
                }
            }
            let excluded = if bore.is_some() {
                &plane.via_exclusions
            } else {
                &plane.track_exclusions
            };
            for poly in excluded {
                for &(a, b) in &poly.edges {
                    add(a, b, radius)
                }
            }
        }
        for hole in self.drills.0.locate_in_envelope_intersecting(&query) {
            let same = name == hole.net && !name.is_empty();
            let mut margin = radius + rules.hole_copper;
            if let Some(d) = bore {
                let mut gap = if same { rules.same } else { rules.diff };
                if hole.plated {
                    gap = gap.max(rules.plated)
                }
                margin = if same && hole.plated {
                    d + gap
                } else {
                    margin.max(d + gap)
                };
            } else if same && hole.plated || !hole.physical_drill_span.contains(&layer) {
                continue;
            }
            match &hole.shape {
                DrillShape::Circle(p, r) => add(*p, *p, margin + r),
                DrillShape::Slot(a, b, r) => add(*a, *b, margin + r),
                DrillShape::Profile(poly) => {
                    for &(a, b) in &poly.edges {
                        add(a, b, margin)
                    }
                }
            }
        }
    }
    fn insert(
        &mut self,
        (object_id, kind, mutable): (&str, Primitive, bool),
        net: &str,
        layers: &[i64],
        shape: Shape,
        radius: f64,
        zone: Option<usize>,
        smd: Option<Smd>,
    ) {
        // Index the physical floor on both lands and pads, so even a neck
        // with reduced class clearance cannot slip under the native SAFE rule.
        let routed = matches!(kind, Primitive::Track | Primitive::Via);
        let floor = match kind {
            Primitive::Track => self.rules.native_track,
            Primitive::Via | Primitive::Pad => self.rules.native_contact,
            Primitive::Zone => 0.,
        };
        let clearance = self
            .certified_necks
            .get(object_id)
            .copied()
            .filter(|_| matches!(kind, Primitive::Track))
            .unwrap_or_else(|| self.clearance(net))
            .max(floor);
        let margin = clearance.max(smd.and_then(|pad| pad.expansion).unwrap_or_default());
        let bounds = match &shape {
            Shape::Segment(a, b) => Bounds::around(*a, *b, radius + margin),
            Shape::Area(poly) => Bounds::around(poly.bounds.0, poly.bounds.1, radius + margin),
        };
        let item = Copper {
            object_id: object_id.to_owned(),
            routed,
            replaceable: mutable && !net.is_empty() && self.targets.contains(net),
            envelope: envelope(bounds),
            shape,
            radius,
            net: net.into(),
            clearance,
            zone,
            smd,
        };
        for (id, layer) in &mut self.layers {
            if layers.contains(id) {
                layer.copper.insert(item.clone());
            }
        }
    }
    pub fn add_track(&mut self, t: &Value) {
        self.record_demand(t, false);
        for edge in track_points(t).windows(2) {
            self.insert(
                (
                    label(&t["id"]),
                    Primitive::Track,
                    !crate::protocol::preserved(t),
                ),
                label(&t["net"]),
                &[t["layer_id"].as_i64().unwrap_or(1)],
                Shape::Segment(edge[0], edge[1]),
                crate::geometry::swept_width(t) * 0.5,
                None,
                None,
            );
        }
    }
    pub fn add_via(&mut self, v: &Value) {
        self.record_demand(v, true);
        let p = (num(&v["x_mm"]), num(&v["y_mm"]));
        let unknown = v["span_kind"] == "unknown_span";
        let layers: Vec<_> = self
            .layers
            .iter()
            .map(|(n, _)| *n)
            .filter(|&l| unknown || via_land(v, l))
            .collect();
        let mut span = ids(&v["physical_drill_span"]);
        if span.is_empty() {
            span = ids(&v["layer_ids"]);
        }
        if unknown || span.is_empty() || span.contains(&12) {
            span = self.layers.iter().map(|(n, _)| *n).collect();
        }
        let r = num(&v["drill_mm"]) * 0.5;
        if r > 0. {
            self.drills.0.insert(DrillItem {
                shape: DrillShape::Circle(p, r),
                antipad_land: num(&v["diameter_mm"]) * 0.5,
                physical_drill_span: span,
                net: label(&v["net"]).to_owned(),
                plated: v["plated"] != false && v["feature_role"] != "mounting_hole",
                approved_structure_id: label(&v["approved_structure_id"]).to_owned(),
                obj_id: label(&v["id"]).to_owned(),
            })
        }
        self.insert(
            (
                label(&v["id"]),
                Primitive::Via,
                !crate::protocol::preserved(v),
            ),
            if unknown { "" } else { label(&v["net"]) },
            &layers,
            Shape::Segment(p, p),
            num(&v["diameter_mm"]) * 0.5,
            None,
            None,
        );
    }

    fn in_board_ex(&self, a: Pt, b: Pt, r: f64, window_margin: f64, check_window: bool) -> bool {
        (!check_window
            || !self
                .window
                .is_some_and(|bounds| !bounds.covers(Bounds::around(a, b, window_margin))))
            && (self.outlines.is_empty() || self.outlines.iter().any(|poly| poly.covers(a, b, r)))
            && !self.cutouts.iter().any(|poly| poly.touches(a, b, r + EPS))
    }
    pub fn bind<'a>(&self, net: &'a str) -> Net<'a> {
        Net {
            name: net,
            selector: self.selectors.get(net).copied().unwrap_or(0),
            clearance: self.clearance(net),
        }
    }

    pub(crate) fn pour_drills(&self, layer: i64, net: &str) -> Vec<(DrillShape, f64)> {
        self.drills
            .0
            .iter()
            .filter(|d| d.physical_drill_span.contains(&layer) && (!d.plated || d.net != net))
            .map(|d| {
                (
                    d.shape.clone(),
                    if d.antipad_land > 0. {
                        d.antipad_land + self.clearance(&d.net).max(self.clearance(net))
                    } else {
                        0.
                    },
                )
            })
            .collect()
    }
    pub(crate) fn allows_drill_through(&self, name: &str, id: i64) -> bool {
        let net = self.bind(name);
        self.layers
            .iter()
            .find(|(l, _)| *l == id)
            .is_some_and(|(_, layer)| {
                layer
                    .policies
                    .iter()
                    .rev()
                    .find(|op| op.area.is_none() && op.matches(net.selector))
                    .is_none_or(|op| op.drill.permits())
            })
    }
    pub fn route_layer(&self, name: &str, id: i64) -> bool {
        let net = self.bind(name);
        self.layers
            .iter()
            .find(|(l, _)| *l == id)
            .is_some_and(|(_, layer)| {
                if let Some(plane) = &layer.legacy_plane {
                    return plane == name;
                }
                layer
                    .policies
                    .iter()
                    .rev()
                    .find(|op| op.matches(net.selector))
                    .is_none_or(|op| op.area.is_some() || op.track.permits())
            })
    }

    pub fn cost(&self, net: Net, id: i64, a: Pt, b: Pt, width: f64) -> f64 {
        match self
            .layers
            .iter()
            .find(|(l, _)| *l == id)
            .map(|(_, layer)| {
                layer.permission(net, a, b, width * 0.5, |op| op.track_cost(net.selector))
            }) {
            Some(Permission::Avoid(mult)) => mult,
            _ => 1.,
        }
    }

    #[cfg(test)]
    pub fn track(&self, net: &str, l: i64, a: Pt, b: Pt, width: f64) -> bool {
        self.validate_track(self.bind(net), l, a, b, width)
    }
    pub fn validate_track(&self, net: Net, l: i64, a: Pt, b: Pt, width: f64) -> bool {
        let mut count = 0;
        self.validate_track_ex(
            net,
            l,
            a,
            b,
            width,
            true,
            self.present_factor.map(|_| &mut count),
        )
    }
    pub(crate) fn validate_track_with_clearance(
        &self,
        net: Net,
        l: i64,
        a: Pt,
        b: Pt,
        width: f64,
        clearance: f64,
    ) -> bool {
        let clearance = clearance.max(self.rules.native_track);
        self.validate_track(Net { clearance, ..net }, l, a, b, width)
    }
    pub fn validate_track_global(&self, net: Net, l: i64, a: Pt, b: Pt, width: f64) -> bool {
        let mut count = 0;
        self.validate_track_ex(
            net,
            l,
            a,
            b,
            width,
            false,
            self.present_factor.map(|_| &mut count),
        )
    }
    pub fn validate_track_negotiable(
        &self,
        net: Net,
        l: i64,
        a: Pt,
        b: Pt,
        width: f64,
    ) -> (bool, usize, f64) {
        let mut count = 0;
        let legal = self.validate_track_ex(net, l, a, b, width, true, Some(&mut count));
        (legal, count, count as f64)
    }
    fn validate_track_ex(
        &self,
        net: Net,
        l: i64,
        a: Pt,
        b: Pt,
        width: f64,
        check_window: bool,
        overlaps: Option<&mut usize>,
    ) -> bool {
        let r = width * 0.5;
        // Tracks may terminate on the cut. Physical edges still constrain
        // the entire swept capsule, even when coincident with that cut.
        self.in_board_ex(a, b, r + self.rules.copper_edge, 0., check_window)
            && self
                .layers
                .iter()
                .find(|(id, _)| *id == l)
                .is_some_and(|(_, layer)| layer.clear(net, a, b, r, None, overlaps))
            && self
                .drills
                .conflict(net.name, a, b, r, Probe::Trace(l), &self.rules)
                .is_none()
    }
    /// Existing tests exercise a normal through via. Production callers always
    /// pass the actual drill (including paired lanes and net-class overrides).
    #[cfg(test)]
    fn via(&self, net: &str, p: Pt, diameter: f64) -> bool {
        self.validate_via(self.bind(net), p, diameter, 0.3)
    }
    pub fn validate_via(&self, net: Net, p: Pt, diameter: f64, drill: f64) -> bool {
        let mut count = 0;
        self.validate_via_ex(
            net,
            p,
            diameter,
            drill,
            true,
            self.present_factor.map(|_| &mut count),
        )
    }
    pub fn validate_via_global(&self, net: Net, p: Pt, diameter: f64, drill: f64) -> bool {
        let mut count = 0;
        self.validate_via_ex(
            net,
            p,
            diameter,
            drill,
            false,
            self.present_factor.map(|_| &mut count),
        )
    }
    pub fn validate_via_negotiable(
        &self,
        net: Net,
        p: Pt,
        diameter: f64,
        drill: f64,
    ) -> (bool, usize, f64) {
        let mut count = 0;
        let legal = self.validate_via_ex(net, p, diameter, drill, true, Some(&mut count));
        (legal, count, count as f64)
    }
    fn validate_via_ex(
        &self,
        net: Net,
        p: Pt,
        diameter: f64,
        drill: f64,
        check_window: bool,
        mut overlaps: Option<&mut usize>,
    ) -> bool {
        let (r, d) = (diameter * 0.5, drill * 0.5);
        let rules = &self.rules;
        // The via can also be the new object, swept against an indexed track.
        let net = Net {
            clearance: net.clearance.max(rules.native_contact),
            ..net
        };
        let margin = (r + rules.copper_edge).max(d + rules.drill_edge);
        rules.expressible(diameter, drill)
            && self.in_board_ex(p, p, margin, margin, check_window)
            && self
                .drills
                .conflict(
                    net.name,
                    p,
                    p,
                    d,
                    Probe::Through {
                        land: r,
                        structure: "",
                    },
                    rules,
                )
                .is_none()
            && !self.layers.is_empty()
            && self.layers.iter().all(|(_, layer)| {
                layer.clear(
                    net,
                    p,
                    p,
                    r,
                    Some((d, layer.mask, rules)),
                    overlaps.as_deref_mut(),
                )
            })
    }

    pub fn hole_copper(&self) -> f64 {
        self.rules.hole_copper
    }
    pub(crate) fn pricing_bounds(&self) -> Option<Bounds> {
        self.window.or_else(|| {
            self.outlines.iter().map(|p| p.bounds).reduce(
                |Bounds((x, y), (u, v)), Bounds((a, b), (c, d))| {
                    Bounds((x.min(a), y.min(b)), (u.max(c), v.max(d)))
                },
            )
        })
    }
    pub(crate) fn window(&self) -> Option<Bounds> {
        self.window
    }

    /// Self-interaction check for a proposed path, before any part is committed.
    pub fn separated(&self, a: Pt, b: Pt, drill: f64, same: bool) -> bool {
        let gap = if same {
            self.rules.same
        } else {
            self.rules.diff
        };
        segment_distance(a, a, b, b) + 1e-12 >= drill + gap.max(self.rules.plated)
    }

    pub fn generated(&self, item: &mut Value, via: bool) {
        item["ownership"] = "router_generated".into();
        item["mutation_policy"] = "replaceable".into();
        item["feature_role"] = if via { "routing_via" } else { "routing_track" }.into();
        if via {
            let span: Vec<_> = self.layers.iter().map(|(id, _)| *id).collect();
            item["physical_drill_span"] = serde_json::json!(span);
            item["conductive_span"] = serde_json::json!(span);
            item["top_solder_expansion_mm"] = self.rules.mask[0].into();
            item["bottom_solder_expansion_mm"] = self.rules.mask[1].into();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::pads;
    use serde_json::json;

    #[test]
    fn negotiated_copper_keeps_base_locked_non_targets_and_bores_hard() {
        let mut w = World::new(&json!({"board":{"active_copper_layers":[1]}}));
        let track = |net: &str, x: f64, locked: bool| {
            json!({
            "net":net,"layer_id":1,"start_x_mm":x,"start_y_mm":0.,
            "end_x_mm":x,"end_y_mm":2.,"width_mm":0.2,"locked":locked})
        };
        w.add_track(&track("b", 0., false));
        w.begin_negotiation(&["b".into()].into());
        w.add_track(&track("b", 2., true));
        w.add_track(&track("c", 4., false));
        w.add_track(&track("b", 6., false));
        let n = w.bind("a");
        let test = |x| w.validate_track_negotiable(n, 1, (x, 0.), (x, 1.), 0.2);
        for x in [0., 2., 4.] {
            assert!(!test(x).0);
        }
        assert_eq!(test(6.), (true, 1, 1.));
        assert!(!w.track("a", 1, (6., 0.), (6., 1.), 0.2));
        assert!(w.relaxed().track("a", 1, (6., 0.), (6., 1.), 0.2));
        assert!(!w.validate_via_negotiable(n, (6., 1.), 0.6, 0.3).0);
        w.add_via(&json!({"net":"b","layer_ids":[1],"x_mm":8.,"y_mm":1.,
            "diameter_mm":0.6,"drill_mm":0.3}));
        assert!(!w.relaxed().track("a", 1, (8., 0.), (8., 1.), 0.2));
    }
    #[test]
    fn preferred_nets_only_change_cost() {
        for (gate, expected) in [("allow", 1.15), ("prefer_avoid", 3.0)] {
            let w = World::new(&json!({"board":{"active_copper_layers":[9]},
                "contract":{"layer_policies":[{"layer_id":9,"route_track":gate,
                "preferred_nets":["favored"],"overflow_cost_multiplier":3.}]}}));
            for (n, cost) in [("favored", 1.), ("other", expected)] {
                assert!(w.track(n, 9, (1., 1.), (2., 1.), 0.2));
                assert_eq!(w.cost(w.bind(n), 9, (1., 1.), (2., 1.), 0.2), cost);
            }
        }
    }

    #[test]
    fn arc_and_filled_zones() {
        let mut world = World::new(&json!({"board":{"geometry_regions":[
            {"kind":"copper_zone","net":"gnd","layer_ids":[2],"outer_ring_mm":[[1,1],[4,1],[4,4],[1,4]]},
            {"kind":"copper_zone","net":"gnd","layer_ids":[1],"is_filled":false,
             "outer_ring_mm":[[1,1],[4,1],[4,4],[1,4]]}
        ]}}));
        assert_eq!(world.zone("gnd", 2, (2., 2.)), Some(0));
        assert_eq!(world.zone("gnd", 1, (2., 2.)), None);
        assert!(!world.via("signal", (2., 2.), 0.6));
        assert!(world.via("gnd", (2., 2.), 0.6));
        world.add_track(&json!({"net":"a","layer_id":1,"arc_angle_deg":180,
            "start_x_mm":1,"start_y_mm":2,"end_x_mm":3,"end_y_mm":2,"width_mm":0.2}));
        assert!(!world.track("b", 1, (2., 0.8), (2., 1.2), 0.2));
        assert!(world.track("b", 1, (2., 1.8), (2., 2.2), 0.2));
    }

    #[test]
    fn broad_phase_covers_combined_mask_expansion_and_bridge() {
        let request = json!({
            "board":{"components":[{"id":"socket","pads":[{
                "net":"supply","width_mm":1.,"height_mm":1.,
                "solder_mask_expansion_mm":0.25
            }]}]},
            "resolved_rules":{"top_solder_expansion_mm":0.2,"min_solder_mask_bridge_mm":0.1}
        });
        let world = World::new(&request);
        assert!(world.clearance_bound() >= 0.55);
        assert!(!world.via("supply", (1.34, 0.), 0.6));
        assert!(world.via("supply", (1.36, 0.), 0.6));
    }

    #[test]
    fn native_safe_is_order_independent_and_survives_neck_clearance() {
        let mut w = World::new(&json!({
            "board":{"default_clearance_mm":0.08,"components":[{"id":"device","pads":[
                {"net":"land","width_mm":0.3,"height_mm":0.3,"layer_id":1}
            ]}]},
            "resolved_rules":{"native_contact_mm":0.15200122,"native_track_mm":0.102}
        }));
        let n = w.bind("signal");
        assert!(w.clearance_bound() >= 0.15200122);
        assert!(!w.validate_track_with_clearance(n, 1, (0.5, -1.), (0.5, 1.), 0.4, 0.05));
        assert!(w.track("signal", 1, (0.503, -1.), (0.503, 1.), 0.4));
        assert!(w.track("land", 1, (0., -1.), (0., 1.), 0.4));
        w.add_track(&json!({"net":"trace","layer_id":1,"width_mm":0.4,
            "start_x_mm":2,"start_y_mm":-1,"end_x_mm":2,"end_y_mm":1}));
        assert!(!w.via("signal", (2.651, 0.), 0.6));
        assert!(w.via("signal", (2.653, 0.), 0.6));
        assert!(!w.validate_track_with_clearance(n, 1, (2.401, -1.), (2.401, 1.), 0.2, 0.05));
        assert!(w.track("signal", 1, (2.403, -1.), (2.403, 1.), 0.2));
        w.add_via(&json!({"net":"trace","x_mm":4,"y_mm":0,"diameter_mm":0.6}));
        assert!(!w.track("signal", 1, (4.651, -1.), (4.651, 1.), 0.4));
        assert!(w.track("signal", 1, (4.653, -1.), (4.653, 1.), 0.4));
    }

    #[test]
    fn native_edge_applies_to_full_trace_and_via_land() {
        let w = World::new(&json!({
            "board":{"geometry_regions":[{"kind":"board_outline",
                "outer_ring_mm":[[0,0],[5,0],[5,5],[0,5]]}]},
            "resolved_rules":{"native_edge_mm":0.29972,"copper_to_edge_mm":0.254}
        }));
        assert!(!w.track("signal", 1, (1., 0.39), (3., 0.39), 0.2));
        assert!(w.track("signal", 1, (1., 0.4), (3., 0.4), 0.2));
        assert!(!w.via("signal", (1., 0.59), 0.6));
        assert!(w.via("signal", (1., 0.6), 0.6));
    }

    #[test]
    fn class_clearance_on_indexed_tracks_and_vias() {
        let mut world = World::new(&json!({"board":{"active_copper_layers":[1,15,16,2]},
            "contract":{"net_classes":[{"nets":["power"],"clearance_mm":0.4}]}}));
        world.add_track(&json!({"net":"power","layer_id":1,
            "start_x_mm":1,"start_y_mm":1,"end_x_mm":5,"end_y_mm":1,"width_mm":0.2}));
        assert!(!world.track("signal", 1, (2., 1.59), (4., 1.59), 0.2));
        assert!(world.track("signal", 1, (2., 1.6), (4., 1.6), 0.2));
        assert!(world.track("signal", 2, (2., 1.), (4., 1.), 0.2));
        assert!(world.track("power", 1, (2., 0.), (2., 2.), 0.2));
        assert!(!world.via("signal", (3., 1.79), 0.6));
        world.add_via(
            &json!({"net":"signal","x_mm":6,"y_mm":6,"diameter_mm":0.6,"unused_inner_layers":[15]}),
        );
        assert!(!world.via("power", (6.99, 6.), 0.6));
        assert!(!world.track("power", 16, (6., 5.), (6., 7.), 0.2));
        assert!(world.track("power", 15, (6., 5.), (6., 7.), 0.2));
    }

    #[test]
    fn multilayer_mechanical_exclusion_rejects_swept_tracks_and_via_lands() {
        let world = World::new(&json!({"board":{"active_copper_layers":[1,15,16,2],
        "geometry_regions":[{"kind":"keepout","layer_ids":[12],
        "prohibit_types":["TRACK","VIA","POUR"],"feature_role":"mechanical_obstacle",
        "outer_ring_mm":[[1,1],[3,1],[3,3],[1,3],[1,1]]}]}}));
        let net = world.bind("signal");
        for layer in [1, 15, 16, 2] {
            assert!(!world.validate_track(net, layer, (0., 3.09), (4., 3.09), 0.2));
            assert!(world.validate_track(net, layer, (0., 3.2), (4., 3.2), 0.2));
        }
        assert!(!world.validate_via(net, (2., 2.), 0.6, 0.3));
        assert!(!world.validate_via(net, (2., 3.25), 0.6, 0.3));
        assert!(world.validate_via(net, (2., 3.4), 0.6, 0.3));
    }

    #[test]
    fn keepouts_apply_per_primitive() {
        for (flags, track_ok, via_ok) in [
            (json!(["COPPER"]), true, true),
            (json!(["TRACK"]), false, true),
            (json!(["VIA"]), true, false),
            (json!(["TRACK", "VIA"]), false, false),
            (json!([]), false, false),
        ] {
            let world = World::new(&json!({"board":{"geometry_regions":[{
                "kind":"keepout","prohibit_types":flags,
                "outer_ring_mm":[[1,1],[5,1],[5,5],[1,5]]
            }]}}));
            let net = world.bind("signal");
            let track = world.validate_track(net, 1, (2., 3.), (4., 3.), 0.2);
            let via = world.validate_via(net, (3., 3.), 0.6, 0.3);
            assert_eq!((track, via), (track_ok, via_ok), "{flags}");
        }
    }

    #[test]
    fn concave_outline_holes_and_layer_specific_keepouts() {
        let world = World::new(&json!({"board":{"geometry_regions":[
            {"kind":"board_outline","outer_ring_mm":[[0,0],[10,0],[10,10],[6,10],[6,6],[4,6],[4,10],[0,10]],
                "holes_mm":[[[2,2],[3,2],[3,3],[2,3]]]},
            {"kind":"keepout","layer_ids":[1],"prohibit_types":["track"],"outer_ring_mm":[[4,1],[6,1],[6,4],[4,4]]},
            {"kind":"cutout","outer_ring_mm":[[7,1],[9,1],[9,3],[7,3]]}
        ]}}));
        assert!(!world.track("n", 1, (2., 8.), (8., 8.), 0.2));
        assert!(!world.track("n", 1, (1., 2.5), (3.5, 2.5), 0.2));
        assert!(!world.track("n", 1, (3.5, 3.), (6.5, 3.), 0.2));
        assert!(world.track("n", 2, (3.5, 3.), (6.5, 3.), 0.2));
        assert!(world.via("n", (5., 3.), 0.6));
        assert!(!world.via("n", (7.3, 3.2), 0.6));
        assert!(!world.via("n", (0.29, 4.), 0.6));
    }

    #[test]
    fn pad_offsets_precede_mirroring_and_rotation() {
        let request = json!({
            "board":{"active_copper_layers":[1,15,16,2],"components":[{"id":"U","layer":"TOP","pads":[
                {"net":"x","rel_x_mm":1,"copper_offset_x_mm":0.2,"rel_y_mm":2,
                 "angle_deg":90,"width_mm":2,"height_mm":0.5,"layer_id":1},
                {"net":"y","width_mm":0.4,"height_mm":0.4,"is_through_hole":true,"unused_inner_layers":[16]}
            ]}]},
            "placement":{"poses":[{"comp_id":"U","layer":"BOTTOM","angle_deg":90,"x_mm":10,"y_mm":9}]}
        });
        let pins = pads(&request);
        assert!((pins[0].p.0 - 8.).abs() < 1e-8 && (pins[0].p.1 - 7.8).abs() < 1e-8);
        assert_eq!(pins[0].layers, [2]);
        assert_eq!(pins[1].layers, [1, 15, 2]);
        let world = World::new(&request);
        assert!(world.track("n", 1, (8., 7.8), (9., 7.8), 0.2));
        assert!(!world.track("n", 2, (9.2, 7.8), (9.5, 7.8), 0.2));
        assert!(world.track("n", 2, (8., 8.4), (8., 9.), 0.2));
        assert!(!world.via("n", (9.4, 7.8), 0.6));
    }

    #[test]
    fn f01_f02_same_net_drill_rules_and_qualified_stacks() {
        let mut w = World::new(&json!({"resolved_rules":{"same_net_drill_clearance_mm":0.1,
            "approved_via_structures":["stack"]}}));
        w.add_via(&json!({"id":"base","net":"power","drill_mm":0.3,"diameter_mm":0.6,"approved_structure_id":"stack"}));
        assert!(w.via("power", (0.4, 0.), 0.6));
        assert!(!w.via("power", (0.39, 0.), 0.6));
        w.rules.same = 0.;
        assert!(w.via("power", (0.39, 0.), 0.6));
        assert!(!w.via("power", (0.29, 0.), 0.6));
        let probe = |structure| {
            w.drills.conflict(
                "power",
                (0., 0.),
                (0., 0.),
                0.15,
                Probe::Through {
                    land: 0.3,
                    structure,
                },
                &w.rules,
            )
        };
        assert_eq!(probe("stack"), None);
        assert_eq!(probe("other"), Some("base"));
        assert!(!w.via("power", (0., 0.), 0.6));
    }

    #[test]
    fn unauthorized_bore_needs_positive_margin_even_for_same_net() {
        let w = World::new(&json!({"board":{"components":[{"x_mm":1.,"pads":[
            {"net":"n","layer_id":1,"width_mm":0.4,"height_mm":0.4}]}]}}));
        for x in [0.65, 0.649, 1.35, 1.351] {
            assert!(!w.validate_via(w.bind("n"), (x, 0.), 0.6, 0.3));
        }
        assert!(w.validate_via(w.bind("n"), (0.648, 0.), 0.6, 0.3));
    }

    #[test]
    fn f03_f20_annulus_overlap_vs_mask_and_drill() {
        let mut req = json!({"board":{"components":[{"pads":[{"net":"n","width_mm":1,"height_mm":1,
            "solder_mask_expansion_mm":0.02}]}]},"resolved_rules":{"min_solder_mask_bridge_mm":0.1}});
        let w = World::new(&req);
        assert!(w.via("n", (0.7, 0.), 0.6));
        assert!(!w.via("n", (0.6, 0.), 0.6));
        assert!(!w.via("n", (0., 0.), 0.6));
        req["resolved_rules"]["top_solder_expansion_mm"] = json!(0.);
        assert!(!World::new(&req).via("n", (0.7, 0.), 0.6));
        req["board"]["components"][0]["pads"][0]["allow_via_in_pad"] = json!(true);
        assert!(World::new(&req).via("n", (0., 0.), 0.6));
        req["resolved_rules"]["via_in_pad_policy"] = json!("allow");
        req["board"]["components"][0]["pads"][0]["allow_via_in_pad"] = json!(false);
        assert!(!World::new(&req).via("n", (0., 0.), 0.6));
        req["board"]["components"][0]["pads"][0]["allow_via_in_pad"] = json!(true);
        req["resolved_rules"]["via_in_pad_policy"] = json!("forbid");
        assert!(!World::new(&req).via("n", (0., 0.), 0.6));
    }

    #[test]
    fn f04_slot_end_caps_survive_mirror_and_rotation() {
        // Four native profiles in mil. Omit the middle land to isolate the bore.
        let mil = 0.0254;
        for (length, dx, dy) in [
            (55.118, 0.001, -0.003),
            (55.118, -0.003, -0.003),
            (66.929, -0.003, -0.006),
            (66.929, 0.001, -0.006),
        ] {
            for bottom in [false, true] {
                let side = if bottom { "BOTTOM" } else { "TOP" };
                let req = json!({"board":{"active_copper_layers":[1,7,2],"components":[{"id":"socket",
                    "pads":[{"net":"shell","shape":"OVAL","width_mm":1,"height_mm":2,"unused_inner_layers":[7],
                    "hole_shape":"SLOT","hole_width_mm":length*mil,"hole_height_mm":23.622*mil,
                    "hole_offset_x_mm":dx*mil,"hole_offset_y_mm":dy*mil,"hole_angle_deg":90}]}]},
                    "placement":{"poses":[{"comp_id":"socket","layer":side,"angle_deg":90}]}});
                let w = World::new(&req);
                let DrillShape::Slot(a, b, r) = w.drills.0.iter().next().unwrap().shape else {
                    panic!("missing slot")
                };
                let center = (-dx * mil, if bottom { dy * mil } else { -dy * mil });
                assert!(((a.0 + b.0) * 0.5 - center.0).abs() < 1e-12);
                assert!((a.1 - center.1).abs() < 1e-12 && (b.1 - center.1).abs() < 1e-12);
                assert!((a.0 - b.0 + 2. * r - length * mil).abs() < 1e-12);
                for sign in [-1., 1.] {
                    let x = center.0 + sign * (length * mil * 0.5 - 0.03);
                    assert!(!w.track("trace", 7, (x, -1.), (x, 1.), 0.04));
                    assert!(!w.via("shell", (x, 0.), 0.6));
                    assert!(w.track("trace", 7, (-1., x), (1., x), 0.04));
                }
            }
        }
    }

    #[test]
    fn f05_operation_scopes_and_writeback_spans() {
        let mut req = json!({"board":{"active_copper_layers":[1,8,2],
            "layer_operation_policies":[{"layer_id":8,"route_track":"forbid"},
            {"layer_id":2,"route_track":"prefer_avoid","overflow_cost_multiplier":3}]},
            "contract":{"layer_policies":[{"layer_id":1,"net_filter":["x"],
                "region_bbox":{"min_x_mm":1,"max_x_mm":3,"min_y_mm":1,"max_y_mm":3},
                "drill_through":"forbid","route_track":"forbid"}]}});
        let w = World::new(&req);
        assert!(!w.route_layer("n", 8));
        assert!(w.via("n", (2., 2.), 0.6));
        assert!(!w.via("x", (2., 2.), 0.6));
        assert!(!w.track("x", 1, (0., 2.), (4., 2.), 0.2));
        assert!(w.track("x", 1, (0., 4.), (4., 4.), 0.2));
        assert_eq!(w.cost(w.bind("x"), 2, (0., 0.), (2., 2.), 0.2), 3.);
        req["board"]["authorized_via_spans"] = json!([[1, 8]]);
        assert!(!World::new(&req).via("n", (2., 2.), 0.6));
    }

    #[test]
    fn f06_only_real_copper_conducts() {
        for (role, state, conducts) in [
            ("pour_intent", "valid", false),
            ("derived_fill", "stale", false),
            ("fixed_copper", "valid", true),
            ("derived_fill", "rebuilt", true),
        ] {
            let w = World::new(
                &json!({"board":{"geometry_regions":[{"kind":"copper_zone","net":"p","locked":true,
                "is_filled":true,"feature_role":role,"fill_validity":state,"outer_ring_mm":[[0,0],[3,0],[3,3],[0,3]]}]}}),
            );
            assert_eq!(w.zone("p", 1, (1., 1.)).is_some(), conducts);
        }
    }

    #[test]
    fn preserved_objects_survive_previous_routing_and_report_timings() {
        let via = json!({"net":"","id":"mount","drill_mm":2.4,"diameter_mm":2.4,"mutation_policy":"preserve"});
        let track = json!({"net":"n","id":"fixed","layer_id":1,"mutation_policy":"preserve","width_mm":0.2,"end_x_mm":2});
        let req = json!({"board":{"vias":[via],"tracks":[track]},"contract":{},"placement":{},"previous_routing":{}});
        let out = crate::route(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(out["result"]["vias"], json!([via]));
        assert_eq!(out["result"]["tracks"], json!([track]));
        for k in [
            "rust_parse_ms",
            "world_build_ms",
            "routing_search_ms",
            "connectivity_ms",
        ] {
            assert!(out["result"]["metrics"][k].as_f64().unwrap() >= 0.);
        }
    }

    #[test]
    fn unused_land_does_not_remove_drill_or_clearance() {
        let mut w = World::new(&json!({"board":{"active_copper_layers":[1,8,2]},
        "resolved_rules":{"hole_to_copper_clearance_mm":0.4,"min_annular_ring_mm":0.1,"via_min_drill_mm":0.2}}));
        w.add_via(&json!({"id":"a","net":"a","diameter_mm":0.6,"drill_mm":0.3,"physical_drill_span":[1,8,2],"unused_inner_layers":[8]}));
        assert!(!w.track("b", 8, (-1., 0.6), (1., 0.6), 0.2));
        assert!(w.track("b", 8, (-1., 0.66), (1., 0.66), 0.2));
        assert!(!w.via("a", (0., 0.), 0.6));
        assert!(!w.validate_via(w.bind("b"), (2., 0.), 0.45, 0.3));
        assert!(!w.validate_via(w.bind("b"), (2., 0.), 0.6, 0.19));
        assert!(w.validate_via(w.bind("b"), (2., 0.), 0.6, 0.3));
    }
}
