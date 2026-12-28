//! Local finish work on a single net and layer. Every change is replayed
//! through the all-board transaction guard before publication.
use crate::{
    cleanup,
    contact::{gap, inset, quality_hard},
    geometry::{segment_distance, track_points, Pad, Pt},
    protocol::{f, s, xy},
    smooth::{distance, shortcuts},
    tighten::Edit,
    transaction::{ImmutableBase, MutationPolicy, ObjectId, ObjectKind},
};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

const EPS: f64 = 1e-4;
const SLIVER: f64 = 0.05;

#[derive(Clone, Copy)]
struct Leg {
    id: Option<ObjectId>,
    free: bool,
    a: Pt,
    b: Pt,
    width: f64,
}
fn delta(a: Pt, b: Pt) -> Pt {
    (a.0 - b.0, a.1 - b.1)
}
fn dot(a: Pt, b: Pt) -> f64 {
    a.0 * b.0 + a.1 * b.1
}
fn cross(a: Pt, b: Pt) -> f64 {
    a.0 * b.1 - a.1 * b.0
}
fn step(a: Pt, dir: Pt, t: f64) -> Pt {
    (a.0 + dir.0 * t, a.1 + dir.1 * t)
}

impl Leg {
    fn span(self, a: Pt, b: Pt) -> Self {
        Self {
            id: None,
            a,
            b,
            ..self
        }
    }
    fn len(self) -> f64 {
        distance(self.a, self.b)
    }
    fn dir(self) -> Pt {
        let v = delta(self.b, self.a);
        (v.0 / self.len(), v.1 / self.len())
    }
    fn dist(self, q: Pt) -> f64 {
        segment_distance(self.a, self.b, q, q)
    }
    fn along(self, q: Pt) -> f64 {
        dot(delta(q, self.a), self.dir())
    }
    fn at(self, t: f64) -> Pt {
        step(self.a, self.dir(), t)
    }
    fn opposite(self, p: Pt) -> Option<Pt> {
        if distance(p, self.a) < EPS {
            Some(self.b)
        } else if distance(p, self.b) < EPS {
            Some(self.a)
        } else {
            None
        }
    }
}

#[derive(Default)]
struct Layer<'a> {
    pads: Vec<&'a Pad>,
    vias: Vec<(Pt, f64)>,
    legs: Vec<Leg>,
}
impl Layer<'_> {
    fn covered(&self, p: Pt) -> bool {
        self.vias.iter().any(|&(v, r)| distance(v, p) <= r)
            || self.pads.iter().any(|pad| gap(pad, p) <= 0.)
    }

    // Require every external intersection of the removed copper to
    // remain connected by centreline, even when a cap would still touch.
    fn replace(&mut self, cut: &[usize], parts: &[Leg], legal: &impl Fn(Leg) -> bool) -> bool {
        if parts.iter().any(|&l| l.len() < EPS || !legal(l)) {
            return false;
        }
        for &i in cut {
            let old = self.legs[i];
            if !old.free {
                return false;
            }
            if self
                .vias
                .iter()
                .map(|&(v, _)| v)
                .chain(self.pads.iter().map(|pad| pad.p).filter(|&p| {
                    self.legs
                        .iter()
                        .filter(|l| l.len() >= EPS && l.dist(p) < EPS)
                        .take(2)
                        .count()
                        == 2
                }))
                .any(|v| old.dist(v) < EPS && !parts.iter().any(|l| l.dist(v) < EPS))
            {
                return false;
            }
            for (j, t) in self.legs.iter().enumerate() {
                if t.len() >= EPS
                    && !cut.contains(&j)
                    && segment_distance(t.a, t.b, old.a, old.b) < EPS
                    && !parts
                        .iter()
                        .any(|l| segment_distance(t.a, t.b, l.a, l.b) < EPS)
                {
                    return false;
                }
            }
        }
        for (k, l) in parts.iter().enumerate() {
            for t in self
                .legs
                .iter()
                .enumerate()
                .filter(|(i, t)| t.len() >= EPS && !cut.contains(i))
                .map(|(_, l)| l)
                .chain(&parts[..k])
            {
                if segment_distance(t.a, t.b, l.a, l.b) >= EPS {
                    continue;
                }
                let cos = dot(l.dir(), t.dir());
                if cos.abs() < 1e-6 {
                    continue;
                }
                if cos.abs() > 1. - 1e-9 {
                    // Overlap or unmerged collinear continuations.
                    if (l.width - t.width).abs() < EPS {
                        return false;
                    }
                    continue;
                }
                // A nonorthogonal crossing between two interiors also
                // creates acute pockets, even without a shared endpoint.
                if l.dist(t.a)
                    .min(l.dist(t.b))
                    .min(t.dist(l.a))
                    .min(t.dist(l.b))
                    >= EPS
                {
                    return false;
                }
                for (a, b) in [(*l, *t), (*t, *l)] {
                    for p in [a.a, a.b] {
                        if b.dist(p) >= EPS {
                            continue;
                        }
                        let v = delta(a.opposite(p).unwrap(), p);
                        if [b.a, b.b].iter().any(|&q| dot(delta(q, p), v) > 1e-8) {
                            return false;
                        }
                    }
                }
            }
        }
        for &i in cut {
            self.legs[i].a = self.legs[i].b;
        }
        self.legs.extend_from_slice(parts);
        true
    }

    // Move a diagonal branch along the trunk to a normal attachment.
    fn square_branches(&mut self, legal: &impl Fn(Leg) -> bool) {
        for i in 0..self.legs.len() {
            let l = self.legs[i];
            if !l.free || l.len() < EPS {
                continue;
            }
            'ends: for p in [l.a, l.b] {
                if self.covered(p) {
                    continue;
                }
                let a = l.opposite(p).unwrap();
                for j in 0..self.legs.len() {
                    let t = self.legs[j];
                    if i == j
                        || t.len() < EPS
                        || t.dist(p) >= EPS
                        || (dot(l.dir(), t.dir()).abs() - std::f64::consts::FRAC_1_SQRT_2).abs()
                            > EPS
                    {
                        continue;
                    }
                    // A short diagonal often joins an already normal run
                    // to the trunk. Extend that run in one piece instead
                    // of adding a collinear stub at the projected point.
                    let u = t.along(a);
                    if l.len() <= l.width && u >= SLIVER && u <= t.len() - SLIVER {
                        for k in 0..self.legs.len() {
                            let run = self.legs[k];
                            let Some(end) = run.opposite(a) else { continue };
                            if k == i
                                || !run.free
                                || run.len() < EPS
                                || (run.width - l.width).abs() > EPS
                                || dot(run.dir(), t.dir()).abs() > EPS
                                || distance(end, t.at(u)) < run.len()
                            {
                                continue;
                            }
                            if self.replace(&[i, k], &[run.span(end, t.at(u))], legal) {
                                break 'ends;
                            }
                            // At a trunk end, the opposite stem may already
                            // land in a pad. Align both stems on the run and
                            // shorten the trunk, preserving the inset contact.
                            let Some(far) = t.opposite(p) else { continue };
                            for m in 0..self.legs.len() {
                                let stem = self.legs[m];
                                let Some(tip) = stem.opposite(p) else {
                                    continue;
                                };
                                if !stem.free
                                    || stem.len() < SLIVER
                                    || (stem.width - run.width).abs() > EPS
                                    || dot(stem.dir(), t.dir()).abs() > EPS
                                    || dot(delta(tip, p), delta(end, p)) >= 0.
                                {
                                    continue;
                                }
                                let landing = run.at(run.along(tip));
                                if self.pads.iter().any(|pad| {
                                    gap(pad, tip) <= 0.
                                        && gap(pad, landing) <= -inset(pad)
                                        && quality_hard(pad, landing, stem.width)
                                }) && self.replace(
                                    &[i, j, k, m],
                                    &[run.span(end, landing), t.span(far, t.at(u))],
                                    legal,
                                ) {
                                    break 'ends;
                                }
                            }
                        }
                    }
                    if t.opposite(p).is_some() {
                        continue;
                    }
                    // A short trunk may have no room for an interior tee.
                    // Use its existing corner if the incident angles allow it.
                    for end in [t.a, t.b] {
                        let offset = dot(delta(end, p), t.dir()) / dot(delta(a, p), t.dir());
                        if offset > 0. && offset < 1. && t.len() < l.width {
                            let bend = step(p, delta(a, p), offset);
                            if distance(bend, end) >= SLIVER
                                && self.replace(&[i], &[l.span(a, bend), l.span(bend, end)], legal)
                            {
                                break 'ends;
                            }
                        }
                    }
                    for d in [l.len(), 2. * l.width, l.width, l.width * 0.5] {
                        if d > l.len() || (d < l.len() && l.len() - d < SLIVER) {
                            continue;
                        }
                        let b = if d == l.len() {
                            a
                        } else {
                            step(p, delta(a, p), d / l.len())
                        };
                        let u = t.along(b);
                        if u < SLIVER || u > t.len() - SLIVER {
                            continue;
                        }
                        let mut parts = vec![l.span(b, t.at(u))];
                        if b != a {
                            parts.push(l.span(a, b))
                        }
                        if self.replace(&[i], &parts, legal) {
                            break 'ends;
                        }
                    }
                }
            }
        }
        self.legs.retain(|l| l.len() >= EPS);
    }

    // Fold an offset terminal extension into the preceding parallel run.
    // Keep both endpoints and try both possible elbow locations.
    fn fold_steps(&mut self, clearance: f64, legal: &impl Fn(Leg) -> bool) {
        'middle: for i in 0..self.legs.len() {
            let m = self.legs[i];
            if !m.free || m.len() < EPS || m.len() >= m.width + clearance {
                continue;
            }
            for j in 0..self.legs.len() {
                let x = self.legs[j];
                let Some(a) = x.opposite(m.a) else { continue };
                if i == j || x.len() < EPS || (x.width - m.width).abs() > EPS {
                    continue;
                }
                for k in 0..self.legs.len() {
                    let y = self.legs[k];
                    let Some(b) = y.opposite(m.b) else { continue };
                    if i == k
                        || j == k
                        || y.len() < EPS
                        || (y.width - m.width).abs() > EPS
                        || dot(delta(m.a, a), delta(b, m.b)) <= 0.
                        || cross(x.dir(), y.dir()).abs() > EPS
                        || dot(delta(m.a, a), m.dir()) <= 0.
                    {
                        continue;
                    }
                    for q in [step(a, delta(m.b, m.a), 1.), step(b, delta(m.a, m.b), 1.)] {
                        if self.replace(&[i, j, k], &[m.span(a, q), m.span(q, b)], legal) {
                            continue 'middle;
                        }
                    }
                }
            }
        }
        self.legs.retain(|l| l.len() >= EPS);
    }

    fn collapse(&mut self, legal: &impl Fn(Leg) -> bool) {
        for i in 0..self.legs.len() {
            let l = self.legs[i];
            if !l.free || !(EPS..SLIVER).contains(&l.len()) {
                continue;
            }
            let neighbors = |p| {
                self.legs
                    .iter()
                    .enumerate()
                    .filter_map(|(j, t)| (i != j && t.len() >= EPS && t.dist(p) < EPS).then_some(j))
                    .collect::<Vec<_>>()
            };
            let (left, right) = (neighbors(l.a), neighbors(l.b));
            match (left.as_slice(), right.as_slice()) {
                ([j], [k]) if j != k => {
                    let (x, y) = (self.legs[*j], self.legs[*k]);
                    let (Some(a), Some(b)) = (x.opposite(l.a), y.opposite(l.b)) else {
                        continue;
                    };
                    let den = cross(x.dir(), y.dir());
                    if den.abs() < EPS {
                        continue;
                    }
                    let q = x.at(cross(delta(y.a, x.a), y.dir()) / den);
                    if distance(q, l.a).max(distance(q, l.b)) > 2. * SLIVER
                        || distance(q, a).min(distance(q, b)) < SLIVER
                    {
                        continue;
                    }
                    if self.replace(&[i, *j, *k], &[x.span(a, q), y.span(q, b)], legal) {
                        continue;
                    }
                    // A direct intersection can form an acute hairpin. Extend
                    // the preceding run normally into the opposite trunk,
                    // keeping the trunk's pad landing intact.
                    for (j, a, trunk) in [(*j, a, y), (*k, b, x)] {
                        let Some((m, run)) =
                            self.legs.iter().copied().enumerate().find(|(m, r)| {
                                *m != j
                                    && r.free
                                    && r.len() >= SLIVER
                                    && r.opposite(a).is_some()
                                    && dot(r.dir(), trunk.dir()).abs() < EPS
                            })
                        else {
                            continue;
                        };
                        let start = run.opposite(a).unwrap();
                        let foot = trunk.at(trunk.along(a));
                        if trunk.dist(foot) < EPS
                            && distance(start, foot) > run.len()
                            && (run.width - l.width).abs() < EPS
                            && self.replace(&[i, j, m], &[run.span(start, foot)], legal)
                        {
                            break;
                        }
                    }
                }
                ([], [j]) | ([j], []) => {
                    let t = self.legs[*j];
                    let (p, q) = if left.is_empty() {
                        (l.a, l.b)
                    } else {
                        (l.b, l.a)
                    };
                    let Some(a) = t.opposite(q) else { continue };
                    if !self.pads.iter().any(|pad| {
                        quality_hard(pad, p, l.width)
                            && gap(pad, q) <= EPS
                            && quality_hard(pad, q, t.width)
                    }) {
                        continue;
                    }
                    self.replace(&[i, *j], &[t.span(a, q)], legal);
                }
                _ => (),
            }
        }
        self.legs.retain(|l| l.len() >= EPS);
    }

    fn center_vias(&mut self, legal: &impl Fn(Leg) -> bool) {
        for k in 0..self.vias.len() {
            let (v, r) = self.vias[k];
            let mut centered = self.legs.iter().any(|l| l.dist(v) <= 1e-3);
            let mut near: Vec<_> = self
                .legs
                .iter()
                .enumerate()
                .filter(|(_, l)| l.free && l.dist(v) > 1e-3 && l.dist(v) < r + l.width * 0.5)
                .map(|(i, l)| (i, l.dist(v)))
                .collect();
            near.sort_by(|a, b| a.1.total_cmp(&b.1));
            'land: for (i, _) in near {
                let l = self.legs[i];
                let p = l.at(l.along(v).clamp(0., l.len()));
                // Once the via has a centred axis, only process additional
                // independent terminals. Ignore incidental nearby passes.
                if centered
                    && (l.opposite(p).is_none()
                        || self.pads.iter().any(|pad| gap(pad, p) <= l.width * 0.5)
                        || self
                            .legs
                            .iter()
                            .enumerate()
                            .any(|(j, t)| i != j && t.len() >= EPS && t.dist(p) < EPS))
                {
                    continue;
                }
                if let Some(a) = l.opposite(p) {
                    // Prefer one continuous orthogonal/diagonal approach.
                    for bend in shortcuts(a, v) {
                        let parts: Vec<_> = [l.span(a, bend), l.span(bend, v)]
                            .into_iter()
                            .filter(|e| e.len() > 1e-9)
                            .collect();
                        if parts.iter().all(|e| e.len() >= SLIVER || parts.len() == 1)
                            && self.replace(&[i], &parts, legal)
                        {
                            centered = true;
                            continue 'land;
                        }
                    }
                }
                // A perpendicular midspan tie or short radial tie preserves
                // the existing branch point when a reroute is obstructed.
                if self.replace(&[], &[l.span(p, v)], legal) {
                    centered = true;
                }
            }
            self.legs.retain(|l| l.len() >= EPS);
        }
    }

    fn pull_pad(&mut self, i: usize, legal: &impl Fn(Leg) -> bool) {
        if !self.legs[i].free {
            return;
        }
        for reverse in [false, true] {
            let l = self.legs[i];
            if l.len() < EPS {
                break;
            }
            let (a, p) = if reverse { (l.b, l.a) } else { (l.a, l.b) };
            if self.vias.iter().any(|&(v, _)| distance(v, p) <= 1e-3)
                || self
                    .legs
                    .iter()
                    .enumerate()
                    .any(|(j, t)| i != j && t.len() >= EPS && t.dist(p) < EPS)
            {
                continue;
            }
            let Some(&pad) = self
                .pads
                .iter()
                .filter(|pad| gap(pad, p) <= l.width * 0.5)
                .min_by(|a, b| gap(a, p).total_cmp(&gap(b, p)))
            else {
                continue;
            };
            let depth = inset(pad);
            if gap(pad, p) <= -depth + 1e-9 {
                continue;
            }
            let dir = l.span(a, p).dir();
            'ray: for turn in [0., 45., -45., 90., -90.] {
                let (sin, cos) = (turn * std::f64::consts::PI / 180.).sin_cos();
                let ray = (dir.0 * cos - dir.1 * sin, dir.1 * cos + dir.0 * sin);
                let projection = dot(delta(pad.p, p), ray);
                let entry = (gap(pad, p) + depth).max(SLIVER);
                for d in [
                    projection,
                    entry,
                    entry * std::f64::consts::SQRT_2,
                    entry * 2.,
                ] {
                    if d <= EPS {
                        continue;
                    }
                    let q = step(p, ray, d);
                    if gap(pad, q) > -depth + 1e-9 || !quality_hard(pad, q, l.width) {
                        continue;
                    }
                    if turn == 0. {
                        let next = l.span(a, q);
                        if self.replace(&[i], &[next], legal) {
                            self.legs.pop();
                            self.legs[i] = if reverse { l.span(q, a) } else { next };
                            break 'ray;
                        }
                    } else if d >= SLIVER && self.replace(&[], &[l.span(p, q)], legal) {
                        break 'ray;
                    }
                }
            }
        }
    }
}

pub(crate) fn repair(base: &mut ImmutableBase, targets: &BTreeSet<String>, deadline: Instant) {
    repair_layer_groups(base, targets, deadline, false);
    repair_layer_groups(base, targets, deadline, true);
    repair_layer_groups(base, targets, deadline, false);
}

fn repair_layer_groups(
    base: &mut ImmutableBase,
    targets: &BTreeSet<String>,
    deadline: Instant,
    landings: bool,
) {
    if Instant::now() >= deadline {
        return;
    }
    let view = base.view();
    let world = view.routing_world();
    let mut groups = BTreeMap::<(&str, i64), Layer>::new();
    for obj in view.visible_objects() {
        let data = &obj.data;
        let net = s(&data["net"]);
        if !targets.contains(net) {
            continue;
        }
        for &layer in &obj.layers {
            let group = groups.entry((net, layer)).or_default();
            match obj.kind {
                ObjectKind::Pad => {
                    if let Some(pad) = &obj.pad {
                        group.pads.push(pad)
                    }
                }
                ObjectKind::Via => group.vias.push((xy(data), f(&data["diameter_mm"]) * 0.5)),
                ObjectKind::Track => {
                    let free = obj.policy == MutationPolicy::Replaceable
                        && data["ownership"] == "router_generated"
                        && f(&data["arc_angle_deg"]) == 0.
                        && view.explicit_users(obj.id).is_empty();
                    for pts in track_points(data).windows(2) {
                        if distance(pts[0], pts[1]) >= EPS {
                            group.legs.push(Leg {
                                id: Some(obj.id),
                                free,
                                a: pts[0],
                                b: pts[1],
                                width: f(&data["width_mm"]),
                            });
                        }
                    }
                }
                _ => (),
            }
        }
    }
    let mut edits = vec![];
    for ((net, layer), mut group) in groups {
        if Instant::now() >= deadline {
            return;
        }
        let bound = world.bind(net);
        let legal = |l: Leg| world.validate_track(bound, layer, l.a, l.b, l.width);
        let track = |l: Leg| {
            json!({"net":net,"layer_id":layer,"width_mm":l.width,
                 "start_x_mm":l.a.0,"start_y_mm":l.a.1,"end_x_mm":l.b.0,"end_y_mm":l.b.1})
        };
        if landings {
            // Keep unrelated terminals independently committable. One
            // constrained branch must not veto every landing on a power rail.
            for i in 0..group.legs.len() {
                let before = group.legs[i];
                let start = group.legs.len();
                group.pull_pad(i, &legal);
                let mut add: Vec<_> = group.legs[start..].iter().copied().map(track).collect();
                let mut cut = vec![];
                if group.legs[i].id.is_none() {
                    cut.extend(before.id);
                    add.push(track(group.legs[i]));
                }
                if !add.is_empty() {
                    edits.push(Edit {
                        cut,
                        add,
                        vias: 0,
                        saved: 0.,
                    });
                }
            }
            continue;
        }
        let mut cut: BTreeSet<_> = group.legs.iter().filter_map(|l| l.id).collect();
        group.collapse(&legal);
        group.fold_steps(world.clearance(net), &legal);
        group.square_branches(&legal);
        group.center_vias(&legal);
        let mut add = vec![];
        for l in group.legs {
            if let Some(id) = l.id {
                cut.remove(&id);
            } else {
                add.push(track(l))
            }
        }
        if !cut.is_empty() || !add.is_empty() {
            edits.push(Edit {
                cut: cut.into_iter().collect(),
                add,
                vias: 0,
                saved: 0.,
            });
        }
    }
    cleanup::apply(base, &edits, deadline);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    fn leg(a: Pt, b: Pt) -> Leg {
        Leg {
            id: None,
            free: true,
            a,
            b,
            width: 0.2,
        }
    }

    #[test]
    fn pull_in_both_caps_and_center_via_through_transaction() {
        let req = json!({"board":{"active_copper_layers":[1,2],"components":[{"id":"c","pads":[
            {"pad_id":"a","net":"n","layer_id":1,"width_mm":0.4,"height_mm":0.4},
            {"pad_id":"b","net":"n","layer_id":2,"width_mm":0.4,"height_mm":0.4,"rel_x_mm":4.}
        ]}]}});
        let tracks = [(1, 0.26, 1.65), (2, 2.34, 3.81)].map(|(layer, x, y)| {
            json!({
            "ownership":"router_generated","net":"n","layer_id":layer,"width_mm":0.2,
            "start_x_mm":x,"start_y_mm":0.,"end_x_mm":y,"end_y_mm":0.})
        });
        let vias = [
            json!({"ownership":"router_generated","net":"n","x_mm":2.,"y_mm":0.,
            "diameter_mm":0.6,"drill_mm":0.3,"layer_ids":[1,2]}),
        ];
        let mut base = ImmutableBase::from_routing(&req, &tracks, &vias);
        repair(
            &mut base,
            &["n".to_string()].into(),
            Instant::now() + Duration::from_secs(2),
        );
        let mut count = 0;
        for o in base.view().visible_objects() {
            if o.kind == ObjectKind::Track {
                count += 1;
                let points = track_points(&o.data);
                assert!(points.contains(&(2., 0.)));
                assert!(points.contains(&(if o.layers[0] == 1 { 0. } else { 4. }, 0.)));
            }
        }
        assert_eq!(count, 2);
    }

    #[test]
    fn via_midspan_tie_respects_clearance() {
        let mut layer = Layer {
            legs: vec![leg((0., 0.), (2., 0.))],
            vias: vec![((1., 0.35), 0.3)],
            ..Layer::default()
        };
        layer.center_vias(&|_| false);
        assert_eq!(layer.legs.len(), 1);
        layer.center_vias(&|_| true);
        assert_eq!(layer.legs.len(), 2);
        assert_eq!(layer.legs[1].a, (1., 0.));
        assert_eq!(layer.legs[1].b, (1., 0.35));
    }
    #[test]
    fn project_short_diagonal_without_a_collinear_stub() {
        let mut layer = Layer::default();
        layer.legs = vec![
            leg((0., -1.), (0., 1.)),
            leg((0., 0.), (0.08, 0.08)),
            leg((0.08, 0.08), (1., 0.08)),
        ];
        layer.square_branches(&|_| true);
        assert_eq!(layer.legs.len(), 2);
        assert!(layer.legs.iter().all(|l| l.dist((0., 0.08)) < EPS));
    }

    #[test]
    fn square_offset_pad_tee_only_when_landing_is_clear() {
        let pads = crate::geometry::pads(&json!({"board":{"components":[{"id":"device","pads":[
            {"pad_id":"a","net":"n","layer_id":1,"width_mm":0.5,"height_mm":0.5,
             "rel_y_mm":-0.5}
        ]}]}}));
        let mut layer = Layer {
            pads: pads.iter().collect(),
            legs: vec![
                leg((0., 0.), (1., 0.)),
                leg((0., 0.), (0.08, 0.08)),
                leg((0.08, 0.08), (0.08, 1.)),
                leg((0., 0.), (0., -0.5)),
            ],
            ..Layer::default()
        };
        layer.square_branches(&|l| l.dist((0.08, -0.5)) > EPS);
        assert_eq!(layer.legs.len(), 4);
        layer.square_branches(&|_| true);
        assert_eq!(layer.legs.len(), 2);
        assert!(layer.legs.iter().all(|l| l.dist((0.08, 0.)) < EPS));
        assert!(layer.legs.iter().any(|l| l.dist((0.08, -0.5)) < EPS));
    }

    #[test]
    fn short_return_to_trunk_becomes_normal_tee() {
        let mut layer = Layer::default();
        layer.legs = vec![
            leg((0., 0.), (1., 0.)),
            leg((1., 0.), (1.3, 0.3)),
            leg((1.3, 0.3), (1.34, 0.3)),
            leg((1.34, 0.3), (1.34, -1.)),
        ];
        layer.collapse(&|_| true);
        assert_eq!(layer.legs.len(), 2);
        assert!(layer.legs.iter().all(|l| l.dist((1.34, 0.)) < EPS));
    }

    #[test]
    fn collapse_jog_but_protect_via_center() {
        let mut layer = Layer {
            legs: vec![
                leg((0., 0.), (1., 0.)),
                leg((1., 0.), (1.02, 0.02)),
                leg((1.02, 0.02), (1.02, 1.)),
            ],
            vias: vec![((1.01, 0.01), 0.3)],
            ..Layer::default()
        };
        layer.collapse(&|_| true);
        assert_eq!(layer.legs.len(), 3);
        layer.vias.clear();
        layer.collapse(&|_| true);
        assert_eq!(layer.legs.len(), 2);
        assert!(layer.legs.iter().all(|l| l.dist((1.02, 0.)) < EPS));
    }
    #[test]
    fn square_exposed_midspan_branch_and_leave_covered_junction() {
        let mut layer = Layer {
            legs: vec![leg((0., 0.), (3., 0.)), leg((1., 0.), (2., 1.))],
            vias: vec![((1., 0.), 0.3)],
            ..Layer::default()
        };
        layer.square_branches(&|_| true);
        assert_eq!(layer.legs[1].a, (1., 0.));
        layer.vias.clear();
        layer.square_branches(&|_| true);
        assert_eq!(layer.legs.len(), 2);
        assert!(dot(layer.legs[0].dir(), layer.legs[1].dir()).abs() < EPS);
    }
}
