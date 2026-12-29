//! Whole-net simplification. Score edits on the actual copper graph, then
//! replay through the same all-board transaction guard as tightening.
use crate::{
    geometry::{segment_distance, track_points, Pt},
    length_budget,
    protocol::{arr, f, s, xy},
    smooth::{acute, distance, straightened},
    tighten::{self, Edit},
    transaction::{ImmutableBase, MutationPolicy, ObjectId, ObjectKind},
    views::ElectricalConnectivityView as View,
    Session,
};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

const EPS: f64 = 1e-4;

#[derive(Clone, Copy, PartialEq)]
struct Edge {
    id: Option<ObjectId>,
    a: Pt,
    b: Pt,
    layer: i64,
    width: f64,
}

impl Edge {
    fn len(self) -> f64 {
        distance(self.a, self.b)
    }
    fn span(self, a: Pt, b: Pt) -> Self {
        Self {
            id: None,
            a,
            b,
            ..self
        }
    }
    fn compatible(self, other: Self) -> bool {
        self.layer == other.layer && (self.width - other.width).abs() < EPS
    }
    fn offset(self, p: Pt) -> (f64, f64) {
        let (x, y) = (self.b.0 - self.a.0, self.b.1 - self.a.1);
        let (u, v) = (p.0 - self.a.0, p.1 - self.a.1);
        (
            (x * u + y * v) / self.len().powi(2),
            (x * v - y * u) / self.len(),
        )
    }
    fn union(self, other: Self) -> Option<Self> {
        if !self.compatible(other) {
            return None;
        }
        if self.len() < other.len() {
            return other.union(self);
        }
        let (t, x) = self.offset(other.a);
        let (u, y) = self.offset(other.b);
        let error = x.abs().max(y.abs());
        if error < EPS && t.min(u) >= -EPS && t.max(u) <= 1. + EPS {
            return Some(self);
        }
        if error > 1e-5 || t.min(u) > 1. + 1e-9 || t.max(u) < -1e-9 {
            return None;
        }
        let (first, last) = if t < u {
            (other.a, other.b)
        } else {
            (other.b, other.a)
        };
        Some(self.span(
            if t.min(u) < 0. { first } else { self.a },
            if t.max(u) > 1. { last } else { self.b },
        ))
    }
    fn ghost(self, other: Self) -> bool {
        if self.layer != other.layer || self.len() > other.len() {
            return false;
        }
        let (t, x) = other.offset(self.a);
        let (u, y) = other.offset(self.b);
        t.min(u) < 1.
            && t.max(u) > 0.
            && (x - y).abs() < 0.05 * self.len()
            && segment_distance(self.a, self.b, other.a, other.b)
                < 0.95 * self.width.min(other.width)
    }
    fn opposite(self, p: Pt) -> Option<Pt> {
        if distance(self.a, p) < 1e-8 {
            Some(self.b)
        } else if distance(self.b, p) < 1e-8 {
            Some(self.a)
        } else {
            None
        }
    }
}

fn merge(edges: &mut Vec<Edge>) {
    edges.retain(|e| e.len() >= EPS);
    let mut i = 0;
    while i < edges.len() {
        if let Some((j, span)) = (0..i).find_map(|j| edges[j].union(edges[i]).map(|e| (j, e))) {
            edges.remove(i);
            edges[j] = span;
            i = j;
        } else {
            i += 1;
        }
    }
}

fn edit(net: &str, original: &[Edge], edges: &[Edge]) -> Edit {
    let kept: BTreeSet<_> = edges.iter().filter_map(|e| e.id).collect();
    let cut = original
        .iter()
        .filter_map(|e| e.id)
        .filter(|i| !kept.contains(i))
        .collect();
    let add = edges
        .iter()
        .filter(|e| e.id.is_none())
        .map(|e| {
            json!({
                "net":net,"layer_id":e.layer,"width_mm":e.width,
                "start_x_mm":e.a.0,"start_y_mm":e.a.1,"end_x_mm":e.b.0,"end_y_mm":e.b.1
            })
        })
        .collect();
    Edit {
        cut,
        add,
        vias: 0,
        saved: 0.,
    }
}

fn simplify(
    original: &[Edge],
    fixed: &[Edge],
    centers: &[Pt],
    pair: bool,
    legal: impl Fn(Edge) -> bool,
    mut safe: impl FnMut(&[Edge]) -> bool,
) -> Vec<Edge> {
    let mut edges = original.to_vec();
    merge(&mut edges);
    if edges != original && !safe(&edges) {
        edges = original.to_vec();
    }
    if pair {
        return edges;
    }

    // Only consider overlapping runs or short edges supported at both ends.
    let mut candidates = vec![];
    for (i, &e) in edges.iter().enumerate() {
        if e.len() < EPS {
            continue;
        }
        let others = || {
            edges
                .iter()
                .enumerate()
                .filter(|(j, o)| *j != i && o.layer == e.layer && o.len() >= EPS)
        };
        let ghost = others().any(|(_, o)| e.ghost(*o));
        if ghost
            || (e.len() <= 2. * e.width
                && [e.a, e.b].iter().all(|&p| {
                    others()
                        .any(|(_, o)| segment_distance(p, p, o.a, o.b) <= (o.width + e.width) / 2.)
                }))
        {
            candidates.push((!ghost, e));
        }
    }
    candidates.sort_by(|(a, e), (b, o)| a.cmp(b).then_with(|| e.len().total_cmp(&o.len())));
    for (_, e) in candidates {
        let Some(i) = edges.iter().position(|x| *x == e) else {
            continue;
        };
        let mut trial = edges.clone();
        trial.remove(i);
        if safe(&trial) {
            edges = trial;
        }
    }
    merge(&mut edges);
    let corners: Vec<_> = edges
        .iter()
        .flat_map(|e| [(e.a, e.layer), (e.b, e.layer)])
        .collect();
    for (p, l) in corners {
        if centers.iter().any(|&q| distance(p, q) <= EPS)
            || fixed
                .iter()
                .any(|e| e.layer == l && segment_distance(p, p, e.a, e.b) < 1e-8)
        {
            continue;
        }
        let mut incident = edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.layer == l && segment_distance(p, p, e.a, e.b) < 1e-8);
        let (Some((i, &e)), Some((j, &o)), None) =
            (incident.next(), incident.next(), incident.next())
        else {
            continue;
        };
        let (Some(a), Some(b)) = (e.opposite(p), o.opposite(p)) else {
            continue;
        };
        // Try removing the entire short step or flattening a V before
        // chamfering. Preserve taps, pad centers and the neighboring angles.
        let diagonal = |q: Pt| (q.0 - p.0).abs() > 1e-8 && (q.1 - p.1).abs() > 1e-8;
        let notch = diagonal(a) && diagonal(b);
        let short = e.len().min(o.len()) <= 0.45;
        if short || notch {
            if !e.compatible(o)
                || centers.iter().any(|&q| {
                    distance(q, a).min(distance(q, b)) > EPS
                        && segment_distance(q, q, a, p).min(segment_distance(q, q, p, b)) <= EPS
                })
            {
                continue;
            }
            for path in straightened(a, p, b) {
                let parts: Vec<_> = path.windows(2).map(|v| e.span(v[0], v[1])).collect();
                if parts.iter().map(|v| v.len()).sum::<f64>() >= e.len() + o.len() - 1e-8
                    || !parts.iter().copied().all(&legal)
                {
                    continue;
                }
                let mut trial = edges.clone();
                trial.remove(j);
                trial.remove(i);
                if trial.iter().chain(fixed).filter(|t| t.layer == l).any(|t| {
                    t.opposite(a).is_some_and(|q| acute(q, a, path[1]))
                        || t.opposite(b)
                            .is_some_and(|q| acute(q, b, path[path.len() - 2]))
                }) {
                    continue;
                }
                trial.extend(parts);
                merge(&mut trial);
                if safe(&trial) {
                    edges = trial;
                    break;
                }
            }
            continue;
        }
        let d = 0.25_f64.min(0.35 * e.len().min(o.len()));
        if d < 0.05
            || !e.compatible(o)
            || ((a.0 - p.0) * (b.0 - p.0) + (a.1 - p.1) * (b.1 - p.1)).abs()
                > 85f64.to_radians().cos() * e.len() * o.len()
        {
            continue;
        }
        let trim = |q: Pt| {
            let t = d / distance(p, q);
            (p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1))
        };
        let (x, y) = (trim(a), trim(b));
        if centers
            .iter()
            .any(|&q| segment_distance(q, q, p, x).min(segment_distance(q, q, p, y)) <= EPS)
        {
            continue;
        }
        let parts = [e.span(a, x), e.span(x, y), o.span(y, b)];
        if !parts.iter().copied().all(&legal) {
            continue;
        }
        let mut trial = edges.clone();
        trial[i] = parts[0];
        trial[j] = parts[2];
        trial.push(parts[1]);
        if safe(&trial) {
            edges = trial;
        }
    }
    merge(&mut edges);
    edges
}

fn proposals(base: &mut ImmutableBase, targets: &BTreeSet<String>, deadline: Instant) -> Vec<Edit> {
    let view = base.view();

    let world = view.routing_world();
    let mut centers = vec![];
    let mut nets = BTreeMap::<String, (Vec<Edge>, Vec<Edge>)>::new();
    for obj in view.visible_objects() {
        let v = &obj.data;
        let n = s(&v["net"]);
        match obj.kind {
            ObjectKind::Pad => {
                if let Some(p) = &obj.pad {
                    centers.push(p.p);
                }
            }
            ObjectKind::Via => centers.push(xy(v)),
            ObjectKind::Track if targets.contains(n) => {
                let (free, fixed) = nets.entry(n.to_owned()).or_default();
                let out = if obj.policy == MutationPolicy::Replaceable
                    && v["ownership"] == "router_generated"
                    && f(&v["arc_angle_deg"]) == 0.
                    && view.explicit_users(obj.id).is_empty()
                {
                    free
                } else {
                    fixed
                };
                for pts in track_points(v).windows(2) {
                    out.push(Edge {
                        id: Some(obj.id),
                        a: pts[0],
                        b: pts[1],
                        layer: obj.layers[0],
                        width: f(&v["width_mm"]),
                    });
                }
            }
            _ => {}
        }
    }
    let mut edits = vec![];
    for (n, (original, fixed)) in nets {
        if Instant::now() >= deadline {
            break;
        }
        let req = base.view().request();
        let pair = arr(&req["contract"]["diff_pairs"])
            .iter()
            .any(|p| p["positive_net"] == n || p["negative_net"] == n);
        let bound = world.bind(&n);
        let mut baseline = None;
        let constrained = length_budget::constrained(req, &n);
        let mut safe = |edges: &[Edge]| {
            if Instant::now() >= deadline {
                return false;
            }
            let before = baseline.get_or_insert_with(|| View::on_net(&base.view(), &n));
            let mut tx = base.begin();
            let change = edit(&n, &original, edges);
            if tighten::stage(&mut tx, std::slice::from_ref(&change)).is_err() {
                return false;
            }
            if !tx.preserves_centerlines() {
                return false;
            }
            let after = View::on_net(&tx.view(), &n);
            before.partition == after.partition
                && before.compat_partition == after.compat_partition
                && before.same_boundary_connections(
                    &after,
                    &BTreeMap::new(),
                    &change.cut.into_iter().collect(),
                )
                && (!constrained
                    || (after.over_length.is_empty()
                        && after
                            .constraints
                            .iter()
                            .filter(|(k, _)| k.starts_with("decoupling:"))
                            .all(|(_, v)| v == "ok")))
        };
        let result = simplify(
            &original,
            &fixed,
            &centers,
            pair,
            |e| world.validate_track(bound, e.layer, e.a, e.b, e.width),
            &mut safe,
        );
        if result != original && safe(&result) {
            edits.push(edit(&n, &original, &result));
        }
    }
    edits
}

pub(crate) fn apply(base: &mut ImmutableBase, edits: &[Edit], deadline: Instant) {
    if edits.is_empty() || Instant::now() >= deadline {
        return;
    }
    let mut tx = base.begin();
    let accepted = if tighten::stage(&mut tx, edits).is_ok() {
        tx.commit_cleanup(deadline)
    } else {
        tx.rollback();
        false
    };
    if !accepted && edits.len() > 1 {
        let (left, right) = edits.split_at(edits.len() / 2);
        apply(base, left, deadline);
        apply(base, right, deadline);
    }
}

pub(crate) fn optimize(run: &mut Session, targets: &BTreeSet<String>) {
    if Instant::now() >= run.deadline {
        return;
    }
    let mut base = ImmutableBase::resume(run.req, &run.escapes, Some((&run.tracks, &run.vias)));
    let edits = proposals(&mut base, targets, run.deadline);
    let revision = base.view().version().0;
    apply(&mut base, &edits, run.deadline);
    crate::topology::repair(&mut base, targets, run.deadline);
    crate::hygiene::repair(&mut base, targets, run.deadline);
    // Landing repairs may expose a bend or leave two collinear pieces.
    // Re-evaluate these on the selected whole-board snapshot.
    if run.req["cleanup_only"] == true {
        let edits = proposals(&mut base, targets, run.deadline);
        apply(&mut base, &edits, run.deadline);
    }
    crate::corners::round(&mut base, targets, run.deadline);
    // A bevel can leave a short offset between two parallel diagonals.
    // Recheck those offsets before measuring the lanes for compensation.
    crate::hygiene::finish_pairs(&mut base, targets, run.deadline);
    crate::diff_pair::match_lengths(&mut base, targets, run.deadline);
    if base.view().version().0 != revision {
        crate::ripup::publish(run, &base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::time::Duration;

    fn track(a: Pt, b: Pt) -> Value {
        json!({"net":"n","ownership":"router_generated","layer_id":1,"width_mm":0.2,
            "start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1})
    }

    fn clean(tracks: Vec<Value>, end: Pt) -> Vec<Value> {
        let req = json!({"board":{"active_copper_layers":[1,2],"components":[{"id":"U","pads":[
            {"pad_id":"a","net":"n","rel_x_mm":0.,"width_mm":0.4,"height_mm":0.4,"layer_id":1},
            {"pad_id":"b","net":"n","rel_x_mm":end.0,"rel_y_mm":end.1,"width_mm":0.4,"height_mm":0.4,"layer_id":1}
        ]}]}});
        let mut base = ImmutableBase::from_routing(&req, &tracks, &[]);
        let before = View::on_net(&base.view(), "n").partition;
        assert_eq!(before["n"].len(), 1);
        let deadline = Instant::now() + Duration::from_secs(2);
        let edits = proposals(&mut base, &["n".into()].into(), deadline);
        apply(&mut base, &edits, deadline);
        assert_eq!(before, View::on_net(&base.view(), "n").partition);
        base.view()
            .visible_objects()
            .into_iter()
            .filter(|o| o.kind == ObjectKind::Track)
            .map(|o| o.data.clone())
            .collect()
    }

    #[test]
    fn remove_diagonal_notch_and_short_jog() {
        let a = (0., 0.);
        let b = (2., 0.);
        assert_eq!(
            clean(vec![track(a, (1., 1.)), track((1., 1.), b)], b).len(),
            1
        );
        let b = (2., 1.2);
        let result = clean(
            vec![
                track(a, (1., 0.)),
                track((1., 0.), (1., 0.2)),
                track((1., 0.2), b),
            ],
            b,
        );
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn ten_steps_become_one() {
        let tracks = (0..10)
            .map(|i| track((i as f64 * 0.15, 0.), ((i + 1) as f64 * 0.15, 0.)))
            .collect();
        let out = clean(tracks, (1.5, 0.));
        assert_eq!(out.len(), 1);
        assert_eq!(track_points(&out[0]), vec![(0., 0.), (1.5, 0.)]);
    }
    #[test]
    fn absorb_reverse_duplicate_subset_and_parallel_ghost() {
        let (a, b) = ((0., 0.), (2., 0.));
        let out = clean(
            vec![
                track(a, b),
                track(b, a),
                track((1., 0.), b),
                track((0.2, 0.15), (1.8, 0.15)),
            ],
            b,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(track_points(&out[0]), vec![a, b]);
    }
    #[test]
    fn chamfer_has_two_obtuse_bends() {
        let (a, p, b) = ((0., 0.), (1., 0.), (1., 1.));
        let out = clean(vec![track(a, p), track(p, b)], b);
        assert_eq!(out.len(), 3);
        for (x, y) in [(a, (0.75, 0.)), ((0.75, 0.), (1., 0.25)), ((1., 0.25), b)] {
            assert!(out.iter().any(|v| track_points(v) == vec![x, y]));
        }
    }
    #[test]
    fn merge_remeasures_the_final_copper_against_its_budget() {
        let pin = |id: &str| json!({"comp_id":"U","pad_number":id,"net":"n"});
        let tracks: Vec<_> = (0..10)
            .map(|i| track((i as f64 * 0.15, 0.), ((i + 1) as f64 * 0.15, 0.)))
            .collect();
        for (limit, expected) in [(2., 1), (0.5, 10)] {
            let req = json!({"board":{"active_copper_layers":[1,2],"components":[{"id":"U","pads":[
                {"pad_number":"a","net":"n","width_mm":0.4,"height_mm":0.4,"layer_id":1},
                {"pad_number":"b","net":"n","rel_x_mm":1.5,"width_mm":0.4,"height_mm":0.4,"layer_id":1}
            ]}]},"contract":{"decoupling":[{"cap_endpoint":pin("a"),"target_endpoint":pin("b"),
                "max_dist_mm":2.,"max_routed_len_mm":limit}]}});
            let mut base = ImmutableBase::from_routing(&req, &tracks, &[]);
            let deadline = Instant::now() + Duration::from_secs(2);
            let edits = proposals(&mut base, &["n".into()].into(), deadline);
            apply(&mut base, &edits, deadline);
            assert_eq!(
                base.view()
                    .visible_objects()
                    .iter()
                    .filter(|o| o.kind == ObjectKind::Track)
                    .count(),
                expected
            );
        }
    }

    #[test]
    fn locked_and_source_copper_stay_unchanged() {
        let mut locked = track((0., 0.), (1., 0.));
        locked["locked"] = true.into();
        let mut source = track((1., 0.), (2., 0.));
        source["ownership"] = "source".into();
        let tracks = vec![locked, source, track((2., 0.), (3., 0.))];
        assert_eq!(clean(tracks.clone(), (3., 0.)), tracks);
    }
}
