//! Bounded octilinear substitutions on fully routed boards. Geometry only
//! proposes edits. The transaction checks actual pad, tee and island contacts.
use crate::{
    clearance::World,
    geometry::{track_points, Pt},
    length_budget,
    protocol::{arr, f, rule, s, xy},
    smooth::{distance, shortcuts, Vertex},
    transaction::{ImmutableBase, MutationPolicy, ObjectId, ObjectKind, Rejection},
    Session,
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

struct Edge {
    id: ObjectId,
    ends: [Vertex; 2],
    width: f64,
}
pub(crate) struct Edit {
    pub cut: Vec<ObjectId>,
    pub add: Vec<Value>,
    pub vias: usize,
    pub saved: f64,
}

fn length(path: &[Pt]) -> f64 {
    path.windows(2).map(|e| distance(e[0], e[1])).sum()
}

// Slide the diagonal between the two extreme shortest paths. When neither
// clears, cut as far into a right-angle bend as clearance permits.
fn pull(a: Pt, b: Pt, corner: Option<Pt>, legal: impl Fn(Pt, Pt) -> bool) -> Option<Vec<Pt>> {
    let [p, q] = shortcuts(a, b);
    for fraction in [0., 1., 0.5, 0.25, 0.75] {
        let shift = ((q.0 - a.0) * fraction, (q.1 - a.1) * fraction);
        let mut path = vec![
            a,
            (a.0 + shift.0, a.1 + shift.1),
            (p.0 + shift.0, p.1 + shift.1),
            b,
        ];
        path.dedup_by(|u, v| distance(*u, *v) < 1e-9);
        if path
            .windows(2)
            .all(|e| distance(e[0], e[1]) >= 0.05 - 1e-9 && legal(e[0], e[1]))
        {
            return Some(path);
        }
        if p == a || p == b {
            break;
        }
    }
    let c = corner?;
    let (u, v) = (distance(a, c), distance(b, c));
    let dx = (a.0 - c.0).abs();
    let dy = (a.1 - c.1).abs();
    if (dx.min(dy) > 1e-9 && (dx - dy).abs() > 1e-9)
        || u.min(v) < 1e-6
        || ((a.0 - c.0) * (b.0 - c.0) + (a.1 - c.1) * (b.1 - c.1)).abs() > 1e-9 * u * v
    {
        return None;
    }
    let mut lo = 0.;
    let mut hi = u.min(v) - 0.05;
    if hi < 0.05 {
        return None;
    }
    let mut best = None;
    for _ in 0..16 {
        let d = (lo + hi) / 2.;
        let x = (c.0 + (a.0 - c.0) * d / u, c.1 + (a.1 - c.1) * d / u);
        let y = (c.0 + (b.0 - c.0) * d / v, c.1 + (b.1 - c.1) * d / v);
        if legal(x, y) {
            best = Some(vec![a, x, y, b]);
            lo = d;
        } else {
            hi = d;
        }
    }
    // Leave sub-minimum chamfers for the tangent fallback pass.
    best.filter(|p| distance(p[0], p[1]) <= u - 0.12 + 1e-9)
}

fn key(((x, y), l): Vertex) -> (i64, i64, i64) {
    ((x * 1e8).round() as i64, (y * 1e8).round() as i64, l)
}

fn propose(base: &ImmutableBase, deadline: Instant, targets: &BTreeSet<String>) -> Vec<Edit> {
    let view = base.view();
    let req = view.request();
    let world = view.routing_world();
    let mut nets = BTreeMap::<_, Vec<Edge>>::new();
    let mut vias = vec![];
    for o in view.visible_objects() {
        if o.policy != MutationPolicy::Replaceable {
            continue;
        }
        let n = s(&o.data["net"]);
        // Plane fanouts must retain their physical barrels even when a
        // surface connection would satisfy the pad partition alone.
        if o.kind == ObjectKind::Via
            && view.explicit_users(o.id).is_empty()
            && !req["board"]["plane_layer_nets"]
                .as_object()
                .is_some_and(|layers| layers.values().any(|v| v == n))
        {
            vias.push(o);
        } else if o.kind == ObjectKind::Track && f(&o.data["arc_angle_deg"]) == 0. {
            let p = track_points(&o.data);
            let l = o.layers[0];
            nets.entry(n).or_default().push(Edge {
                id: o.id,
                ends: [(p[0], l), (p[1], l)],
                width: f(&o.data["width_mm"]),
            });
        }
    }
    for o in vias {
        let Some(edges) = nets.get_mut(s(&o.data["net"])) else {
            continue;
        };
        let p = xy(&o.data);
        let layers: BTreeSet<_> = edges
            .iter()
            .flat_map(|e| e.ends)
            .filter_map(|(q, l)| (distance(p, q) < 1e-8 && o.layers.contains(&l)).then_some(l))
            .collect();
        if layers.len() == 2 {
            edges.push(Edge {
                id: o.id,
                ends: [(p, *layers.first().unwrap()), (p, *layers.last().unwrap())],
                width: 0.,
            });
        }
    }
    let mut edits = vec![];
    // A short surface bridge can preserve pad connectivity while silently
    // removing a required independent escape to the reference plane.
    let independent: BTreeSet<_> = crate::geometry::pads(req)
        .into_iter()
        .filter(|p| crate::escape::independent(req, p))
        .map(|p| p.net)
        .collect();
    for (net, edges) in nets {
        if net.is_empty()
            || independent.contains(net)
            || length_budget::constrained(req, net)
            || rule(req, net).neck_width.is_some()
            || !targets.contains(net)
            || arr(&req["contract"]["diff_pairs"])
                .iter()
                .any(|p| p["positive_net"] == net || p["negative_net"] == net)
        {
            continue;
        }
        candidates(&world, net, &edges, deadline, &mut edits);
        if Instant::now() >= deadline {
            break;
        }
    }
    edits.sort_by(|a, b| {
        b.vias
            .cmp(&a.vias)
            .then_with(|| b.saved.total_cmp(&a.saved))
            .then_with(|| b.cut.len().cmp(&a.cut.len()))
    });
    let mut seen = BTreeSet::new();
    edits.retain(|e| {
        if e.cut.iter().any(|i| seen.contains(i)) {
            return false;
        }
        seen.extend(e.cut.iter().copied());
        true
    });
    edits
}

fn candidates(world: &World, net: &str, edges: &[Edge], deadline: Instant, edits: &mut Vec<Edit>) {
    let mut adj = BTreeMap::<_, Vec<_>>::new();
    for e in edges {
        for i in 0..2 {
            adj.entry(key(e.ends[i]))
                .or_default()
                .push((e, e.ends[1 - i]));
        }
    }
    let bound = world.bind(net);
    for first in edges {
        if Instant::now() >= deadline {
            break;
        }
        for i in 0..2 {
            let (a, l) = first.ends[i];
            let mut current = (first, first.ends[1 - i]);
            let mut prev = a;
            let mut cut = vec![];
            let mut old = 0.;
            let mut vias = 0;
            let mut width = 0.;
            // Walk a degree-two chain in either storage orientation. Bound
            // work by edge count, independent of board scale and grid pitch.
            while cut.len() < 16 {
                let (e, (b, k)) = current;
                if cut.contains(&e.id) {
                    break;
                }
                if e.ends[0].1 != e.ends[1].1 {
                    vias += 1;
                    if vias > 2 {
                        break;
                    }
                } else if width == 0. {
                    width = e.width;
                } else if width != e.width {
                    break;
                }
                cut.push(e.id);
                old += distance(prev, b);
                if l == k && cut.len() >= 2 && width > 0. && (vias == 0 || vias == 2) {
                    let corner = (cut.len() == 2).then_some(prev);
                    if let Some(path) = pull(a, b, corner, |x, y| {
                        world.validate_track(bound, l, x, y, width)
                    }) {
                        let saved = old - length(&path);
                        if saved >= -1e-9 && (vias > 0 || saved > 1e-6 || path.len() <= cut.len()) {
                            let add=path.windows(2).map(|p|json!({"net":net,"width_mm":width,"layer_id":l,
                            "start_x_mm":p[0].0,"start_y_mm":p[0].1,"end_x_mm":p[1].0,"end_y_mm":p[1].1})).collect();
                            edits.push(Edit {
                                cut: cut.clone(),
                                add,
                                vias,
                                saved: saved.max(0.),
                            });
                        }
                    }
                }
                let next = &adj[&key((b, k))];
                if next.len() != 2 {
                    break;
                }
                current = next[usize::from(next[0].0.id == e.id)];
                prev = b;
            }
        }
    }
}

pub(crate) fn stage(
    tx: &mut crate::transaction::Transaction,
    edits: &[Edit],
) -> Result<(), Rejection> {
    let cut: BTreeSet<_> = edits.iter().flat_map(|e| e.cut.iter().copied()).collect();
    tx.preserve_islands(&cut);
    tx.authorize_deletion(cut.clone());
    for id in cut {
        tx.stage_tombstone(id)?;
    }
    for track in edits.iter().flat_map(|e| &e.add) {
        tx.stage_add(ObjectKind::Track, track.clone())?;
    }
    Ok(())
}

fn replace(base: &mut ImmutableBase, edits: &[Edit], deadline: Instant) -> Result<bool, Rejection> {
    let mut tx = base.begin();
    stage(&mut tx, edits)?;
    if !tx.preserves_centerlines() {
        return Ok(false);
    }
    Ok(tx.commit_before(deadline))
}

// Amortize full connectivity rebuilds. A rejected batch is completely
// discarded before trying either half against the committed world.
fn apply(base: &mut ImmutableBase, edits: &[Edit], deadline: Instant, total: &mut (usize, f64)) {
    if edits.is_empty() || Instant::now() >= deadline {
        return;
    }
    if replace(base, edits, deadline) == Ok(true) {
        for e in edits {
            total.0 += e.vias;
            total.1 += e.saved;
        }
    } else if edits.len() > 1 {
        let (left, right) = edits.split_at(edits.len() / 2);
        apply(base, left, deadline, total);
        apply(base, right, deadline, total);
    }
}

pub(crate) fn optimize(run: &mut Session, targets: &BTreeSet<String>) -> (usize, f64) {
    if run.req["local_window"].is_object() || !arr(&run.req["target_endpoints"]).is_empty() {
        return (0, 0.);
    }
    let mut base = ImmutableBase::resume(run.req, &run.escapes, Some((&run.tracks, &run.vias)));
    let mut total = (0, 0.);
    let deadline = run.deadline - Duration::from_millis(10);
    let revision = base.view().version().0;
    for _ in 0..2 {
        if Instant::now() >= deadline {
            break;
        }
        let edits = propose(&base, deadline, targets);
        let before = base.view().version().0;
        apply(&mut base, &edits, deadline, &mut total);
        if base.view().version().0 == before {
            break;
        }
    }
    if base.view().version().0 != revision {
        crate::ripup::publish(run, &base);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transaction::obs_snapshot;

    fn board() -> Value {
        let track = |a, b, l| json!({"net":"n","start_x_mm":a,"start_y_mm":0.,"end_x_mm":b,"end_y_mm":0.,"width_mm":0.2,"layer_id":l});
        let via = |x| json!({"net":"n","x_mm":x,"y_mm":0.,"diameter_mm":0.6,"drill_mm":0.3});
        json!({"board":{"active_copper_layers":[1,2],"components":[{"id":"U","pads":[
            {"pad_id":"a","net":"n","rel_x_mm":-2.,"width_mm":0.5,"height_mm":0.5,"layer_id":1},
            {"pad_id":"b","net":"n","rel_x_mm":2.,"width_mm":0.5,"height_mm":0.5,"layer_id":1}
        ]}],"tracks":[track(-2,-1,1),track(1,-1,2),track(1,2,1)],"vias":[via(-1),via(1)]}})
    }

    #[test]
    fn via_pair_requires_legal_bridge_and_intact_partition() {
        let req = board();
        let mut base = ImmutableBase::new(&req);
        let before = obs_snapshot(&base.view());
        let until = Instant::now() + Duration::from_secs(2);
        let mut edits = propose(&base, until, &["n".into()].into());
        assert_eq!(edits[0].vias, 2);
        let tracks = std::mem::take(&mut edits[0].add);
        assert_ne!(replace(&mut base, &edits, until), Ok(true));
        assert_eq!(obs_snapshot(&base.view()), before);
        edits[0].add = tracks;
        assert_eq!(replace(&mut base, &edits, until), Ok(true));
        assert_eq!(
            obs_snapshot(&base.view()).electrical_partition,
            before.electrical_partition
        );
        assert!(!base
            .view()
            .visible_objects()
            .iter()
            .any(|o| o.kind == ObjectKind::Via));
    }

    #[test]
    fn preserved_barrel_and_foreign_track_block_elimination() {
        for locked in [true, false] {
            let mut req = board();
            if locked {
                req["board"]["vias"][0]["locked"] = true.into();
            } else {
                req["board"]["tracks"].as_array_mut().unwrap().push(json!({"net":"other","layer_id":1,"start_x_mm":0.,"start_y_mm":-1.,"end_x_mm":0.,"end_y_mm":1.,"width_mm":0.2}));
            }
            let base = ImmutableBase::new(&req);
            assert!(propose(
                &base,
                Instant::now() + Duration::from_secs(1),
                &["n".into()].into()
            )
            .is_empty());
        }
    }

    #[test]
    fn clips_bend_to_first_clearance_limit() {
        let path = pull((0., 0.), (2., 2.), Some((2., 0.)), |a, b| {
            distance(a, b) <= 1.
        })
        .unwrap();
        assert_eq!(path.len(), 4);
        assert!((distance(path[1], path[2]) - 1.).abs() < 1e-4);
        assert!(length(&path) < 4.);
    }
}
