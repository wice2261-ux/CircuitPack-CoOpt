//! Layer-local centerline connectivity, independent of buffered copper overlap.
use crate::{
    cleanup,
    geometry::{segment_distance, track_points, Pt, Shape},
    protocol::{f, s, xy},
    smooth::{distance, shortcuts},
    tighten::Edit,
    transaction::{ImmutableBase, MutationPolicy, ObjectId, ObjectKind, PhysicalObject, WorldView},
};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

const EPS: f64 = 1e-4;
type Key = (ObjectId, i64);
#[derive(Default)]
struct Graph {
    components: BTreeMap<Key, usize>,
    centered: BTreeSet<Key>,
    protected: BTreeSet<Key>,
    gaps: BTreeMap<(ObjectId, ObjectId), (Pt, Pt)>,
}

fn projection(p: Pt, a: Pt, b: Pt) -> Pt {
    let (x, y) = (b.0 - a.0, b.1 - a.1);
    let t = (((p.0 - a.0) * x + (p.1 - a.1) * y) / (x * x + y * y).max(1e-24)).clamp(0., 1.);
    (a.0 + x * t, a.1 + y * t)
}

fn lands(o: &PhysicalObject, a: Pt, b: Pt) -> bool {
    if let Some(p) = &o.pad {
        match &p.shape {
            Shape::Segment(x, y) => segment_distance(a, b, *x, *y) <= p.radius + EPS,
            Shape::Area(poly) => poly.touches(a, b, p.radius + EPS),
        }
    } else {
        let p = xy(&o.data);
        segment_distance(a, b, p, p) <= f(&o.data["diameter_mm"]) * 0.5 + EPS
    }
}

fn graph(view: &WorldView, nets: &BTreeSet<String>) -> Graph {
    let mut groups = BTreeMap::new();
    for o in view.visible_objects() {
        let n = s(&o.data["net"]);
        if !nets.contains(n) || o.kind == ObjectKind::Zone {
            continue;
        }
        for &layer in &o.layers {
            groups.entry((n, layer)).or_insert_with(Vec::new).push(o);
        }
    }
    let mut result = Graph::default();
    for ((_, layer), objects) in groups {
        let base = result.components.len();
        let mut labels: Vec<_> = (base..base + objects.len()).collect();
        let axes: Vec<_> = objects
            .iter()
            .map(|o| {
                if o.kind == ObjectKind::Track {
                    track_points(&o.data)
                } else {
                    vec![]
                }
            })
            .collect();
        let mut near = vec![];
        for (i, a) in objects.iter().enumerate() {
            if axes[i].is_empty() {
                let p = a.pad.as_ref().map_or_else(|| xy(&a.data), |pad| pad.p);
                // Keep all via centers and real pad junctions. An isolated
                // terminal can slide within the land to remove a short jog.
                let rays = axes
                    .iter()
                    .filter(|axis| {
                        axis.windows(2)
                            .any(|e| segment_distance(e[0], e[1], p, p) <= EPS)
                    })
                    .take(2)
                    .count();
                if rays > 0 {
                    result.centered.insert((a.id, layer));
                }
                if rays == 2 || (rays == 1 && a.kind == ObjectKind::Via) {
                    result.protected.insert((a.id, layer));
                }
            }
            for (j, b) in objects[..i].iter().enumerate() {
                if labels[i] == labels[j] || !a.bounds.intersects(b.bounds) {
                    continue;
                }
                let connected = match (axes[i].is_empty(), axes[j].is_empty()) {
                    (true, true) => false,
                    (true, false) => axes[j].windows(2).any(|e| lands(a, e[0], e[1])),
                    (false, true) => axes[i].windows(2).any(|e| lands(b, e[0], e[1])),
                    (false, false) => {
                        let mut gap = f64::INFINITY;
                        let mut ends = None;
                        for x in axes[i].windows(2) {
                            for y in axes[j].windows(2) {
                                let d = segment_distance(x[0], x[1], y[0], y[1]);
                                if d < gap {
                                    gap = d;
                                    ends = Some((x, y));
                                }
                            }
                        }
                        if gap > EPS
                            && gap <= (f(&a.data["width_mm"]) + f(&b.data["width_mm"])) * 0.5 + 1e-9
                        {
                            let (x, y) = ends.unwrap();
                            let points = x
                                .iter()
                                .map(|&p| (p, projection(p, y[0], y[1])))
                                .chain(y.iter().map(|&q| (projection(q, x[0], x[1]), q)))
                                .min_by(|&(p, q), &(u, v)| {
                                    distance(p, q).total_cmp(&distance(u, v))
                                })
                                .unwrap();
                            near.push((i, j, points));
                        }
                        gap <= EPS
                    }
                };
                if connected {
                    let (old, new) = (labels[i], labels[j]);
                    for k in &mut labels {
                        if *k == old {
                            *k = new;
                        }
                    }
                }
            }
        }
        for (o, &label) in objects.iter().zip(&labels) {
            result.components.insert((o.id, layer), label);
        }
        for (i, j, points) in near {
            if labels[i] != labels[j] {
                result.gaps.insert((objects[i].id, objects[j].id), points);
            }
        }
    }
    result
}

/// A replacement must not split surviving objects or introduce a connection
/// that only exists because round caps touch. Removed islands may disappear.
pub(crate) fn preserved(before: &WorldView, after: &WorldView, nets: &BTreeSet<String>) -> bool {
    let old = graph(before, nets);
    let new = graph(after, nets);
    let mut images = BTreeMap::new();
    new.gaps.keys().all(|pair| old.gaps.contains_key(pair))
        && old
            .protected
            .iter()
            .all(|k| !new.components.contains_key(k) || new.centered.contains(k))
        && old.components.iter().all(|(key, label)| {
            new.components
                .get(key)
                .is_none_or(|&now| *images.entry(label).or_insert(now) == now)
        })
}

pub(crate) fn repair(base: &mut ImmutableBase, targets: &BTreeSet<String>, deadline: Instant) {
    if Instant::now() >= deadline {
        return;
    }
    let view = base.view();
    let g = graph(&view, targets);
    if g.gaps.is_empty() {
        return;
    }
    let world = view.routing_world();
    let objects: BTreeMap<_, _> = view
        .visible_objects()
        .into_iter()
        .map(|o| (o.id, o))
        .collect();
    let mut gaps: Vec<_> = g.gaps.into_iter().collect();
    gaps.sort_by(|(_, (p, q)), (_, (u, v))| distance(*p, *q).total_cmp(&distance(*u, *v)));
    let mut labels = g.components;
    let mut edits = vec![];
    for ((i, j), (a, b)) in gaps {
        if Instant::now() >= deadline {
            break;
        }
        let (x, y) = (objects[&i], objects[&j]);
        let l = x.layers[0];
        let (from, to) = (labels[&(i, l)], labels[&(j, l)]);
        if from == to
            || ![x, y].iter().any(|o| {
                o.policy == MutationPolicy::Replaceable && o.data["ownership"] == "router_generated"
            })
        {
            continue;
        }
        let n = s(&x.data["net"]);
        let w = f(&x.data["width_mm"]).min(f(&y.data["width_mm"]));
        let bound = world.bind(n);
        for mid in shortcuts(a, b).into_iter().chain([a]) {
            let mut path = vec![a, mid, b];
            path.dedup_by(|p, q| distance(*p, *q) < 1e-8);
            if !path
                .windows(2)
                .all(|e| world.validate_track(bound, l, e[0], e[1], w))
            {
                continue;
            }
            let add = path
                .windows(2)
                .map(|e| {
                    json!({"net":n,"layer_id":l,"width_mm":w,
                "start_x_mm":e[0].0,"start_y_mm":e[0].1,"end_x_mm":e[1].0,"end_y_mm":e[1].1})
                })
                .collect();
            edits.push(Edit {
                cut: vec![],
                add,
                vias: 0,
                saved: 0.,
            });
            for label in labels.values_mut() {
                if *label == from {
                    *label = to;
                }
            }
            break;
        }
    }
    cleanup::apply(base, &edits, deadline);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn barely_overlapping_caps_cannot_replace_a_bridge() {
        let req = json!({"board":{"active_copper_layers":[1,2]}});
        let line = |a, b| {
            json!({"net":"n","ownership":"router_generated","layer_id":1,
            "start_x_mm":a,"start_y_mm":0.,"end_x_mm":b,"end_y_mm":0.,"width_mm":0.2})
        };
        let mut base = ImmutableBase::from_routing(&req, &[line(0., 1.), line(1.19, 2.)], &[]);
        let nets = ["n".into()].into();
        assert_eq!(graph(&base.view(), &nets).gaps.len(), 1);
        repair(&mut base, &nets, Instant::now() + Duration::from_secs(2));
        assert!(graph(&base.view(), &nets).gaps.is_empty());
        let id = base.view().visible_objects().last().unwrap().id;
        let mut tx = base.begin();
        crate::tighten::stage(
            &mut tx,
            &[Edit {
                cut: vec![id],
                add: vec![],
                vias: 0,
                saved: 0.,
            }],
        )
        .unwrap();
        assert!(!tx.preserves_centerlines());
    }
}
