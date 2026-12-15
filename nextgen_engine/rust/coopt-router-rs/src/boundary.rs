//! Read-only cut planning. No object is edited until all exterior components
//! have been computed against the same G_certain projection.
use crate::{
    geometry::{label, num, track_points, Bounds, DrillShape, Pt},
    protocol::xy,
    transaction::{
        MutationPolicy, ObjectId, ObjectKind, PhysicalObject, Rejection, Transaction, WorldView,
    },
    views::ElectricalConnectivityView,
};
use serde_json::{json, Value};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq)]
pub struct BoundaryPort {
    pub source_object_id: ObjectId,
    pub layer: i64,
    pub net: String,
    pub position: Pt,
    /// Unit vector from the exterior into the editable interval.
    pub tangent: Pt,
    pub width: f64,
    pub external_component_id: usize,
    pub protected_constraints: BTreeSet<String>,
}

pub struct BoundaryPlan {
    pub ports: Vec<BoundaryPort>,
    pub removable: BTreeSet<ObjectId>,
    pub projected: ElectricalConnectivityView,
    stubs: Vec<(ObjectId, PhysicalObject)>,
    subgraph: bool,
}

impl BoundaryPlan {
    /// The caller owns the enclosing transaction and must reconnect the
    /// mandatory terminals before committing. IDs follow port order.
    pub fn stage(&self, tx: &mut Transaction) -> Result<Vec<ObjectId>, Rejection> {
        let (rev, txn, generation) = tx.view().version();
        let (expected, source, epoch) = self.projected.version;
        if rev != expected || (source.is_some() && txn != source) || generation != epoch {
            return Err(Rejection::OutsideScope);
        }
        tx.authorize_deletion(self.removable.clone());
        if self.subgraph {
            tx.preserve_islands(&self.removable);
        }
        for &id in &self.removable {
            if self.subgraph {
                for user in tx.view().explicit_users(id) {
                    tx.stage_resource_change(crate::transaction::ResourceChange::Unbind(id, user))?;
                }
            }
            tx.stage_tombstone(id)?;
        }
        self.stubs
            .iter()
            .map(|(source, stub)| {
                let mut data = stub.data.clone();
                data["id"] = Value::Null;
                tx.stage_exterior_stub(*source, data)
            })
            .collect()
    }
}

struct Cut {
    start: bool,
    position: Pt,
    tangent: Pt,
}

/// Clip the centerline parametrically against both axis slabs. An empty
/// vector denotes fully interior geometry, None means leave the object intact.
fn cuts(o: &PhysicalObject, window: Bounds) -> Option<Vec<Cut>> {
    if o.policy != MutationPolicy::Replaceable
        || label(&o.data["net"]).is_empty()
        || o.data["feature_role"] == "mounting_hole"
        || !o.bounds.intersects(window)
    {
        return None;
    }
    let Bounds((x, y), (u, v)) = window;
    let interior = |p: Pt| x < p.0 && p.0 < u && y < p.1 && p.1 < v;
    if o.kind == ObjectKind::Via {
        return (interior(o.bounds.0)
            && interior(o.bounds.1)
            && o.drill.is_none_or(|b| interior(b.0) && interior(b.1)))
        .then(Vec::new);
    }
    if o.kind != ObjectKind::Track
        || num(&o.data["arc_angle_deg"]) != 0.
        || num(&o.data["width_mm"]) <= 0.
        || o.data["layer_id"].as_i64().is_none()
    {
        return None;
    }
    if interior(o.bounds.0) && interior(o.bounds.1) {
        return Some(Vec::new());
    }
    let points = track_points(&o.data);
    let (a, b) = (points[0], points[1]);
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = dx.hypot(dy);
    let (mut lo, mut hi) = (0_f64, 1_f64);
    for (p, d, min, max) in [(a.0, dx, x, u), (a.1, dy, y, v)] {
        if d == 0. {
            if p <= min || p >= max {
                return None;
            }
            continue;
        }
        let (r, s) = ((min - p) / d, (max - p) / d);
        lo = lo.max(r.min(s));
        hi = hi.min(r.max(s));
    }
    if (hi - lo) * len <= 1e-9 {
        return None; // tangent corner or body-only overlap
    }
    let mut result = Vec::new();
    for (start, t, sign, endpoint) in [(true, lo, 1., a), (false, hi, -1., b)] {
        if (start && t == 0.) || (!start && t == 1.) {
            // No exterior centerline to preserve at this end. Freeze if its
            // cap crosses the boundary (including an endpoint on the edge).
            if !window.covers(Bounds::around(
                endpoint,
                endpoint,
                num(&o.data["width_mm"]) / 2.,
            )) {
                return None;
            }
            continue;
        }
        let position = ((a.0 + dx * t).clamp(x, u), (a.1 + dy * t).clamp(y, v));
        result.push(Cut {
            start,
            position,
            tangent: (sign * dx / len, sign * dy / len),
        });
    }
    (!result.is_empty()).then_some(result)
}

pub fn can_remove(o: &PhysicalObject, window: Bounds) -> bool {
    cuts(o, window).is_some()
}

pub fn plan(view: &WorldView, candidates: &BTreeSet<ObjectId>, window: Bounds) -> BoundaryPlan {
    plan_subgraph(view, candidates, window, false)
}

pub(crate) fn plan_subgraph(
    view: &WorldView,
    candidates: &BTreeSet<ObjectId>,
    window: Bounds,
    subgraph: bool,
) -> BoundaryPlan {
    let mut removable = BTreeSet::new();
    let mut ports = Vec::new();
    let mut stubs = Vec::new();
    for o in view.visible_objects() {
        if !candidates.contains(&o.id)
            || (!(subgraph && o.kind == ObjectKind::Via) && !view.explicit_users(o.id).is_empty())
        {
            continue;
        }
        let Some(cuts) = cuts(o, window) else {
            continue;
        };
        // A drill cut can split a trace into multiple conductive pieces. A
        // single port cannot safely describe that source.
        if !cuts.is_empty() {
            let pts = track_points(&o.data);
            let touches =
                |d: &DrillShape| d.violates(pts[0], pts[1], num(&o.data["width_mm"]) / 2. + 1e-9);
            if view.query_drills(o.bounds).iter().any(|d| match &d.pad {
                Some(p) => !p.plated && p.drill.as_ref().is_some_and(touches),
                None => {
                    d.data["feature_role"] == "mounting_hole"
                        && touches(&DrillShape::Circle(
                            xy(&d.data),
                            num(&d.data["drill_mm"]) / 2.,
                        ))
                }
            }) {
                continue;
            }
        }
        removable.insert(o.id);
        for cut in cuts {
            let mut stub = o.clone();
            // Virtual identities are private to the preview graph. Actual
            // logical IDs are allocated monotonically only during stage().
            stub.id = ObjectId(u64::MAX - stubs.len() as u64);
            stub.data["id"] = json!(format!("preview-{}", stub.id.0));
            let end = if cut.start { "end" } else { "start" };
            stub.data[format!("{end}_x_mm")] = json!(cut.position.0);
            stub.data[format!("{end}_y_mm")] = json!(cut.position.1);
            let pts = track_points(&stub.data);
            let width = num(&o.data["width_mm"]);
            stub.bounds = Bounds::around(pts[0], pts[1], width / 2.);
            let net = label(&o.data["net"]);
            ports.push(BoundaryPort {
                source_object_id: o.id,
                layer: o.layers[0],
                net: net.to_owned(),
                position: cut.position,
                tangent: cut.tangent,
                width,
                external_component_id: usize::MAX,
                protected_constraints: view.constraint_ids(net),
            });
            stubs.push((o.id, stub));
        }
    }
    let projected = ElectricalConnectivityView::project(view, None, &removable, &stubs);
    for (port, (_, stub)) in ports.iter_mut().zip(&stubs) {
        port.external_component_id = *projected.object_roots(stub.id).first().expect("uncut stub");
    }
    BoundaryPlan {
        subgraph,
        ports,
        removable,
        projected,
        stubs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        geometry::active,
        transaction::{obs_snapshot, ImmutableBase},
    };
    const WINDOW: Bounds = Bounds((-1., -1.), (1., 1.));

    fn line(id: &str, a: Pt, b: Pt) -> Value {
        json!({"id": id, "layer_id": active(&Value::Null)[0], "net": "signal",
            "start_x_mm": a.0, "start_y_mm": a.1, "end_x_mm": b.0, "end_y_mm": b.1,
            "width_mm": 0.2, "arc_angle_deg": 0.})
    }

    fn request() -> Value {
        let pads = [-3., 3.].map(|x| {
            json!({"pad_id": format!("p{x}"), "net": "signal",
            "layer_id":active(&Value::Null)[0], "rel_x_mm":x, "width_mm":0.5,"height_mm":0.5})
        });
        json!({"board":{"components":[{"id":"socket","pads":pads}],
            "tracks":[line("cross",(-3.,0.),(3.,0.))]},
            "local_window":{"min_x_mm":-1.,"min_y_mm":-1.,"max_x_mm":1.,"max_y_mm":1.}})
    }

    fn all_ids(world: &WorldView) -> BTreeSet<ObjectId> {
        world.visible_objects().iter().map(|o| o.id).collect()
    }

    #[test]
    fn both_ends_outside_split_preview_rollback_and_reroute() {
        let req = request();
        let mut base = ImmutableBase::new(&req);
        let before = obs_snapshot(&base.view());
        let cut = plan(&base.view(), &all_ids(&base.view()), WINDOW);
        assert_eq!(cut.removable.len(), 1);
        assert_eq!(cut.ports.len(), 2);
        let (a, b) = (&cut.ports[0], &cut.ports[1]);
        assert_eq!((a.position, b.position), ((-1., 0.), (1., 0.)));
        assert_eq!((a.tangent, b.tangent), ((1., 0.), (-1., 0.)));
        assert_ne!(a.external_component_id, b.external_component_id);
        assert_eq!(cut.projected.partition[&a.net].len(), 2);
        assert_eq!(obs_snapshot(&base.view()), before);
        let mut tx = base.begin();
        let stubs = cut.stage(&mut tx).unwrap();
        let graph = ElectricalConnectivityView::new(&tx.view());
        for (id, port) in stubs.iter().zip(&cut.ports) {
            assert_eq!(
                graph.object_roots(*id),
                BTreeSet::from([port.external_component_id])
            );
        }
        assert!(matches!(tx.validate(), Err(Rejection::Constraint(_))));
        tx.rollback();
        assert_eq!(obs_snapshot(&base.view()), before);
        let mut tx = base.begin();
        cut.stage(&mut tx).unwrap();
        let route = [a.position, (-0.5, 0.5), (0.5, 0.5), b.position];
        for edge in route.windows(2) {
            tx.stage_add(ObjectKind::Track, line("", edge[0], edge[1]))
                .unwrap();
        }
        tx.commit().unwrap();
        let after = obs_snapshot(&base.view());
        assert_eq!(before.electrical_partition, after.electrical_partition);
        assert!(!after.visible_objects.contains_key(&a.source_object_id));
    }

    #[test]
    fn stale_cut_and_padless_disconnect_are_rejected() {
        let mut req = request();
        req["board"]["components"] = json!([]);
        let mut base = ImmutableBase::new(&req);
        let before = obs_snapshot(&base.view());
        let cut = plan(&base.view(), &all_ids(&base.view()), WINDOW);
        let mut tx = base.begin();
        tx.stage_add(ObjectKind::Track, line("", (0., 0.), (0., 0.5)))
            .unwrap();
        assert_eq!(cut.stage(&mut tx), Err(Rejection::OutsideScope));
        tx.rollback();
        let mut tx = base.begin();
        cut.stage(&mut tx).unwrap();
        assert_eq!(
            tx.commit(),
            Err(Rejection::Constraint("boundary_connectivity".into()))
        );
        assert_eq!(obs_snapshot(&base.view()), before);
    }

    #[test]
    fn exterior_copper_joins_ports_without_interior_path() {
        let mut req = request();
        let tracks = req["board"]["tracks"].as_array_mut().unwrap();
        tracks.extend([
            line("west", (-3., 0.), (-3., 2.)),
            line("north", (-3., 2.), (3., 2.)),
            line("east", (3., 2.), (3., 0.)),
        ]);
        let mut base = ImmutableBase::new(&req);
        let cut = plan(&base.view(), &all_ids(&base.view()), WINDOW);
        assert_eq!(cut.ports.len(), 2);
        assert_eq!(
            cut.ports[0].external_component_id,
            cut.ports[1].external_component_id
        );
        let mut tx = base.begin();
        cut.stage(&mut tx).unwrap();
        tx.commit().unwrap();
    }

    #[test]
    fn arc_preserved_locked_shared_via_and_body_only_crossing_stay_frozen() {
        let mut req = request();
        let tracks = req["board"]["tracks"].as_array_mut().unwrap();
        tracks[0]["mutation_policy"] = json!("preserve");
        let mut arc = line("curve", (-2., 0.), (2., 0.));
        arc["arc_angle_deg"] = json!(30.);
        let mut locked = line("fixed", (0., -2.), (0., 0.));
        locked["locked"] = json!(true);
        tracks.extend([
            arc,
            locked,
            line("graze", (-2., 1.05), (2., 1.05)),
            line("tangent", (-2., 0.), (0., 2.)),
            line("one", (-2., -2.), (0., 0.)),
        ]);
        req["board"]["vias"] = json!([{"id":"shared","net":"signal","x_mm":-1.,"y_mm":0.,
            "diameter_mm":0.6,"drill_mm":0.3,"explicit_users":["first","second"]}]);
        let base = ImmutableBase::new(&req);
        let cut = plan(&base.view(), &all_ids(&base.view()), WINDOW);
        assert_eq!(cut.removable.len(), 1);
        assert_eq!(cut.ports.len(), 1);
        assert_eq!(cut.ports[0].position, (-1., -1.));
    }
}
