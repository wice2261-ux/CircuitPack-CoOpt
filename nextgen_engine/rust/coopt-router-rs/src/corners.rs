//! Straight chamfers with a tangent fillet fallback for exposed right angles left by straight-line cleanup.
use crate::{
    geometry::{segment_distance, swept_width, track_points, Pt},
    protocol::{f, s, xy},
    smooth::distance,
    tighten::{self, Edit},
    transaction::{ImmutableBase, MutationPolicy, ObjectKind, PhysicalObject},
};
use serde_json::json;
use std::{collections::BTreeSet, time::Instant};

const EPS: f64 = 1e-4;

fn line(o: &PhysicalObject) -> bool {
    o.kind == ObjectKind::Track
        && o.policy == MutationPolicy::Replaceable
        && o.data["ownership"] == "router_generated"
        && f(&o.data["arc_angle_deg"]) == 0.
}

fn touches(o: &PhysicalObject, a: Pt, b: Pt) -> bool {
    match o.kind {
        ObjectKind::Track => track_points(&o.data)
            .windows(2)
            .any(|e| segment_distance(a, b, e[0], e[1]) <= EPS),
        ObjectKind::Via => {
            let c = xy(&o.data);
            segment_distance(a, b, c, c) <= f(&o.data["diameter_mm"]) / 2. + EPS
        }
        ObjectKind::Pad => o
            .bounds
            .intersects(crate::geometry::Bounds::around(a, b, EPS)),
        ObjectKind::Zone => false,
    }
}

fn orthogonal(u: Pt, v: Pt) -> bool {
    (u.0.abs() < 1e-8 && v.1.abs() < 1e-8) || (u.1.abs() < 1e-8 && v.0.abs() < 1e-8)
}

fn candidates(base: &ImmutableBase, net: &str, layer: i64, p: Pt) -> Vec<Edit> {
    let view = base.view();
    let same: Vec<_> = view
        .visible_objects()
        .into_iter()
        .filter(|o| o.layers.contains(&layer) && o.data["net"] == net)
        .collect();
    let mut legs = vec![];
    for &o in &same {
        if !touches(o, p, p) {
            continue;
        }
        if !line(o) || !view.explicit_users(o.id).is_empty() {
            return vec![];
        }
        let q = track_points(&o.data);
        let end = if distance(q[0], p) <= 1e-8 {
            q[1]
        } else if distance(q[1], p) <= 1e-8 {
            q[0]
        } else {
            return vec![]; // Midspan or nearly coincident junction.
        };
        legs.push((o.id, end, f(&o.data["width_mm"])));
    }
    let &[(i, a, width), (j, b, w)] = legs.as_slice() else {
        return vec![];
    };
    let (u, v) = (distance(a, p), distance(b, p));
    let short = u.min(v);
    if (width - w).abs() > 1e-8 || u.min(v) < 0.05 {
        return vec![];
    }
    let incoming = ((p.0 - a.0) / u, (p.1 - a.1) / u);
    let outgoing = ((b.0 - p.0) / v, (b.1 - p.1) / v);
    if !orthogonal(incoming, outgoing) {
        return vec![];
    }
    let angle = 90. * (incoming.0 * outgoing.1 - incoming.1 * outgoing.0).signum();
    let segment = |x: Pt, y: Pt| {
        json!({
            "net":net,"width_mm":width,"layer_id":layer,
            "start_x_mm":x.0,"start_y_mm":x.1,"end_x_mm":y.0,"end_y_mm":y.1
        })
    };
    let world = view.routing_world();
    let mut edits = vec![];
    // A clearance-legal chamfer can still fail the transaction's topology
    // check. Try all chamfers before committing any tangent fillet.
    for bevel in [true, false] {
        let mut last = f64::INFINITY;
        for setback in [0.45_f64, 0.35, 0.25, 0.20, 0.15, 0.12] {
            let r = if bevel && short <= setback && last.is_infinite() {
                short
            } else {
                setback.min(short - 0.05)
            };
            if r >= last || r < 0.05 || (!bevel && r <= width * 0.5) {
                continue;
            }
            last = r;
            if [u - r, v - r].iter().any(|&d| d > 1e-9 && d < 0.05 - 1e-9) {
                continue;
            }
            let x = if u == r {
                a
            } else {
                (p.0 - incoming.0 * r, p.1 - incoming.1 * r)
            };
            let y = if v == r {
                b
            } else {
                (p.0 + outgoing.0 * r, p.1 + outgoing.1 * r)
            };
            // An unchanged endpoint may still land inside its pad or via.
            // Never trim across a tap or change an adjoining track angle.
            if same.iter().any(|o| {
                o.id != i
                    && o.id != j
                    && ((touches(o, x, p) && (x != a || o.kind == ObjectKind::Track))
                        || (touches(o, p, y) && (y != b || o.kind == ObjectKind::Track)))
            }) {
                continue;
            }
            let mut middle = segment(x, y);
            if !bevel {
                middle["arc_angle_deg"] = angle.into();
            }
            let mut add = Vec::with_capacity(3);
            if a != x {
                add.push(segment(a, x));
            }
            add.push(middle);
            if y != b {
                add.push(segment(y, b));
            }
            if add.iter().all(|t| {
                track_points(t).windows(2).all(|e| {
                    world.validate_track(world.bind(net), layer, e[0], e[1], swept_width(t))
                })
            }) {
                edits.push(Edit {
                    cut: vec![i, j],
                    add,
                    vias: 0,
                    saved: 0.,
                });
            }
        }
    }
    edits
}

pub(crate) fn round(base: &mut ImmutableBase, targets: &BTreeSet<String>, deadline: Instant) {
    let mut vertices = vec![];
    for o in base.view().visible_objects() {
        let net = s(&o.data["net"]);
        if line(o) && targets.contains(net) {
            let ends = track_points(&o.data);
            for (p, q) in [(ends[0], ends[1]), (ends[1], ends[0])] {
                vertices.push(((net.to_owned(), o.layers[0], p), (q.0 - p.0, q.1 - p.1)));
            }
        }
    }
    vertices.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    for incident in vertices.chunk_by(|a, b| a.0 == b.0) {
        let [((net, layer, p), u), (_, v)] = incident else {
            continue;
        };
        if !orthogonal(*u, *v) {
            continue;
        }
        if Instant::now() >= deadline {
            return;
        }
        // Refresh after each successful edit: adjacent corners may share a leg.
        for edit in candidates(base, net, *layer, *p) {
            let mut tx = base.begin();
            if tighten::stage(&mut tx, &[edit]).is_ok() && tx.commit_cleanup(deadline) {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::time::Duration;

    fn corner(direction: f64, vias: &[Value], extra: Vec<Value>) -> Vec<Value> {
        let req = json!({"board":{"active_copper_layers":[1,2],"default_clearance_mm":0.05}});
        let mut tracks = vec![];
        for (x, y) in [(-1., 0.), (0., direction)] {
            tracks.push(
                json!({"net":"n","ownership":"router_generated","layer_id":1,
                "width_mm":0.2,"start_x_mm":0.,"start_y_mm":0.,"end_x_mm":x,"end_y_mm":y}),
            );
        }
        tracks.extend(extra);
        let mut base = ImmutableBase::from_routing(&req, &tracks, vias);
        round(
            &mut base,
            &["n".into()].into(),
            Instant::now() + Duration::from_secs(2),
        );
        base.view()
            .visible_objects()
            .into_iter()
            .filter(|o| o.kind == ObjectKind::Track)
            .map(|o| o.data.clone())
            .collect()
    }

    #[test]
    fn short_leg_uses_a_bevel_without_moving_the_endpoint() {
        let tracks = corner(0.12, &[], vec![]);
        assert_eq!(tracks.len(), 2);
        assert_eq!(track_points(&tracks[1]), vec![(-0.12, 0.), (0., 0.12)]);
    }

    #[test]
    fn long_legs_prefer_straight_bevel() {
        let tracks = corner(1., &[], vec![]);
        assert_eq!(tracks.len(), 3);
        assert_eq!(track_points(&tracks[1]), vec![(-0.45, 0.), (0., 0.45)]);
        assert!(tracks.iter().all(|t| t["arc_angle_deg"].is_null()));
    }

    #[test]
    fn diagonal_notch_never_gets_a_fillet() {
        let req = json!({"board":{"active_copper_layers":[1,2]}});
        let tracks = [-1., 1.].map(|x| {
            json!({"net":"n","ownership":"router_generated","layer_id":1,
            "width_mm":0.2,"start_x_mm":0.,"start_y_mm":0.,"end_x_mm":x,"end_y_mm":1.})
        });
        let base = ImmutableBase::from_routing(&req, &tracks, &[]);
        assert!(candidates(&base, "n", 1, (0., 0.)).is_empty());
    }

    #[test]
    fn blocked_bevels_fall_back_to_signed_tangent_quarters() {
        for dir in [-1., 1.] {
            // Required separation 0.175. Both original legs clear, but even
            // the smallest 0.12 chamfer passes within 0.169 of the obstacle.
            let obstacle = json!({"net":"other","layer_id":1,"width_mm":0.05,
                "start_x_mm":-0.179,"start_y_mm":0.179*dir,"end_x_mm":-0.25,"end_y_mm":0.25*dir});
            let tracks: Vec<_> = corner(dir, &[], vec![obstacle])
                .into_iter()
                .filter(|t| t["net"] == "n")
                .collect();
            assert_eq!(tracks.len(), 3);
            let arc = &tracks[1];
            assert_eq!(f(&arc["arc_angle_deg"]), dir * 90.);
            let pts = track_points(arc);
            assert_eq!(pts[0], track_points(&tracks[0])[1]);
            assert_eq!(pts.last(), Some(&track_points(&tracks[2])[0]));
            assert!(pts.len() > 2);
            let r = -pts[0].0;
            assert!(r > 0.1);
            assert!(pts
                .iter()
                .all(|&p| (distance(p, (-r, dir * r)) - r).abs() < 1e-8));
        }
    }

    #[test]
    fn no_rounding_at_via_or_tee() {
        let via = json!({"net":"n","layer_ids":[1,2],"x_mm":0.,"y_mm":0.,
                         "diameter_mm":0.6,"drill_mm":0.3});
        assert_eq!(corner(1., &[via], vec![]).len(), 2);
        let tee = json!({"net":"n","layer_id":1,"width_mm":0.2,
            "start_x_mm":-0.1,"start_y_mm":0.,"end_x_mm":-0.1,"end_y_mm":-1.});
        assert_eq!(corner(1., &[], vec![tee]).len(), 3);
    }
}
