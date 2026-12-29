//! Certified land access in board coordinates.
use crate::{
    clearance::World,
    geometry::{segment_distance, Bounds, Pad, Pt, Shape},
    protocol::{PhysicalState, Rule},
    smooth::distance,
    views::{classify, uncertainty},
};

pub(crate) fn gap(p: &Pad, q: Pt) -> f64 {
    let d = match &p.shape {
        Shape::Segment(a, b) => segment_distance(*a, *b, q, q),
        Shape::Area(poly) => poly.signed_distance(q),
    };
    d - p.radius
}

pub(crate) fn quality_hard(p: &Pad, q: Pt, width: f64) -> bool {
    let r = width * 0.5;
    let bound = uncertainty(p.tessellation_radius, false) + uncertainty(r, false);
    !p.drill.as_ref().is_some_and(|hole| hole.violates(q, q, 0.))
        && classify(gap(p, q) - r, bound) == PhysicalState::CertainContact
}

// The signed distance at the centre equals half the narrow dimension for
// rotated rectangles, rounded rectangles and capsules. On irregular lands
// without a usable nominal centre, target the full inset where possible.
pub(crate) fn inset(p: &Pad) -> f64 {
    let depth = -gap(p, p.p);
    if depth > 0. {
        (depth * 0.5).min(0.05)
    } else {
        0.05
    }
}

// Rank only after hard contact and clearance validation.
fn quality_preferred(p: &Pad, q: Pt) -> bool {
    gap(p, q) <= -inset(p) + 1e-9
}

pub(crate) fn contacts(p: &Pad, w: &World, rule: Rule) -> Vec<Pt> {
    contacts_with_clearance(p, w, rule, w.clearance(&p.net))
}

pub(crate) fn contacts_with_clearance(p: &Pad, w: &World, rule: Rule, gap: f64) -> Vec<Pt> {
    let net = w.bind(&p.net);
    let mut points = Vec::new();
    let add = |points: &mut Vec<Pt>, q: Pt| {
        let rounded = ((q.0 * 1000.).round() / 1000., (q.1 * 1000.).round() / 1000.);
        // Preserve the true board-space centre, including transformed lands
        // between grid points. Use quantization only as a fallback there.
        for candidate in if q == p.p { [q, rounded] } else { [rounded, q] } {
            if points.contains(&candidate) {
                break;
            }
            if quality_hard(p, candidate, rule.width)
                && p.layers.iter().any(|&l| {
                    w.validate_track_with_clearance(net, l, candidate, candidate, rule.width, gap)
                })
            {
                points.push(candidate);
                break;
            }
            if rounded == q {
                break;
            }
        }
    };
    add(&mut points, p.p);
    let mut radial = |q: Pt| {
        add(&mut points, q);
        add(&mut points, ((q.0 + p.p.0) * 0.5, (q.1 + p.p.1) * 0.5));
    };
    match &p.shape {
        Shape::Segment(a, b) => {
            let len = distance(*a, *b);
            let (x, y) = if len > 0. {
                ((b.0 - a.0) / len, (b.1 - a.1) / len)
            } else {
                (1., 0.)
            };
            for i in 0..8 {
                let (s, c) = (std::f64::consts::FRAC_PI_4 * i as f64).sin_cos();
                let t = if c.abs() < 1e-10 {
                    0.
                } else {
                    0.5 * len * c.signum()
                };
                radial((
                    p.p.0 + x * t + p.radius * (x * c - y * s),
                    p.p.1 + y * t + p.radius * (y * c + x * s),
                ));
            }
        }
        Shape::Area(poly) => {
            // Long edges first, with true normals even on rotated lands.
            let mut edges = poly.edges.clone();
            edges.sort_by(|&(a, b), &(c, d)| distance(c, d).total_cmp(&distance(a, b)));
            for &(a, b) in &edges {
                let len = distance(a, b);
                if len < 1e-10 {
                    continue;
                }
                let normal = ((b.1 - a.1) / len, (a.0 - b.0) / len);
                let mid = ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5);
                let offset = |d: f64| (mid.0 + d * normal.0, mid.1 + d * normal.1);
                let sign = if poly.contains(offset(1e-7)) { -1. } else { 1. };
                radial(offset(sign * p.radius));
                if poly.edges.len() > 4 {
                    // Concave polygons may have their nominal centre outside.
                    radial(offset(-sign * rule.width * 0.5));
                }
            }
        }
    }
    // Wide traces can have a valid off-centre landing between all sampled
    // normals, or just outside the edge with a certified overlap. Search in
    // pad-local bounds only if the cheap contacts were all rejected.
    if points.is_empty() {
        let extra = p.radius + rule.width * 0.5;
        let Bounds((x, y), (u, v)) = match &p.shape {
            Shape::Segment(a, b) => Bounds::around(*a, *b, extra),
            Shape::Area(poly) => Bounds::around(poly.bounds.0, poly.bounds.1, extra),
        };
        let count = |size: f64| ((size / 0.04).ceil() as usize).clamp(4, 20);
        let (nx, ny) = (count(u - x), count(v - y));
        for i in 0..=nx {
            for j in 0..=ny {
                add(
                    &mut points,
                    (
                        x + (u - x) * i as f64 / nx as f64,
                        y + (v - y) * j as f64 / ny as f64,
                    ),
                );
            }
        }
    }
    points.sort_by(|&a, &b| {
        (b == p.p)
            .cmp(&(a == p.p))
            .then_with(|| quality_preferred(p, b).cmp(&quality_preferred(p, a)))
            .then_with(|| distance(p.p, a).total_cmp(&distance(p.p, b)))
    });
    points
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn rotated_lands_and_concave_polygons_survive_rounding() {
        for shape in ["RECT", "ROUNDRECT", "OVAL", "CIRCLE", "POLY"] {
            let mut pad = json!({"net":"n","shape":shape,"width_mm":1.,"height_mm":if shape=="CIRCLE" {1.} else {0.4},"angle_deg":33.});
            if shape == "ROUNDRECT" {
                pad["corner_radius_mm"] = json!(0.1)
            }
            if shape == "POLY" {
                pad["custom_outline_mm"] = json!([
                    [1., 1.],
                    [2., 1.],
                    [2., 1.4],
                    [1.4, 1.4],
                    [1.4, 2.],
                    [1., 2.]
                ])
            }
            let req = json!({"board":{"components":[{"pads":[pad]}]}});
            let p = &crate::geometry::pads(&req)[0];
            let points = contacts(p, &World::new(&req), crate::protocol::rule(&req, "n"));
            assert!(points.len() >= 3, "{shape}");
            assert!(points.iter().all(|&q| quality_hard(p, q, 0.2)));
            if shape == "POLY" {
                assert!(!points.contains(&p.p))
            }
        }
    }
    #[test]
    fn wide_trace_can_land_between_edge_and_midpoint_without_grid_seed() {
        let req = json!({"board":{"active_copper_layers":[1],"default_track_width_mm":0.4,
            "components":[{"x_mm":2.,"y_mm":2.,"pads":[{"layer_id":1,"net":"signal","width_mm":0.4,"height_mm":0.4}]}]}});
        let p = &crate::geometry::pads(&req)[0];
        let mut w = World::new(&req);
        for (id, y) in [("lower", 1.70), ("upper", 2.62)] {
            w.add_track(&json!({"id":id,"net":id,"layer_id":1,"width_mm":0.2,
                "start_x_mm":1.,"start_y_mm":y,"end_x_mm":3.,"end_y_mm":y}));
        }
        let landings = contacts(p, &w, crate::protocol::rule(&req, "signal"));
        assert!(!landings.is_empty());
        assert!(landings
            .iter()
            .all(|&q| quality_hard(p, q, 0.4) && (2.149..2.171).contains(&q.1)));
    }

    #[test]
    fn shallow_certified_contact_is_legal_but_not_preferred() {
        let req = json!({"board":{"components":[{"pads":[{"width_mm":1.,"height_mm":1.}]}]}});
        let p = &crate::geometry::pads(&req)[0];
        assert!(quality_hard(p, (0.519, 0.), 0.2));
        assert!(!quality_preferred(p, (0.519, 0.)));
        assert!(!quality_preferred(p, (0.451, 0.)));
        assert!(quality_preferred(p, (0.45, 0.)));
        assert!(quality_hard(p, (0.5987, 0.), 0.2));
        assert!(!quality_preferred(p, (0.5987, 0.)));
        assert!(!quality_hard(p, (0.5995, 0.), 0.2));
        assert!(!quality_hard(p, (0.61, 0.), 0.2));
        assert!(!quality_hard(p, (0.6, 0.), 0.2));
    }
    #[test]
    fn unquantized_center_ranks_first() {
        let req = json!({"board":{"components":[{"x_mm":1.0004,"pads":[{"net":"n","width_mm":1.,"height_mm":1.}]}]}});
        let p = &crate::geometry::pads(&req)[0];
        let points = contacts(p, &World::new(&req), crate::protocol::rule(&req, "n"));
        assert_eq!(points[0], p.p);
    }

    #[test]
    fn exact_landing_survives_rounding_outside_window() {
        let req = json!({"board":{"components":[{"x_mm":1.0004,"pads":[{"net":"n","width_mm":1.,"height_mm":1.}]}]}});
        let p = &crate::geometry::pads(&req)[0];
        let mut w = World::new(&req);
        w.set_window(Some(Bounds((1.0003, -1.), (2., 1.))));
        let points = contacts(p, &w, crate::protocol::rule(&req, "n"));
        assert!(points.contains(&p.p));
        assert!(!points.contains(&(1., 0.)));
    }

    #[test]
    fn tight_neighbor_pads_admit_only_narrow_landing() {
        let req = json!({"board":{"active_copper_layers":[1],"components":[{"pads":[
            {"net":"n","width_mm":0.2,"height_mm":0.2},
            {"net":"g","rel_y_mm":0.43,"width_mm":0.8,"height_mm":0.2},
            {"net":"g","rel_y_mm":-0.43,"width_mm":0.8,"height_mm":0.2}]}]}});
        let p = &crate::geometry::pads(&req)[0];
        let w = World::new(&req);
        let rule = crate::protocol::rule(&req, "n");
        assert!(contacts(p, &w, Rule { width: 0.4, ..rule }).is_empty());
        assert!(!contacts(p, &w, Rule { width: 0.2, ..rule }).is_empty());
    }

    #[test]
    fn tessellated_pad_retains_all_legal_samples() {
        let poly: Vec<_> = (0..32)
            .map(|i| (i as f64 * std::f64::consts::PI / 16.).sin_cos())
            .collect();
        let req = json!({"board":{"components":[{"pads":[{"net":"n","shape":"POLY","width_mm":2.,"height_mm":2.,"custom_outline_mm":poly}]}]}});
        let p = &crate::geometry::pads(&req)[0];
        let points = contacts(p, &World::new(&req), crate::protocol::rule(&req, "n"));
        assert!(points.len() > 17);
    }

    #[test]
    fn drill_cavity_has_no_landing() {
        let req = json!({"board":{"components":[{"pads":[{"width_mm":1.,"height_mm":1.,"hole_mm":0.5}]}]}});
        let p = &crate::geometry::pads(&req)[0];
        assert!(!quality_hard(p, p.p, 0.2));
        assert!(quality_hard(p, (0.35, 0.), 0.2));
    }
}
