//! Certified land access in board coordinates. The signed distance functions
//! are 1-Lipschitz, so the half-diagonal bounds both axes of writeback error.
use crate::{
    clearance::World,
    geometry::{segment_distance, Bounds, Pad, Pt, Shape},
    protocol::{PhysicalState, Rule},
    smooth::distance,
    views::{classify, uncertainty, WRITEBACK_ERROR_MM},
};

pub(crate) fn quality(p: &Pad, q: Pt, width: f64) -> bool {
    let error = WRITEBACK_ERROR_MM * std::f64::consts::SQRT_2;
    let gap = match &p.shape {
        Shape::Segment(a, b) => segment_distance(*a, *b, q, q),
        Shape::Area(poly) => poly.signed_distance(q),
    } - p.radius
        + error;
    let r = width * 0.5;
    let bound = uncertainty(p.tessellation_radius, false) + uncertainty(r, false);
    let neck = (0.45 * width).min(0.08);
    // A tap buried in a hole has no supporting copper. Require a local
    // copper patch between the trace centre and any internal cutout.
    !p.drill
        .as_ref()
        .is_some_and(|hole| hole.violates(q, q, error + neck * 0.5))
        && (gap <= -r || r - gap >= neck)
        && classify(gap - r, bound) == PhysicalState::CertainContact
}

pub(crate) fn contacts(p: &Pad, w: &World, rule: Rule) -> Vec<Pt> {
    contacts_with_clearance(p, w, rule, w.clearance(&p.net))
}

pub(crate) fn contacts_with_clearance(p: &Pad, w: &World, rule: Rule, gap: f64) -> Vec<Pt> {
    let net = w.bind(&p.net);
    let mut points = Vec::new();
    let add = |points: &mut Vec<Pt>, q: Pt| {
        let q = ((q.0 * 1000.).round() / 1000., (q.1 * 1000.).round() / 1000.);
        if !points.contains(&q)
            && quality(p, q, rule.width)
            && p.layers
                .iter()
                .any(|&l| w.validate_track_with_clearance(net, l, q, q, rule.width, gap))
        {
            points.push(q);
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
        let extra = p.radius + (rule.width * 0.5 - (rule.width * 0.45).min(0.08) - 0.002).max(0.);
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
    // Keep directional coverage on highly tessellated ellipses and profiles.
    if points.len() > 17 {
        let mut chosen = vec![points[0]];
        for i in 0..16 {
            let (y, x) = (i as f64 * std::f64::consts::PI / 8.).sin_cos();
            let score = |a: Pt| a.0 * x + a.1 * y;
            let q = *points
                .iter()
                .max_by(|&&a, &&b| score(a).total_cmp(&score(b)))
                .unwrap();
            if !chosen.contains(&q) {
                chosen.push(q)
            }
        }
        return chosen;
    }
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
            assert!(points.iter().all(|&q| quality(p, q, 0.2)));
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
            .all(|&q| quality(p, q, 0.4) && (2.149..2.171).contains(&q.1)));
    }

    #[test]
    fn rejects_tangent_and_marginal_neck() {
        let req = json!({"board":{"components":[{"pads":[{"width_mm":1.,"height_mm":1.}]}]}});
        let p = &crate::geometry::pads(&req)[0];
        assert!(quality(p, (0.519, 0.), 0.2));
        assert!(!quality(p, (0.52, 0.), 0.2));
        assert!(!quality(p, (0.6, 0.), 0.2));
    }
}
