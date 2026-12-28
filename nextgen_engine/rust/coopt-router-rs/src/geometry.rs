//! Physical copper in board coordinates. A round stroke is a segment plus a
//! disk, so segment distance tests include both end caps without tessellation.
use serde_json::Value;
use std::f64::consts::{FRAC_PI_2, TAU};

pub type Pt = (f64, f64);

pub(crate) fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
pub(crate) fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_default()
}
pub(crate) fn label(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}
pub(crate) fn ids(v: &Value) -> Vec<i64> {
    list(v).iter().filter_map(Value::as_i64).collect()
}
pub(crate) fn active(board: &Value) -> Vec<i64> {
    if board["active_copper_layers"].is_null() {
        vec![1, 2]
    } else {
        ids(&board["active_copper_layers"])
    }
}

fn point_segment_sq(p: Pt, a: Pt, b: Pt) -> f64 {
    let (x, y) = (b.0 - a.0, b.1 - a.1);
    let (u, v) = (p.0 - a.0, p.1 - a.1);
    let t = u * x + v * y;
    if t <= 0.0 {
        return u * u + v * v;
    }
    let norm = x * x + y * y;
    if t >= norm {
        return (u - x).powi(2) + (v - y).powi(2);
    }
    (u * y - v * x).powi(2) / norm
}

fn cross(a: Pt, b: Pt, c: Pt) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

pub(crate) fn segment_sq(a: Pt, b: Pt, c: Pt, d: Pt) -> f64 {
    if a == b {
        return point_segment_sq(a, c, d);
    }
    if c == d {
        return point_segment_sq(c, a, b);
    }
    if cross(a, b, c) * cross(a, b, d) < 0.0 && cross(c, d, a) * cross(c, d, b) < 0.0 {
        return 0.0;
    }
    point_segment_sq(a, c, d)
        .min(point_segment_sq(b, c, d))
        .min(point_segment_sq(c, a, b))
        .min(point_segment_sq(d, a, b))
}

pub fn segment_distance(a: Pt, b: Pt, c: Pt, d: Pt) -> f64 {
    segment_sq(a, b, c, d).sqrt()
}

fn points(ring: &Value) -> Vec<Pt> {
    list(ring)
        .iter()
        .map(|p| (num(&p[0]), num(&p[1])))
        .collect()
}

#[derive(Debug, Clone, Copy)]
pub struct Bounds(pub Pt, pub Pt);

impl Bounds {
    pub fn parse(v: &Value) -> Self {
        Self(
            (num(&v["min_x_mm"]), num(&v["min_y_mm"])),
            (num(&v["max_x_mm"]), num(&v["max_y_mm"])),
        )
    }
    pub fn around(a: Pt, b: Pt, r: f64) -> Self {
        Self(
            (a.0.min(b.0) - r, a.1.min(b.1) - r),
            (a.0.max(b.0) + r, a.1.max(b.1) + r),
        )
    }
    pub fn covers(self, other: Self) -> bool {
        let Self((x, y), (u, v)) = self;
        let Self((a, b), (c, d)) = other;
        x <= a && y <= b && u >= c && v >= d
    }
    pub fn intersects(self, other: Self) -> bool {
        let Self((x, y), (u, v)) = self;
        let Self((a, b), (c, d)) = other;
        x <= c && y <= d && u >= a && v >= b
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Polygon {
    pub bounds: Bounds,
    pub(crate) edges: Vec<(Pt, Pt)>,
    interior: Option<Bounds>,
}

impl Polygon {
    pub(crate) fn new(rings: impl IntoIterator<Item = Vec<Pt>>) -> Self {
        let mut edges = vec![];
        let (mut x, mut y, mut u, mut v) = (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        );
        for ring in rings {
            for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                x = x.min(a.0);
                y = y.min(a.1);
                u = u.max(a.0);
                v = v.max(a.1);
                if a != b {
                    edges.push((a, b));
                }
            }
        }
        Self {
            bounds: Bounds((x, y), (u, v)),
            edges,
            interior: None,
        }
    }
    pub fn region(region: &Value) -> Self {
        let mut poly = Self::new(
            std::iter::once(points(&region["outer_ring_mm"]))
                .chain(list(&region["holes_mm"]).iter().map(points)),
        );
        // Interior fast path for rectangular and rounded boards. Prove the
        // rectangle has no boundary (including hole edges) before using it.
        let Bounds((x, y), (u, v)) = poly.bounds;
        if poly.contains(((x + u) * 0.5, (y + v) * 0.5)) {
            for fraction in [1e-9, 0.01, 0.03, 0.08, 0.2, 0.4] {
                let (dx, dy) = ((u - x) * fraction, (v - y) * fraction);
                let inner = Bounds((x + dx, y + dy), (u - dx, v - dy));
                if poly
                    .edges
                    .iter()
                    .all(|&(a, b)| !inner.intersects(Bounds::around(a, b, 0.0)))
                {
                    poly.interior = Some(inner);
                    break;
                }
            }
        }
        poly
    }
    pub fn signed_distance(&self, p: Pt) -> f64 {
        let d = self
            .edges
            .iter()
            .map(|&(a, b)| point_segment_sq(p, a, b))
            .fold(f64::INFINITY, f64::min)
            .sqrt();
        if self.contains(p) {
            -d
        } else {
            d
        }
    }
    pub fn contains(&self, p: Pt) -> bool {
        let mut inside = false;
        for &(a, b) in &self.edges {
            if (a.1 > p.1) != (b.1 > p.1) && p.0 < a.0 + (p.1 - a.1) * (b.0 - a.0) / (b.1 - a.1) {
                inside = !inside;
            }
        }
        inside
    }
    pub fn covers(&self, a: Pt, b: Pt, r: f64) -> bool {
        let bounds = Bounds::around(a, b, r);
        self.interior.is_some_and(|area| area.covers(bounds))
            || (self.bounds.covers(bounds)
                && self.contains(a)
                && self
                    .edges
                    .iter()
                    .all(|&(c, d)| segment_sq(a, b, c, d) >= r * r))
    }
    pub fn touches(&self, a: Pt, b: Pt, r: f64) -> bool {
        self.bounds.intersects(Bounds::around(a, b, r))
            && (self.contains(a)
                || self
                    .edges
                    .iter()
                    .any(|&(c, d)| segment_sq(a, b, c, d) <= r * r))
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Shape {
    Segment(Pt, Pt),
    Area(Polygon),
}

#[derive(Debug, Clone)]
pub(crate) enum DrillShape {
    Circle(Pt, f64),
    Slot(Pt, Pt, f64),
    Profile(Polygon),
}

impl DrillShape {
    pub fn bounds(&self) -> Bounds {
        match *self {
            Self::Circle(a, r) => Bounds::around(a, a, r),
            Self::Slot(a, b, r) => Bounds::around(a, b, r),
            Self::Profile(ref poly) => poly.bounds,
        }
    }
    pub fn violates(&self, a: Pt, b: Pt, r: f64) -> bool {
        match *self {
            Self::Circle(p, d) => segment_sq(a, b, p, p) < (r + d - 1e-12).powi(2),
            Self::Slot(u, v, d) => segment_sq(a, b, u, v) < (r + d - 1e-12).powi(2),
            Self::Profile(ref poly) => poly.touches(a, b, (r - 1e-12).max(0.)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Pad {
    pub(crate) drill: Option<DrillShape>,
    pub plated: bool,
    pub smd: bool,
    pub mask: Option<f64>,
    pub via_in_pad: Option<bool>,
    pub id: String,
    pub number: String,
    pub comp: String,
    pub designator: String,
    pub net: String,
    pub p: Pt,
    pub layers: Vec<i64>,
    pub(crate) shape: Shape,
    pub(crate) radius: f64,
    pub(crate) tessellation_radius: f64,
}

fn rotate((x, y): Pt, (sin, cos): Pt) -> Pt {
    (x * cos - y * sin, x * sin + y * cos)
}

pub fn pads(req: &Value) -> Vec<Pad> {
    transform_pads(req, true)
}

pub(crate) fn transform_pads(req: &Value, terminals: bool) -> Vec<Pad> {
    let board = &req["board"];
    let active = active(board);
    let mut result = vec![];
    for comp in list(&board["components"]) {
        let pose = list(&req["placement"]["poses"])
            .iter()
            .find(|p| p["comp_id"] == comp["id"])
            .unwrap_or(comp);
        let bottom = pose["layer"] == "BOTTOM";
        let flip = bottom != (comp["layer"] == "BOTTOM");
        let angle = num(&pose["angle_deg"]).to_radians().sin_cos();
        let world = |(x, y): Pt| {
            let (u, v) = rotate((if bottom { -x } else { x }, y), angle);
            (u + num(&pose["x_mm"]), v + num(&pose["y_mm"]))
        };
        for pad in list(&comp["pads"]) {
            let offset = (
                num(&pad["rel_x_mm"]) + num(&pad["copper_offset_x_mm"]),
                num(&pad["rel_y_mm"]) + num(&pad["copper_offset_y_mm"]),
            );
            let p = world(offset);
            let alpha = num(&pad["angle_deg"]).to_radians().sin_cos();
            let transform = |q| {
                let (x, y) = rotate(q, alpha);
                world((offset.0 + x, offset.1 + y))
            };
            // Hole offsets are in hole-local coordinates, independent of copper offsets.
            let beta = num(&pad["hole_angle_deg"]).to_radians().sin_cos();
            let hole_point = |x: f64, y: f64| {
                let (dx, dy) = rotate(
                    rotate(
                        (
                            x + num(&pad["hole_offset_x_mm"]),
                            y + num(&pad["hole_offset_y_mm"]),
                        ),
                        beta,
                    ),
                    alpha,
                );
                world((num(&pad["rel_x_mm"]) + dx, num(&pad["rel_y_mm"]) + dy))
            };
            let mut width = num(&pad["hole_width_mm"]);
            if width <= 0. {
                width = num(&pad["hole_mm"]);
            }
            let height = num(&pad["hole_height_mm"]);
            let drill = if pad["hole_shape"] == "POLY" && list(&pad["hole_outline_mm"]).len() >= 3 {
                Some(DrillShape::Profile(Polygon::new([points(
                    &pad["hole_outline_mm"],
                )
                .into_iter()
                .map(|(x, y)| hole_point(x, y))
                .collect()])))
            } else if pad["hole_shape"] == "SLOT" {
                if width <= 0. || height <= 0. {
                    None
                } else {
                    let r = width.min(height) * 0.5;
                    let (x, y) = (width * 0.5 - r, height * 0.5 - r);
                    Some(DrillShape::Slot(hole_point(-x, -y), hole_point(x, y), r))
                }
            } else if width > 0. {
                Some(DrillShape::Circle(hole_point(0., 0.), width * 0.5))
            } else {
                None
            };
            let mut layers = ids(&pad["layer_ids"]);
            if layers.is_empty() {
                let layer = pad["layer_id"].as_i64().unwrap_or(1);
                layers =
                    if pad["is_through_hole"] == true || matches!(layer, 0 | 12) || drill.is_some()
                    {
                        active.clone()
                    } else {
                        vec![layer]
                    };
            }
            if flip {
                for l in &mut layers {
                    if matches!(*l, 1 | 2) {
                        *l = 3 - *l;
                    }
                }
            }
            let unused = ids(&pad["unused_inner_layers"]);
            layers = active
                .iter()
                .copied()
                .filter(|l| layers.contains(l) && !unused.contains(l))
                .collect();
            // An unplated hole cannot connect its lands across layers. Keep
            // all lands in the R-tree, but choose one as a route terminal.
            if terminals && pad["plated"] == false {
                layers.truncate(1);
            }
            let (w, h) = (num(&pad["width_mm"]) * 0.5, num(&pad["height_mm"]) * 0.5);
            let custom = points(&pad["custom_outline_mm"]);
            let (shape, radius) = if !custom.is_empty() {
                (
                    Shape::Area(Polygon::new([custom.into_iter().map(transform).collect()])),
                    0.0,
                )
            } else if w == 0.0 || h == 0.0 {
                layers.clear();
                (Shape::Segment(p, p), 0.0)
            } else {
                let kind = label(&pad["shape"]).to_ascii_uppercase();
                match kind.as_str() {
                    "ELLIPSE" | "CIRCLE" if w != h => {
                        let ring = (0..128)
                            .map(|i| {
                                let (s, c) = (TAU * (i as f64) / 128.0).sin_cos();
                                transform((w * c, h * s))
                            })
                            .collect();
                        (Shape::Area(Polygon::new([ring])), 0.0)
                    }
                    _ => {
                        let radius = match kind.as_str() {
                            "ELLIPSE" | "CIRCLE" | "OVAL" | "ROUND" | "CAPSULE" | "OBLONG" => {
                                w.min(h)
                            }
                            _ => num(&pad["corner_radius_mm"]).min(w).min(h),
                        };
                        let (x, y) = (w - radius, h - radius);
                        let shape = if x == 0.0 || y == 0.0 {
                            Shape::Segment(transform((-x, -y)), transform((x, y)))
                        } else {
                            Shape::Area(Polygon::new([vec![(-x, -y), (x, -y), (x, y), (-x, y)]
                                .into_iter()
                                .map(transform)
                                .collect()]))
                        };
                        (shape, radius)
                    }
                }
            };
            result.push(Pad {
                tessellation_radius: if matches!(
                    label(&pad["shape"]).to_ascii_uppercase().as_str(),
                    "ELLIPSE" | "CIRCLE" | "OVAL" | "ROUND" | "CAPSULE" | "OBLONG"
                ) {
                    w.max(h)
                } else {
                    radius
                },
                smd: drill.is_none() && pad["is_through_hole"] != true,
                drill,
                plated: pad["plated"] != false,
                mask: pad["solder_mask_expansion_mm"].as_f64(),
                via_in_pad: pad["allow_via_in_pad"].as_bool(),
                id: label(&pad["pad_id"]).into(),
                number: label(&pad["pad_number"]).into(),
                comp: label(&comp["id"]).into(),
                designator: label(&comp["designator"]).into(),
                net: label(&pad["net"]).into(),
                p,
                layers,
                shape,
                radius,
            });
        }
    }
    result
}

/// Maximum sagitta of an arc chord. Expand the swept radius by this amount
/// for clearance (including the physical board edge), never for connectivity.
pub(crate) const ARC_ERROR_MM: f64 = 0.0005;

pub(crate) fn swept_width(t: &Value) -> f64 {
    let width = num(&t["width_mm"]);
    if num(&t["arc_angle_deg"]) == 0. {
        width
    } else {
        width + 2. * ARC_ERROR_MM
    }
}

/// Match the auditor's signed circular arc sampling, including axis extrema.
pub fn track_points(t: &Value) -> Vec<Pt> {
    let a = (num(&t["start_x_mm"]), num(&t["start_y_mm"]));
    let b = (num(&t["end_x_mm"]), num(&t["end_y_mm"]));
    let sweep = num(&t["arc_angle_deg"]).to_radians();
    if sweep == 0.0 || a == b {
        return vec![a, b];
    }
    let k = 0.5 / (sweep * 0.5).tan();
    let center = (
        (a.0 + b.0) * 0.5 - (b.1 - a.1) * k,
        (a.1 + b.1) * 0.5 + (b.0 - a.0) * k,
    );
    let start = (a.1 - center.1).atan2(a.0 - center.0);
    let r = (a.0 - center.0).hypot(a.1 - center.1);
    let step = FRAC_PI_2.min(4.0 * (ARC_ERROR_MM / (2.0 * r)).min(0.5).sqrt().asin());
    let n = (sweep.abs() / step).ceil() as usize;
    let mut offsets: Vec<_> = (1..n).map(|i| sweep.abs() * i as f64 / n as f64).collect();
    for i in 0..4 {
        let angle = (sweep.signum() * (i as f64 * FRAC_PI_2 - start)).rem_euclid(TAU);
        if angle > 1e-12 && angle < sweep.abs() - 1e-12 {
            offsets.push(angle);
        }
    }
    offsets.sort_by(f64::total_cmp);
    let mut points = vec![a];
    for offset in offsets {
        let (s, c) = (start + offset * sweep.signum()).sin_cos();
        points.push((center.0 + r * c, center.1 + r * s));
    }
    points.push(b);
    points
}
