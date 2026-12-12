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
const EPS: f64 = 1e-8;

#[derive(Clone)]
struct Copper {
    envelope: AABB<[f64; 2]>,
    shape: Shape,
    radius: f64,
    net: String,
    clearance: f64,
    zone: Option<usize>,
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
    keepins: Vec<Polygon>,
    track_exclusions: Vec<Polygon>,
    via_exclusions: Vec<Polygon>,
}

impl Layer {
    fn clear(&self, net: &str, a: Pt, b: Pt, r: f64, own: f64, via: bool) -> bool {
        let exclusions = if via {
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
        let area = envelope(Bounds::around(a, b, r + own + EPS));
        self.copper
            .locate_in_envelope_intersecting(&area)
            .all(|item| {
                if item.net == net {
                    return true;
                }
                let threshold = r + item.radius + (own.max(item.clearance) - EPS).max(EPS);
                match &item.shape {
                    Shape::Segment(c, d) => segment_sq(a, b, *c, *d) > threshold * threshold,
                    Shape::Area(poly) => !poly.touches(a, b, threshold),
                }
            })
    }
}

#[derive(Clone)]
pub struct World {
    layers: Vec<(i64, Layer)>,
    window: Option<Bounds>,
    outlines: Vec<Polygon>,
    cutouts: Vec<Polygon>,
    classes: HashMap<String, f64>,
    default_clearance: f64,
}

impl World {
    /// Build static board geometry. The routing session adds its selected
    /// locked and frozen tracks/vias before making the first search.
    pub fn new(request: &Value) -> Self {
        let board = &request["board"];
        let mut classes = HashMap::new();
        for class in list(&request["contract"]["net_classes"]) {
            for net in list(&class["nets"]) {
                let entry = classes.entry(label(net).to_owned()).or_insert(0.0f64);
                *entry = entry.max(num(&class["clearance_mm"]));
            }
        }
        let active = active(board);
        let mut world = Self {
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
            default_clearance: board["default_clearance_mm"].as_f64().unwrap_or(0.15),
        };
        for pad in transform_pads(request, false) {
            world.insert(&pad.net, &pad.layers, pad.shape, pad.radius, None);
        }
        for (id, region) in list(&board["geometry_regions"]).iter().enumerate() {
            let shape = Polygon::region(region);
            let mut layers = ids(&region["layer_ids"]);
            if layers.is_empty() || layers.contains(&12) {
                layers = active.clone();
            }
            match label(&region["kind"]) {
                "board_outline" => world.outlines.push(shape),
                "cutout" => world.cutouts.push(shape),
                "copper_zone" if region["is_filled"] != false => world.insert(
                    label(&region["net"]),
                    &layers,
                    Shape::Area(shape),
                    0.0,
                    Some(id),
                ),
                "keepout" | "route_keepin" => {
                    let flags = list(&region["prohibit_types"]);
                    let prohibits = |kind: &str| {
                        flags.is_empty()
                            || flags.iter().any(|flag| {
                                label(flag).eq_ignore_ascii_case(kind)
                                    || label(flag).eq_ignore_ascii_case("COPPER")
                            })
                    };
                    for (n, layer) in &mut world.layers {
                        if !layers.contains(n) {
                            continue;
                        }
                        if region["kind"] == "route_keepin" {
                            layer.keepins.push(shape.clone());
                        } else {
                            if prohibits("TRACK") {
                                layer.track_exclusions.push(shape.clone());
                            }
                            if prohibits("VIA") {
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
        world
    }

    pub fn clearance(&self, net: &str) -> f64 {
        self.classes
            .get(net)
            .copied()
            .unwrap_or(self.default_clearance)
    }

    pub fn zone(&self, net: &str, layer: i64, p: Pt) -> Option<usize> {
        let (_, layer) = self.layers.iter().find(|(l, _)| *l == layer)?;
        let area = AABB::from_point([p.0, p.1]);
        layer
            .copper
            .locate_in_envelope_intersecting(&area)
            .find_map(|item| {
                let id = item.zone?;
                match &item.shape {
                    Shape::Area(poly) if item.net == net && poly.contains(p) => Some(id),
                    _ => None,
                }
            })
    }

    fn insert(
        &mut self,
        net: &str,
        layers: &[i64],
        shape: Shape,
        radius: f64,
        zone: Option<usize>,
    ) {
        let clearance = self.clearance(net);
        let bounds = match &shape {
            Shape::Segment(a, b) => Bounds::around(*a, *b, radius + clearance),
            Shape::Area(poly) => Bounds::around(poly.bounds.0, poly.bounds.1, radius + clearance),
        };
        let item = Copper {
            envelope: envelope(bounds),
            shape,
            radius,
            net: net.into(),
            clearance,
            zone,
        };
        for (id, layer) in &mut self.layers {
            if layers.contains(id) {
                layer.copper.insert(item.clone());
            }
        }
    }
    pub fn add_track(&mut self, t: &Value) {
        for edge in track_points(t).windows(2) {
            self.insert(
                label(&t["net"]),
                &[t["layer_id"].as_i64().unwrap_or(1)],
                Shape::Segment(edge[0], edge[1]),
                num(&t["width_mm"]) * 0.5,
                None,
            );
        }
    }
    pub fn add_via(&mut self, v: &Value) {
        let p = (num(&v["x_mm"]), num(&v["y_mm"]));
        let mut layers = ids(&v["layer_ids"]);
        if layers.is_empty() {
            layers = self.layers.iter().map(|(n, _)| *n).collect();
        }
        let unused = ids(&v["unused_inner_layers"]);
        layers.retain(|l| !unused.contains(l));
        self.insert(
            label(&v["net"]),
            &layers,
            Shape::Segment(p, p),
            num(&v["diameter_mm"]) * 0.5,
            None,
        );
    }

    fn in_board(&self, a: Pt, b: Pt, r: f64) -> bool {
        !self
            .window
            .is_some_and(|bounds| !bounds.covers(Bounds::around(a, b, r)))
            && (self.outlines.is_empty() || self.outlines.iter().any(|poly| poly.covers(a, b, r)))
            && !self.cutouts.iter().any(|poly| poly.touches(a, b, r + EPS))
    }
    pub fn track(&self, net: &str, l: i64, a: Pt, b: Pt, width: f64) -> bool {
        let r = width * 0.5;
        self.in_board(a, b, r)
            && self
                .layers
                .iter()
                .find(|(id, _)| *id == l)
                .is_some_and(|(_, layer)| layer.clear(net, a, b, r, self.clearance(net), false))
    }
    pub fn via(&self, net: &str, p: Pt, diameter: f64) -> bool {
        let r = diameter * 0.5;
        let clearance = self.clearance(net);
        self.in_board(p, p, r)
            && !self.layers.is_empty()
            && self
                .layers
                .iter()
                .all(|(_, layer)| layer.clear(net, p, p, r, clearance, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::pads;
    use serde_json::json;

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
}
