//! Conservative pour witnesses. Only fully swept, orthogonal grid edges
//! certify connectivity. A polygon or a pair of nearby centers alone cannot.
use crate::{
    clearance::{prohibits, World},
    geometry::{ids, label, list, Bounds, DrillShape, Polygon, Pt, Shape},
    protocol::{on_layer, rule},
};
use rstar::{RTree, RTreeObject, AABB};
use serde_json::Value;
use std::collections::VecDeque;

#[derive(Clone)]
pub(crate) struct PlanePour {
    pub layer: i64,
    pub net: String,
    regions: Vec<Polygon>,
}

fn intent(v: &Value) -> bool {
    v["kind"] == "copper_zone"
        && v["feature_role"] == "pour_intent"
        && !label(&v["net"]).trim().is_empty()
}

pub(crate) fn enabled(req: &Value) -> bool {
    matches!(
        label(&req["pour_realization_mode"]),
        "conservative_preview" | "native_verified"
    )
}

pub(crate) fn plane_pours(req: &Value, w: &World, layers: &[i64]) -> Vec<PlanePour> {
    let mut result = Vec::new();
    if !enabled(req) {
        return result;
    }
    let board = &req["board"];
    for &layer in layers {
        let mut groups: Vec<PlanePour> = vec![];
        for r in list(&board["geometry_regions"])
            .iter()
            .filter(|r| intent(r) && ids(&r["layer_ids"]).contains(&layer))
        {
            let net = label(&r["net"]);
            if let Some(group) = groups.iter_mut().find(|g| g.net == net) {
                group.regions.push(Polygon::region(r));
            } else {
                groups.push(PlanePour {
                    net: net.into(),
                    layer,
                    regions: vec![Polygon::region(r)],
                });
            }
        }
        let single_inner = groups.len() == 1
            && list(&board["layer_stack"])
                .iter()
                .any(|s| s["layer_id"] == layer && s["side"] == "INNER");
        for g in groups {
            let policy = list(&board["layer_operation_policies"])
                .iter()
                .chain(list(&req["contract"]["layer_policies"]))
                .rev()
                .find(|op| {
                    op["layer_id"] == layer
                        && op["region_bbox"].is_null()
                        && (list(&op["net_filter"]).is_empty()
                            || list(&op["net_filter"]).iter().any(|v| v == g.net.as_str()))
                });
            if w.allows_drill_through(&g.net, layer)
                && policy.is_some_and(|op| {
                    op["attach_to_copper"] != "forbid"
                        && (!w.route_layer(&g.net, layer)
                            || (single_inner && op["route_track"] == "prefer_avoid"))
                })
            {
                result.push(g);
            }
        }
    }
    result
}

// Circle, capsule and polygon distances apply equally to cuts and copper.
struct Obstacle {
    shape: DrillShape,
    gap: f64,
}
impl RTreeObject for Obstacle {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        let Bounds((x, y), (u, v)) = self.shape.bounds();
        AABB::from_corners([x - self.gap, y - self.gap], [u + self.gap, v + self.gap])
    }
}

struct Grid {
    pour: PlanePour,
    outlines: Vec<Polygon>,
    obstacles: RTree<Obstacle>,
    margin: f64,
    origin: Pt,
    pitch: Pt,
    cell_mm: f64,
    cols: usize,
    rows: usize,
    labels: Vec<usize>,
    islands_count: usize,
}

impl Grid {
    fn new(req: &Value, world: &World, pour: &PlanePour) -> Self {
        let net = &pour.net;
        let layer = pour.layer;
        let margin = (rule(req, net).width * 0.5).max(0.075);
        let mut bounds = pour.regions[0].bounds;
        for poly in &pour.regions {
            let Bounds((a, b), (c, d)) = bounds;
            let Bounds((x, y), (u, v)) = poly.bounds;
            bounds = Bounds((x.min(a), y.min(b)), (c.max(u), d.max(v)));
        }
        let Bounds((x, y), (u, v)) = bounds;
        let span = (u - x).max(v - y);
        let step = (span / 220.).clamp(0.20, 0.35);
        let cols = (((u - x) / step).ceil() as usize).min(260);
        let rows = (((v - y) / step).ceil() as usize).min(260);
        // Spread capped samples over the whole extent. Longer edges still
        // need a continuous swept witness, and land reach stays unscaled.
        let pitch = (step.max((u - x) / 260.), step.max((v - y) / 260.));
        let mut obstacles = vec![];
        let own = world.clearance(net);
        for (_, other, shape, radius, gap, _) in
            world.local_copper(layer, Bounds::around((x, y), (u, v), own + margin))
        {
            if other == net {
                continue;
            }
            let shape = match shape {
                Shape::Area(poly) => DrillShape::Profile(poly.clone()),
                Shape::Segment(a, b) => DrillShape::Slot(*a, *b, 0.),
            };
            obstacles.push(Obstacle {
                shape,
                gap: radius + gap.max(own).max(world.clearance(other)),
            });
        }
        for (shape, antipad) in world.pour_drills(layer, net) {
            let gap = match &shape {
                DrillShape::Circle(_, radius) => world.hole_copper().max(antipad - radius),
                _ => world.hole_copper(),
            };
            obstacles.push(Obstacle { shape, gap });
        }
        for poly in &world.cutouts {
            obstacles.push(Obstacle {
                shape: DrillShape::Profile(poly.clone()),
                gap: 0.,
            });
        }
        for region in list(&req["board"]["geometry_regions"]) {
            let flags = list(&region["prohibit_types"]);
            if !on_layer(region, layer) {
                continue;
            }
            // No editor priority proof for overlapping foreign intents.
            let gap = if region["kind"] == "keepout"
                && (prohibits(flags, "COPPER") || prohibits(flags, "POUR"))
            {
                0.
            } else if intent(region) && region["net"] != net.as_str() {
                own.max(world.clearance(label(&region["net"])))
            } else {
                continue;
            };
            obstacles.push(Obstacle {
                shape: DrillShape::Profile(Polygon::region(region)),
                gap,
            });
        }
        let mut outlines = world.outlines.clone();
        if outlines.is_empty() && req["board"]["board_outline_bbox"].is_object() {
            let Bounds((a, b), (c, d)) = Bounds::parse(&req["board"]["board_outline_bbox"]);
            outlines.push(Polygon::new([vec![(a, b), (c, b), (c, d), (a, d)]]));
        }
        let mut grid = Self {
            pour: pour.clone(),
            outlines,
            obstacles: RTree::bulk_load(obstacles),
            margin,
            origin: (x + pitch.0 * 0.5, y + pitch.1 * 0.5),
            pitch,
            cell_mm: step,
            cols,
            rows,
            labels: vec![0; cols * rows],
            islands_count: 0,
        };
        grid.flood();
        grid
    }

    fn center(&self, i: usize) -> Pt {
        (
            self.origin.0 + (i % self.cols) as f64 * self.pitch.0,
            self.origin.1 + (i / self.cols) as f64 * self.pitch.1,
        )
    }

    fn bridge_ok(&self, a: Pt, b: Pt) -> bool {
        let r = self.margin;
        if !self.pour.regions.iter().any(|p| p.covers(a, b, r))
            || !self.outlines.iter().any(|p| p.covers(a, b, r))
        {
            return false;
        }
        let Bounds((x, y), (u, v)) = Bounds::around(a, b, r);
        self.obstacles
            .locate_in_envelope_intersecting(&AABB::from_corners([x, y], [u, v]))
            .all(|o| !o.shape.violates(a, b, r + o.gap))
    }

    fn flood(&mut self) {
        let mut queue = VecDeque::new();
        let n = self.cols;
        let size = n * self.rows;
        for seed in 0..self.labels.len() {
            if self.labels[seed] != 0 {
                continue;
            }
            let p = self.center(seed);
            if !self.bridge_ok(p, p) {
                continue;
            }
            self.islands_count += 1;
            self.labels[seed] = self.islands_count;
            queue.push_back(seed);
            while let Some(i) = queue.pop_front() {
                let a = self.center(i);
                let mut visit = |j: usize| {
                    if self.labels[j] == 0 && self.bridge_ok(a, self.center(j)) {
                        self.labels[j] = self.islands_count;
                        queue.push_back(j);
                    }
                };
                if i % n > 0 {
                    visit(i - 1);
                }
                if i % n + 1 < n {
                    visit(i + 1);
                }
                if i >= n {
                    visit(i - n);
                }
                if i + n < size {
                    visit(i + n);
                }
            }
        }
    }

    fn attachment(&self, p: Pt, r: f64) -> Option<usize> {
        let reach = r + self.cell_mm * 0.75;
        let range = |delta: f64, limit: usize, pitch: f64| {
            let first = ((delta - reach) / pitch).ceil() as usize;
            let end = ((delta + reach) / pitch + 1.).floor() as usize;
            first..end.min(limit)
        };
        for y in range(p.1 - self.origin.1, self.rows, self.pitch.1) {
            for x in range(p.0 - self.origin.0, self.cols, self.pitch.0) {
                let i = y * self.cols + x;
                if self.labels[i] == 0 {
                    continue;
                }
                let q = self.center(i);
                if (q.0 - p.0).powi(2) + (q.1 - p.1).powi(2) <= reach * reach
                    && self.bridge_ok(p, q)
                {
                    return Some(self.labels[i]);
                }
            }
        }
        None
    }
}

#[derive(Default)]
pub(crate) struct RealizedPlanes {
    grids: Vec<Grid>,
    pub islands_count: usize,
}
impl RealizedPlanes {
    pub fn build(req: &Value, world: &World, pours: &[PlanePour]) -> Self {
        let grids: Vec<_> = pours.iter().map(|p| Grid::new(req, world, p)).collect();
        let islands_count = grids.iter().map(|g| g.islands_count).sum();
        Self {
            grids,
            islands_count,
        }
    }

    /// Island labels are local to a (layer, net) pair and this snapshot.
    pub fn attach_island(&self, layer: i64, net: &str, p: Pt, land_radius: f64) -> Option<usize> {
        self.grids
            .iter()
            .find(|g| g.pour.layer == layer && g.pour.net == net)?
            .attachment(p, land_radius)
    }
}
