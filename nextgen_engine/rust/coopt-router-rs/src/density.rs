//! Local medial-axis samples of offset segment and point obstacles.
use crate::{
    clearance::World,
    geometry::{Bounds, Pt},
    overlay::{projection, rounded},
    protocol::Rule,
    smooth::distance,
};
use std::sync::atomic::Ordering;

#[derive(Clone, Copy)]
struct Support(Pt, Pt, f64);
impl Support {
    fn foot(self, p: Pt) -> Pt {
        projection(p, self.0, self.1)
    }
    fn margin(self, p: Pt) -> f64 {
        distance(p, self.foot(p)) - self.2
    }
}

// Equal signed distance to the two facing supports is the maximum
// clearance on their common normal. Project the query onto long parallel
// overlaps too, even if both endpoints are outside the search window.
fn ridges(origin: Pt, reach: f64, max_slack: f64, mut walls: Vec<Support>) -> Vec<Pt> {
    if walls.len() < 2 {
        return vec![];
    }
    walls.sort_by_cached_key(|s| {
        let k = |x: f64| (x * 1e9).round() as i64;
        (
            k(s.margin(origin)),
            k(s.0 .0),
            k(s.0 .1),
            k(s.1 .0),
            k(s.1 .1),
            k(s.2),
        )
    });
    walls.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1 && a.2 == b.2);
    walls.truncate(16);
    let mut candidates = Vec::new();
    for (i, &a) in walls.iter().enumerate() {
        for &b in &walls[..i] {
            for (first, second) in [(a, b), (b, a)] {
                let p = first.foot(second.foot(first.foot(origin)));
                let q = second.foot(p);
                let span = distance(p, q);
                let slack = (span - first.2 - second.2) * 0.5;
                if slack < -1e-9 || span <= 1e-9 || slack > max_slack {
                    continue;
                }
                let t = (first.2 + slack) / span;
                let m = (p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t);
                let d = distance(m, origin);
                if d > reach || walls.iter().any(|s| s.margin(m) + 1e-8 < slack) {
                    continue;
                }
                candidates.push((d, m));
                break;
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    candidates.into_iter().map(|(_, m)| m).collect()
}

impl World {
    pub(crate) fn density_anchors_injected(&self) -> usize {
        self.density
            .as_ref()
            .map_or(0, |n| n.load(Ordering::Relaxed))
    }
    pub(crate) fn record_anchor(&self) {
        if let Some(n) = &self.density {
            n.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub(crate) fn ridge_sites(
        &self,
        name: &str,
        layer: i64,
        origin: Pt,
        reach: f64,
        rule: Rule,
        via: bool,
    ) -> Vec<Pt> {
        // Negotiated overlaps are temporary. A ridge against that copper can
        // displace viable events and disappear on the next rip-up. Sample
        // only strict searches, including the final island-repair pass.
        if self.density.is_none() || self.present_factor.is_some() {
            return vec![];
        }
        let radius = if via { rule.diameter } else { rule.width } * 0.5;
        // With a full trace width of free centreline travel a regular
        // grid normally suffices. Only generate supplemental sites below it.
        let max_slack = reach.min(rule.width) * 0.5;
        let extent = reach + max_slack;
        let mut walls = vec![];
        let area = Bounds::around(origin, origin, extent + radius + self.clearance_bound());
        self.density_supports(
            name,
            layer,
            area,
            radius,
            via.then_some(rule.drill * 0.5),
            |a, b, r| {
                let wall = if a <= b {
                    Support(a, b, r)
                } else {
                    Support(b, a, r)
                };
                if wall.margin(origin) <= extent {
                    walls.push(wall)
                }
            },
        );
        let net = self.bind(name);
        let mut sites = vec![];
        let separation = (rule.width * 0.25).max(1e-4);
        for m in ridges(origin, reach, max_slack, walls) {
            let legal = |p| {
                if via {
                    self.validate_via(net, p, rule.diameter, rule.drill)
                } else {
                    self.validate_track(net, layer, p, p, rule.width)
                }
            };
            let snapped = rounded(m);
            if !sites.iter().any(|&p| distance(p, m) < separation)
                && legal(m)
                && (snapped == m || legal(snapped))
            {
                sites.push(m);
                if sites.len() >= 4 {
                    break;
                }
            }
        }
        sites
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn through_site_between_opposite_layer_keepouts() {
        let rule = Rule {
            width: 0.2,
            diameter: 0.6,
            drill: 0.3,
            ..Default::default()
        };
        for ablate in [false, true] {
            let world = World::new(&serde_json::json!({
                "ablation":{"ablate_density_field":ablate},
                "board":{"active_copper_layers":[1,2],"geometry_regions":[
                    {"kind":"keepout","layer_ids":[1],"prohibit_types":["VIA"],
                     "outer_ring_mm":[[0,0],[10,0],[10,2.03],[0,2.03]]},
                    {"kind":"keepout","layer_ids":[2],"prohibit_types":["VIA"],
                     "outer_ring_mm":[[0,2.65],[10,2.65],[10,5],[0,5]]}
                ]}
            }));
            let sites = world.ridge_sites("signal", 1, (5., 2.2), 1., rule, true);
            assert_eq!(
                sites.iter().any(|&p| distance(p, (5., 2.34)) < 1e-9),
                !ablate
            );
        }
    }
    #[test]
    fn asymmetric_parallel_channel_and_occlusion() {
        let p = (1.75, 0.33);
        let mut walls = vec![
            Support((-10., 0.), (10., 0.), 0.2311),
            Support((-10., 1.), (10., 1.), 0.38),
        ];
        assert!(ridges(p, 1., 0.1, walls.clone()).is_empty());
        let m = ridges(p, 1., 0.2, walls.clone())[0];
        assert!(distance(m, (p.0, 0.42555)) < 1e-12);
        walls.push(Support(m, m, 0.05));
        assert!(!ridges(p, 1., 0.2, walls).contains(&m));
    }
}
