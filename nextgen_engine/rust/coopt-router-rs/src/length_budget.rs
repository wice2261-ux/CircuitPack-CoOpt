//! TRACE_CENTERLINE_2D budgets. Estimation is a search aid only: a new
//! segment can make several interior contacts with the existing tree.
use crate::{
    escape,
    geometry::Pad,
    pathfinder::{FailureCode, RoutePath},
    protocol::*,
    smooth::{distance, Vertex},
    terminal,
    transaction::{ImmutableBase, ObjectKind, Rejection, Transaction},
    views::{pad_key, ElectricalConnectivityView as View, RoutedLengthView},
    Session,
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

type Lengths = BTreeMap<usize, f64>;
const EPS: f64 = 1e-9;
pub(crate) fn regression(before: &Lengths, after: &Lengths) -> Option<usize> {
    before
        .iter()
        .find_map(|(&i, &d)| after.get(&i).is_none_or(|&x| x > d + EPS).then_some(i))
}
pub(crate) fn constrained(req: &Value, n: &str) -> bool {
    arr(&req["contract"]["decoupling"])
        .iter()
        .any(|d| d["cap_endpoint"]["net"] == n)
}

fn residual(existing: f64, at_a: [f64; 2], at_b: [f64; 2], path: f64) -> f64 {
    existing
        .min(at_a[0] + path + at_b[1])
        .min(at_b[0] + path + at_a[1])
}

struct Candidate {
    path: Vec<Vertex>,
    measured: Lengths,
}
impl Candidate {
    fn length(&self, id: usize) -> f64 {
        self.measured.get(&id).copied().unwrap_or(f64::INFINITY)
    }
}

fn stage(
    tx: &mut Transaction,
    run: &Session,
    n: &str,
    r: Rule,
    path: &[Vertex],
) -> Result<(), Rejection> {
    for (item, via) in run.path_objects(n, path, r) {
        tx.stage_add(
            if via {
                ObjectKind::Via
            } else {
                ObjectKind::Track
            },
            item,
        )?;
    }
    Ok(())
}

// Grid labels are not copper objects. Coalesce collinear steps before
// measurement so overlapping end caps cannot short out successive steps.
pub(crate) fn coalesce(path: Vec<Vertex>, protected: &[usize]) -> Vec<Vertex> {
    let mut out: Vec<Vertex> = Vec::new();
    for (idx, (p, l)) in path.into_iter().enumerate() {
        if let [.., (a, i), (b, j)] = out.as_slice() {
            let ab = (b.0 - a.0, b.1 - a.1);
            let bc = (p.0 - b.0, p.1 - b.1);
            if *i == l
                && *j == l
                && protected.binary_search(&(idx - 1)).is_err()
                && ab.0 * bc.0 + ab.1 * bc.1 >= 0.
                && (ab.0 * bc.1 - ab.1 * bc.0).abs() <= 1e-10 * distance(*a, p)
            {
                out.pop();
            }
        }
        out.push((p, l));
    }
    out
}

// Compare the raw and pulled paths against the same revision. Smoothing can
// lose a shortcut to a different capacitor even if its own polyline shrinks.
fn evaluate(
    base: &mut ImmutableBase,
    run: &Session,
    n: &str,
    r: Rule,
    route: RoutePath,
    before: &Lengths,
) -> Option<Candidate> {
    let mut best: Option<Candidate> = None;
    for path in [route.unsmoothed, route.vertices] {
        if best.as_ref().is_some_and(|v| v.path == path) {
            continue;
        }
        let mut tx = base.begin();
        if stage(&mut tx, run, n, r, &path).is_err() {
            tx.rollback();
            continue;
        }
        let measured = View::on_net(&tx.view(), n).measured;
        tx.rollback();
        if regression(before, &measured).is_none()
            && best
                .as_ref()
                .is_none_or(|v| regression(&v.measured, &measured).is_none())
        {
            best = Some(Candidate { path, measured });
        }
    }
    best
}

fn publish(
    base: &mut ImmutableBase,
    run: &mut Session,
    n: &str,
    r: Rule,
    c: Candidate,
) -> Option<Vec<Vertex>> {
    let mut tx = base.begin();
    if stage(&mut tx, run, n, r, &c.path).is_err() {
        tx.rollback();
        return None;
    }
    let ledger = run.escapes.clone();
    if !escape::permit_path(run, n, &c.path, r) {
        tx.rollback();
        run.failure(n, FailureCode::ReservationConflict);
        return None;
    }
    // Replays exact track/via checks against the visible prefix and validates
    // the global constraint vector before mutating either copper index.
    if tx.commit().is_err() {
        run.escapes = ledger;
        return None;
    }
    run.emit(n, &c.path, r);
    Some(c.path)
}

pub(crate) fn branch(run: &mut Session, n: &str, r: Rule, route: RoutePath) -> Option<Vec<Vertex>> {
    let mut base = ImmutableBase::from_routing(run.req, &run.tracks, &run.vias);
    let before = View::on_net(&base.view(), n);
    let candidate = evaluate(&mut base, run, n, r, route, &before.measured)?;
    // evaluate already compared both paths on this net. Append-only growth
    // cannot split other nets unless it invalidates an existing derived fill.
    let mut tx = base.begin();
    stage(&mut tx, run, n, r, &candidate.path).ok()?;
    tx.replay_additions(run.world.clone()).ok()?;
    if !tx.delta().tombstones.is_empty() {
        tx.validate().ok()?;
    }
    tx.rollback();
    if !escape::permit_path(run, n, &candidate.path, r) {
        run.failure(n, FailureCode::ReservationConflict);
        return None;
    }
    run.emit(n, &candidate.path, r);
    Some(candidate.path)
}

struct Budget<'a> {
    id: usize,
    source: &'a Pad,
    target: &'a Pad,
    limit: f64,
    via_limit: usize,
}

impl Budget<'_> {
    fn connect(&self, run: &mut Session, pads: &[Pad]) {
        let n = &self.source.net;
        let r = rule(run.req, n);
        let mut base = ImmutableBase::from_routing(run.req, &run.tracks, &run.vias);
        let before = View::on_net(&base.view(), n);
        let old = before
            .measured
            .get(&self.id)
            .copied()
            .unwrap_or(f64::INFINITY);
        if old <= self.limit + EPS {
            return;
        }
        let layers: Vec<_> = run
            .layers
            .iter()
            .copied()
            .filter(|&l| run.world.route_layer(n, l))
            .collect();
        let graph = RoutedLengthView::new(&before);
        let src = pad_key(self.source);
        let dst = pad_key(self.target);
        let distances = [&src, &dst].map(|end| graph.distances_from(end));
        let mut sites = Vec::new();
        for p in pads.iter().filter(|p| p.net == *n) {
            let name = pad_key(p);
            let ds = distances
                .each_ref()
                .map(|row| row.get(name.as_str()).copied().unwrap_or(f64::INFINITY));
            if ds.iter().any(|x| x.is_finite()) {
                sites.push((p, ds));
            }
        }
        // Direct contacts first, then at most two existing-tree bridges.
        let mut bridges = Vec::new();
        for (i, &(a, da)) in sites.iter().enumerate() {
            for &(b, db) in &sites[..i] {
                let direct = (std::ptr::eq(a, self.source) && std::ptr::eq(b, self.target))
                    || (std::ptr::eq(b, self.source) && std::ptr::eq(a, self.target));
                if direct {
                    continue;
                }
                let estimate = residual(old, da, db, distance(a.p, b.p));
                if estimate <= self.limit + EPS {
                    bridges.push((estimate, a, b, residual(old, da, db, 0.)));
                }
            }
        }
        bridges.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best: Option<Candidate> = None;
        let direct = (0., self.source, self.target, 0.);
        for (_, a, b, used) in std::iter::once(direct).chain(bridges.into_iter().take(2)) {
            let contacts = |p| {
                terminal(p, &run.world, r)
                    .into_iter()
                    .filter(|v| layers.contains(&v.1))
                    .collect::<Vec<_>>()
            };
            let (from, to) = (contacts(a), contacts(b));
            enum Retry {
                Normal,
                Shortest,
                Pareto,
                CappedShortest,
            }
            let bound = (self.limit - used).max(0.);
            let mut retry_capped = false;
            for retry in [
                Retry::Normal,
                Retry::Shortest,
                Retry::Pareto,
                Retry::CappedShortest,
            ] {
                if Instant::now() >= run.deadline {
                    break;
                }
                // Probe one extra layer excursion for the physical shortest
                // candidate. An over-budget probe is never staged. Retain the
                // capped shortest fallback if S2 exhausts its local frontier.
                let cap = match retry {
                    Retry::Shortest if self.via_limit > 0 => self.via_limit + 2,
                    Retry::CappedShortest if !retry_capped => break,
                    _ => self.via_limit,
                };
                let search = run.search(n, r, &layers, cap);
                let result = match retry {
                    Retry::Normal => search.wire(&from, &to),
                    Retry::Shortest | Retry::CappedShortest => {
                        search.wire_bounded(&from, &to, bound)
                    }
                    Retry::Pareto => search.wire_s2(&from, &to, Some(bound)),
                };
                let route = match result {
                    Err(e) => {
                        retry_capped |= cap > self.via_limit
                            && matches!(
                                e.code,
                                FailureCode::NodeLimit | FailureCode::LabelTruncated
                            );
                        run.metrics.observe(e.metrics);
                        run.failures.push(json!(e));
                        continue;
                    }
                    Ok(path) => {
                        run.metrics.observe(path.metrics);
                        path
                    }
                };
                if route
                    .vertices
                    .windows(2)
                    .filter(|e| e[0].1 != e[1].1)
                    .count()
                    > self.via_limit
                {
                    retry_capped = true;
                    continue;
                }
                if let Some(c) = evaluate(&mut base, run, n, r, route, &before.measured) {
                    let len = c.length(self.id);
                    if len + EPS < best.as_ref().map_or(old, |v| v.length(self.id)) {
                        if len <= self.limit + EPS {
                            if publish(&mut base, run, n, r, c).is_some() {
                                return;
                            }
                            continue;
                        }
                        best = Some(c);
                    }
                }
            }
        }
        // Keep the best legal connection if the requested bound is exhausted.
        // Final feedback is measured again after all ordinary tree growth.
        if let Some(c) = best {
            publish(&mut base, run, n, r, c);
        }
    }
}

pub(crate) fn route(run: &mut Session, pads: &[Pad], paired: &BTreeSet<&str>) {
    let req = run.req;
    for (id, d) in arr(&req["contract"]["decoupling"]).iter().enumerate() {
        if Instant::now() >= run.deadline {
            break;
        }
        let find = |key: &str| pads.iter().find(|p| matches(p, &d[key]));
        if let (Some(source), Some(target)) = (find("cap_endpoint"), find("target_endpoint")) {
            if source.net == target.net && !paired.contains(source.net.as_str()) {
                Budget {
                    id,
                    source,
                    target,
                    limit: d["max_routed_len_mm"]
                        .as_f64()
                        .or(d["max_dist_mm"].as_f64())
                        .unwrap_or(2.5),
                    via_limit: d["max_vias"].as_u64().unwrap_or(2).min(2) as usize,
                }
                .connect(run, pads);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transaction::obs_snapshot;
    fn land(id: &str, x: f64, y: f64, net: &str) -> Value {
        json!({"id":id,"designator":id,"x_mm":x,"y_mm":y,"pads":[{
            "pad_number":"p","net":net,"layer_id":1,"width_mm":0.4,"height_mm":0.4}]})
    }
    fn budget(t: &str, limit: f64) -> Value {
        let pin = |id: &str| json!({"comp_id":id,"designator":id,"net":"rail","pad_number":"p"});
        json!({"cap_endpoint":pin("left"),"target_endpoint":pin(t),"power_net":"rail",
            "max_dist_mm":10.,"max_routed_len_mm":limit})
    }
    fn request() -> Value {
        json!({"board":{"components":[land("left",1.,3.,"rail"),land("right",7.,3.,"rail")],
            "active_copper_layers":[1,2],"geometry_regions":[{"kind":"board_outline",
                "outer_ring_mm":[[0,0],[8,0],[8,7],[0,7]]}]},
            "placement":{},"contract":{"decoupling":[budget("right",8.)]}})
    }
    #[test]
    fn f11_shared_trunk_midspan_and_non_regression() {
        assert_eq!(residual(10., [9., 1.], [2., 8.], 3.), 6.);
        let mut req = request();
        req["board"]["components"]
            .as_array_mut()
            .unwrap()
            .push(land("tee", 4., 5., "rail"));
        req["contract"]["decoupling"] = json!([budget("right", 8.), budget("tee", 8.)]);
        let segment = |id: &str, a: (f64, f64), b: (f64, f64)| {
            json!({"id":id,"net":"rail","layer_id":1,
            "start_x_mm":a.0,"start_y_mm":a.1,"end_x_mm":b.0,"end_y_mm":b.1,"width_mm":0.2})
        };
        let trunk = segment("trunk", (1., 3.), (7., 3.));
        let mut base = ImmutableBase::from_routing(&req, &[trunk], &[]);
        let mut tx = base.begin();
        let branch = tx
            .stage_add(ObjectKind::Track, segment("tap", (4., 3.), (4., 5.)))
            .unwrap();
        assert_eq!(
            View::new(&tx.view()).measured,
            Lengths::from([(0, 6.), (1, 5.)])
        );
        tx.commit().unwrap();
        let before = obs_snapshot(&base.view());
        let mut tx = base.begin();
        tx.authorize_deletion(BTreeSet::from([branch]));
        tx.stage_tombstone(branch).unwrap();
        tx.stage_add(ObjectKind::Track, segment("rerouted", (5., 3.), (5., 4.)))
            .unwrap();
        tx.stage_add(ObjectKind::Track, segment("corner", (5., 4.), (4., 5.)))
            .unwrap();
        let trial = View::new(&tx.view());
        assert_eq!(trial.measured[&0], 6.);
        assert!(trial.measured[&1] > 5. && trial.measured[&1] < 8.);
        assert_eq!(
            tx.commit(),
            Err(Rejection::Constraint("decoupling:1".into()))
        );
        assert_eq!(obs_snapshot(&base.view()), before);
    }

    #[test]
    fn unrelated_budget_does_not_force_ripup() {
        let mut req = request();
        req["target_nets"] = json!(["rail"]);
        let mut foreign = budget("absent", 1.);
        for endpoint in ["target_endpoint", "cap_endpoint"] {
            foreign[endpoint]["net"] = json!("other");
        }
        foreign["power_net"] = json!("other");
        req["contract"]["decoupling"] = json!([foreign]);
        let report = crate::route(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(report["feedback"]["converged"], true, "{report}");
        assert_eq!(report["result"]["metrics"]["ripup_passes"], 0);
    }

    #[test]
    fn over_budget_connection_kept_with_concrete_blocker() {
        let mut req = request();
        req["contract"]["decoupling"][0] = budget("right", 3.);
        req["board"]["components"]
            .as_array_mut()
            .unwrap()
            .push(land("obstacle", 4., 3., "other"));
        let report = crate::route(serde_json::from_value(req).unwrap()).unwrap();
        let feedback = &report["feedback"];
        assert_eq!(feedback["connected_endpoints"], 3, "{feedback}");
        let witness = arr(&feedback["witnesses"])
            .iter()
            .find(|w| w["kind"] == "decoupling_detour")
            .unwrap();
        assert!(f(&witness["actual_len_mm"]) > 3.);
        assert_eq!(witness["blocking_comp_ids"], json!(["obstacle"]));
        assert_eq!(witness["blocking_object_ids"], json!(["obstacle:p:"]));
        assert!(!feedback["converged"].as_bool().unwrap());
    }

    #[test]
    fn s2_length_retry_never_emits_over_budget_vias() {
        let mut req = request();
        req["contract"]["decoupling"][0] = budget("right", 6.4);
        req["contract"]["decoupling"][0]["max_vias"] = json!(2);
        let regions = req["board"]["geometry_regions"].as_array_mut().unwrap();
        for (layer, x, height) in [(1, 2.6, 1.2), (1, 5.4, 1.2), (2, 4., 0.2)] {
            regions.push(json!({
                "kind":"keepout","layer_ids":[layer],"prohibit_types":["TRACK","VIA"],
                "outer_ring_mm":[[x-0.2,3.-height],[x+0.2,3.-height],[x+0.2,3.+height],[x-0.2,3.+height]]
            }));
        }
        let report = crate::route(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(report["feedback"]["converged"], true, "{report}");
        assert_eq!(arr(&report["result"]["vias"]).len(), 2, "{report}");
        assert_eq!(
            report["feedback"]["search_metrics"]["s2_invocations"], 1,
            "{report}"
        );
    }

    #[test]
    fn bounded_retry_can_take_two_vias() {
        let mut req = request();
        req["contract"]["decoupling"][0] = budget("right", 6.1);
        req["board"]["geometry_regions"]
            .as_array_mut()
            .unwrap()
            .push(json!({
            "kind":"keepout","layer_ids":[1],"prohibit_types":["TRACK","VIA"],
            "outer_ring_mm":[[3.6,2.],[4.4,2.],[4.4,4.],[3.6,4.]]}));
        let report = crate::route(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(report["feedback"]["converged"], true, "{report}");
        assert_eq!(arr(&report["result"]["vias"]).len(), 2, "{report}");
    }
}
