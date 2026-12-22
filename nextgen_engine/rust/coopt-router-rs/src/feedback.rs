use crate::{
    clearance::prohibits,
    geometry::{Pad, Pt},
    protocol::*,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Default, Clone)]
pub(crate) struct Telemetry {
    pub budget_escalations: usize,
    pub swap_chain_commits: usize,
    pub dp_diagnostics: Vec<Value>,
    pub dp_elapsed_ms: f64,
    pub rollbacks: BTreeMap<&'static str, usize>,
}

#[derive(Default, Clone, Copy, serde::Serialize)]
pub(crate) struct Metrics {
    pub plane_fanout_vias: usize,
    pub plane_islands_verified: usize,
    pub plane_splits_detected: usize,
    pub plane_fanout_fallbacks: usize,
    pub dp_backtrack_attempts: usize,
    pub dp_backtrack_commits: usize,
    expanded_nodes: usize,
    peak_labels: usize,
    anchor_count: usize,
    pub joint_escape_clusters: usize,
    pub joint_escape_commits: usize,
    pub joint_escape_backtracks: usize,
    pub joint_escape_pins_escaped: usize,
    pub escape_commits: usize,
    pub escape_rollbacks: usize,
    pub leaf_ripup_attempts: usize,
    pub leaf_ripup_commits: usize,
    pub leaf_ripup_rollbacks: usize,
    pub trunk_repair_attempts: usize,
    pub trunk_repair_commits: usize,
    pub trunk_repair_rollbacks: usize,
    pub multinet_repair_attempts: usize,
    pub multinet_repair_commits: usize,
    pub congestion_history_updates: usize,
    pub congestion_overused_cells_peak: usize,
    pub s1_fallbacks: usize,
    pub s2_invocations: usize,
}
impl Metrics {
    pub fn observe(&mut self, m: crate::pathfinder::SearchMetrics) {
        self.merge(Self {
            s1_fallbacks: m.s1_fallbacks,
            expanded_nodes: m.expanded_nodes,
            peak_labels: m.peak_labels,
            anchor_count: m.anchor_count,
            ..Default::default()
        })
    }
    pub fn merge(&mut self, m: Self) {
        self.plane_fanout_vias += m.plane_fanout_vias;
        self.plane_islands_verified += m.plane_islands_verified;
        self.plane_splits_detected += m.plane_splits_detected;
        self.plane_fanout_fallbacks += m.plane_fanout_fallbacks;
        self.dp_backtrack_attempts += m.dp_backtrack_attempts;
        self.dp_backtrack_commits += m.dp_backtrack_commits;
        self.expanded_nodes += m.expanded_nodes;
        self.peak_labels = self.peak_labels.max(m.peak_labels);
        self.anchor_count += m.anchor_count;
        self.joint_escape_clusters += m.joint_escape_clusters;
        self.joint_escape_commits += m.joint_escape_commits;
        self.joint_escape_backtracks += m.joint_escape_backtracks;
        self.joint_escape_pins_escaped += m.joint_escape_pins_escaped;
        self.escape_commits += m.escape_commits;
        self.escape_rollbacks += m.escape_rollbacks;
        self.leaf_ripup_attempts += m.leaf_ripup_attempts;
        self.leaf_ripup_commits += m.leaf_ripup_commits;
        self.leaf_ripup_rollbacks += m.leaf_ripup_rollbacks;
        self.trunk_repair_attempts += m.trunk_repair_attempts;
        self.trunk_repair_commits += m.trunk_repair_commits;
        self.trunk_repair_rollbacks += m.trunk_repair_rollbacks;
        self.multinet_repair_attempts += m.multinet_repair_attempts;
        self.multinet_repair_commits += m.multinet_repair_commits;
        self.congestion_history_updates += m.congestion_history_updates;
        self.congestion_overused_cells_peak = self
            .congestion_overused_cells_peak
            .max(m.congestion_overused_cells_peak);
        self.s1_fallbacks += m.s1_fallbacks;
        self.s2_invocations += m.s2_invocations;
    }
}

fn proof_allowed(failures: &[Value], net: &str, timeout: bool, req: &Value) -> bool {
    req["ablation"]["ablate_ul_proof"] != true
        && !timeout
        && arr(&req["resolved_rules"]["unverified_rules"]).is_empty()
        && !failures.iter().any(|f| {
            f["net"] == net
                && matches!(
                    s(&f["code"]),
                    "NodeLimit"
                        | "Deadline"
                        | "LabelTruncated"
                        | "AnchorLimit"
                        | "ReservationConflict"
                        | "UnknownRule"
                )
        })
}

// A proof requires a geometric cut, never just an exhausted search.
// The extra margin covers the entire +/-0.25 mm pose box of a Benders cut.
pub(crate) fn sealed(req: &Value, p: &Pad, pads: &[Pad]) -> bool {
    use crate::geometry::{Bounds, Polygon, Shape};
    use crate::smooth::distance;
    let radius = |q: &Pad| match &q.shape {
        Shape::Segment(a, b) => distance(*a, q.p).max(distance(*b, q.p)) + q.radius,
        Shape::Area(poly) => {
            let Bounds(a, b) = poly.bounds;
            distance(a, b)
        }
    };
    let r = radius(p) + 0.36;
    if pads.iter().any(|q| {
        q.net == p.net
            && (q.id != p.id || q.number != p.number || q.comp != p.comp)
            && distance(q.p, p.p) <= r + radius(q) + 0.36
    }) {
        return false;
    }
    let regions = arr(&req["board"]["geometry_regions"]);
    if regions
        .iter()
        .any(|v| v["kind"] == "copper_zone" && v["net"] == p.net)
    {
        return false;
    }
    regions.iter().any(|v| {
        let types = arr(&v["prohibit_types"]);
        let layers = arr(&v["layer_ids"]);
        v["kind"] == "keepout"
            && prohibits(types, "TRACK")
            && prohibits(types, "VIA")
            && (layers.is_empty()
                || layers.iter().any(|l| l == 12)
                || p.layers.iter().all(|l| layers.iter().any(|v| v == l)))
            && Polygon::region(v).covers(p.p, p.p, r)
    })
}
pub fn make(
    req: &Value,
    pads: &[Pad],
    errors: &BTreeMap<&str, Vec<Pt>>,
    layers: &[i64],
    timeout: bool,
    nets: &BTreeMap<&str, Vec<&Pad>>,
    failures: &[Value],
    metrics: Metrics,
    telemetry: &Telemetry,
) -> Value {
    let total: usize = nets.values().map(Vec::len).sum();
    let count = nets.values().filter(|g| g.len() > 1).count();
    let mut missing = vec![];
    let mut witnesses = vec![];
    let mut quotes = vec![];
    // Chord intersections do not establish a polarity error. Match typed
    // stage roles to physical pads, including the case of a swapped net.
    for pair in arr(&req["contract"]["diff_pairs"]) {
        for stage in arr(&pair["stages"]) {
            for pin in arr(&stage["endpoint_refs"]) {
                let (expected, opposite) = match s(&pin["role"]) {
                    "diff_pos_in" | "diff_pos_out" => {
                        (&pair["positive_net"], &pair["negative_net"])
                    }
                    "diff_neg_in" | "diff_neg_out" => {
                        (&pair["negative_net"], &pair["positive_net"])
                    }
                    _ => continue,
                };
                let Some(p) = pads.iter().find(|p| {
                    p.comp == stage["comp_id"]
                        && p.comp == pin["comp_id"]
                        && p.number == pin["pad_number"]
                        && (s(&pin["pad_id"]).is_empty() || p.id == pin["pad_id"])
                }) else {
                    continue;
                };
                if pin["net"] != *opposite && (p.net == *expected || p.net != *opposite) {
                    continue;
                }
                let (x, y) = p.p;
                let bounds = [x - 0.3, y - 0.3, x + 0.3, y + 0.3];
                let name = s(&pair["name"]);
                witnesses.push(json!({
                    "witness_id":format!("cross-{}",witnesses.len()),"kind":"diff_pair_polarity_cross",
                    "signature":crate::signature::signature("diff_pair_polarity_cross",name,layers,bounds),
                    "evidence_level":"OBSERVED_GEOM_VIOLATION","object_refs":[name],"layer_ids":layers,
                    "region_bbox":{"min_x_mm":bounds[0],"min_y_mm":bounds[1],"max_x_mm":bounds[2],"max_y_mm":bounds[3]},
                    "blocking_comp_ids":[p.comp],"suggested_actions":["check_endpoint_mapping"]
                }));
            }
        }
    }
    for (&net, pts) in errors {
        for p in &nets[net] {
            if pts.contains(&p.p) {
                let mut label = format!("{}.{}", p.designator, p.number);
                if pads
                    .iter()
                    .filter(|q| q.comp == p.comp && q.number == p.number)
                    .count()
                    > 1
                {
                    label.push_str(&format!("/{}", p.id))
                }
                missing.push(label)
            }
        }
        let mut bounds = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for &(x, y) in pts {
            bounds = [
                bounds[0].min(x - 0.3),
                bounds[1].min(y - 0.3),
                bounds[2].max(x + 0.3),
                bounds[3].max(y + 0.3),
            ]
        }
        let [a, b, c, d] = bounds;
        let blockers: BTreeSet<_> = pads
            .iter()
            .filter(|p| inside(p.p, bounds))
            .map(|p| &p.comp)
            .collect();
        let kind = if timeout {
            "solver_timeout"
        } else if arr(&req["contract"]["diff_pairs"])
            .iter()
            .any(|p| p["positive_net"] == net || p["negative_net"] == net)
        {
            "diff_pair_sweep_blocked"
        } else {
            "pad_escape_blocked"
        };
        if let Some(p) = nets[net]
            .iter()
            .find(|p| pts.contains(&p.p) && sealed(req, p, pads))
            .filter(|_| proof_allowed(failures, net, timeout, req))
        {
            let width = rule(req, net).width;
            witnesses.push(json!({
                "witness_id":format!("sealed-{}",witnesses.len()),"kind":"keepout_clearance",
                "signature":crate::signature::signature("keepout_clearance",net,layers,bounds),
                "evidence_level":"CAPACITY_CUT_PROOF","object_refs":[net],"layer_ids":layers,
                "blocking_comp_ids":[p.comp],"demand_mm":width,"capacity_mm":0.0,"overflow_mm":width,
                "assumptions":["Track and via exclusions and layer stack remain fixed","Distinct lands cannot overlap","Orientation fixed, translation within 0.25 mm per axis"],
                "region_bbox":{"min_x_mm":a,"min_y_mm":b,"max_x_mm":c,"max_y_mm":d},
                "suggested_actions":["translate_rigid_group"]
            }))
        }
        let signature = crate::signature::signature(kind, net, layers, bounds);
        witnesses.push(json!({"witness_id":format!("open-{}",witnesses.len()),"kind":"unconnected_endpoint","signature":crate::signature::signature("unconnected_endpoint",net,layers,bounds),"evidence_level":"OBSERVED_GEOM_VIOLATION","object_refs":[net],"layer_ids":layers,"blocking_comp_ids":blockers,"region_bbox":{"min_x_mm":a,"min_y_mm":b,"max_x_mm":c,"max_y_mm":d},"suggested_actions":["reroute_branch"]}));
        witnesses.push(json!({"witness_id":format!("rs-{}",witnesses.len()),"kind":kind,"signature":signature,"evidence_level":"HEURISTIC_CONGESTION","object_refs":[net],"layer_ids":layers,"blocking_comp_ids":blockers,"region_bbox":{"min_x_mm":a,"min_y_mm":b,"max_x_mm":c,"max_y_mm":d},"suggested_actions":["reroute_branch","relocate_passive"]}));
        for comp in arr(&req["board"]["components"])
            .iter()
            .filter(|v| {
                v["locked"] != true
                    && !arr(&req["contract"]["spatial_locks"]).iter().any(|lock| {
                        matches!(s(&lock["lock_type"]), "fixed" | "board_edge")
                            && (lock["comp_ref"] == v["id"] || lock["comp_ref"] == v["designator"])
                    })
                    && arr(&v["pads"]).len() == 2
                    && blockers.iter().any(|id| v["id"] == **id)
            })
            .take(3)
        {
            let pose = arr(&req["placement"]["poses"])
                .iter()
                .find(|p| p["comp_id"] == comp["id"])
                .unwrap_or(comp);
            let angle = (xy(pose).1 - (b + d) / 2.).atan2(xy(pose).0 - (a + c) / 2.);
            quotes.push(json!({"comp_id":comp["id"],"dx_mm":0.6*angle.cos(),"dy_mm":0.6*angle.sin(),"cost":-0.6,"witness_signature":signature}));
        }
    }
    missing.sort();
    let mut counts = BTreeMap::new();
    for failure in failures {
        *counts.entry(s(&failure["code"])).or_insert(0usize) += 1;
    }
    json!({"failure_counts_by_code":counts,"budget_escalations":telemetry.budget_escalations,"diff_pair_diagnostics":telemetry.dp_diagnostics,"ripup_rollback_reasons":telemetry.rollbacks,"route_failures":failures,"search_metrics":metrics,"total_endpoints":total,"connected_endpoints":total-missing.len(),"unconnected_endpoints":missing,"iteration":req["iteration"].as_u64().unwrap_or(0),"witnesses":witnesses,"relocation_quotes":quotes,"channel_loads":arr(&req["channel_loads"]),"unrouted_nets":errors.keys().collect::<Vec<_>>(),"converged":witnesses.is_empty(),"routed_ratio":1.-errors.len() as f64/count.max(1) as f64})
}

/// Use the final routed length, not an intermediate search cost. Probe both
/// octilinear shortcuts for concrete foreign copper instead of naming every
/// component in the bounding rectangle.
pub(crate) fn detours(feedback: &mut Value, run: &crate::Session, pads: &[Pad]) {
    let witnesses = feedback["witnesses"].as_array_mut().unwrap();
    for failure in run
        .failures
        .iter()
        .filter(|v| v["code"] == "LengthBudgetExceeded")
    {
        let Some(index) = s(&failure["constraint_id"])
            .strip_prefix("decoupling:")
            .and_then(|n| n.parse::<usize>().ok())
        else {
            continue;
        };
        let d = &run.req["contract"]["decoupling"][index];
        let find = |k: &str| pads.iter().find(|p| matches(p, &d[k]));
        let (Some(a), Some(b)) = (find("cap_endpoint"), find("target_endpoint")) else {
            continue;
        };
        let n = &a.net;
        let r = rule(run.req, n);
        let mut probes = vec![];
        for &l in a.layers.iter().filter(|l| b.layers.contains(l)) {
            for c in crate::smooth::shortcuts(a.p, b.p) {
                probes.extend([(a.p, c, l), (c, b.p, l)]);
            }
        }
        let mut ids = BTreeSet::new();
        for region in arr(&run.req["board"]["geometry_regions"]) {
            let flags = arr(&region["prohibit_types"]);
            let id = s(&region["region_id"]);
            if id.is_empty() || region["kind"] != "keepout" || !prohibits(flags, "TRACK") {
                continue;
            }
            let shape = crate::geometry::Polygon::region(region);
            let layers = arr(&region["layer_ids"]);
            if probes.iter().any(|&(a, b, l)| {
                (layers.is_empty() || layers.iter().any(|k| k == l || k == 12))
                    && shape.touches(a, b, r.width * 0.5)
            }) {
                ids.insert(id.to_owned());
            }
        }
        let hits = run.search(n, r, &run.layers, 2).blockers(probes);
        ids.extend(
            hits.into_iter()
                .map(|h| h.object_id)
                .filter(|id| !id.is_empty()),
        );
        let comps: BTreeSet<_> = pads
            .iter()
            .filter(|p| ids.contains(&crate::views::pad_key(p)))
            .map(|p| &p.comp)
            .collect();
        let (x, y) = a.p;
        let (u, v) = b.p;
        let bounds = [
            x.min(u) - r.width,
            y.min(v) - r.width,
            x.max(u) + r.width,
            y.max(v) + r.width,
        ];
        let actual = f(&failure["length_mm"]);
        let limit = f(&failure["limit_mm"]);
        witnesses.push(json!({
            "witness_id":format!("detour-{index}"),"kind":"decoupling_detour",
            "constraint_id":failure["constraint_id"],"object_refs":[n],"layer_ids":run.layers,
            "signature":crate::signature::with_resources("decoupling_detour",n,&run.layers,bounds,s(&failure["constraint_id"]),&ids),
            "evidence_level":"OBSERVED_GEOM_VIOLATION",
            "cap_endpoint":d["cap_endpoint"],"target_endpoint":d["target_endpoint"],
            "actual_len_mm":actual,"max_routed_len_mm":limit,"excess_mm":actual-limit,
            "demand_mm":actual,"capacity_mm":limit,"overflow_mm":actual-limit,
            "blocking_object_ids":ids,"blocking_comp_ids":comps,
            "region_bbox":{"min_x_mm":bounds[0],"min_y_mm":bounds[1],"max_x_mm":bounds[2],"max_y_mm":bounds[3]},
            "suggested_actions":["reroute_branch","relocate_passive"]
        }));
    }
}

pub(crate) fn force_pushes(
    run: &crate::Session,
    pads: &[Pad],
    errors: &BTreeMap<&str, Vec<Pt>>,
    nets: &BTreeMap<&str, Vec<&Pad>>,
) -> Value {
    let mut pushes = Vec::new();
    for (&victim, missing) in errors {
        let pins = &nets[victim];
        let Some(&a) = pins.iter().find(|p| missing.contains(&p.p)) else {
            continue;
        };
        let Some(&b) = pins.iter().filter(|p| p.p != a.p).min_by(|b, c| {
            crate::smooth::distance(a.p, b.p).total_cmp(&crate::smooth::distance(a.p, c.p))
        }) else {
            continue;
        };
        crate::shove::throat_residuals(run, pads, victim, [a, b], &mut pushes);
        if pushes.len() >= 64 {
            break;
        }
    }
    Value::Array(pushes)
}
