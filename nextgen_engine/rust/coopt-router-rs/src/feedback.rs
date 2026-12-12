use crate::{
    geometry::{Pad, Pt},
    protocol::*,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
// A proof requires a geometric cut, never just an exhausted search.
// The extra margin covers the entire +/-0.25 mm pose box of a Benders cut.
fn sealed(req: &Value, p: &Pad, pads: &[Pad]) -> bool {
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
            && (types.is_empty() || types.iter().any(|t| t == "COPPER"))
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
) -> Value {
    let total: usize = nets.values().map(Vec::len).sum();
    let count = nets.values().filter(|g| g.len() > 1).count();
    let mut missing = vec![];
    let mut witnesses = vec![];
    let mut quotes = vec![];
    for pair in arr(&req["contract"]["diff_pairs"]) {
        let names = [s(&pair["positive_net"]), s(&pair["negative_net"])];
        let ports = crate::diff_pair::chain(req, pair, pads, names);
        for link in ports.windows(2).step_by(2) {
            let [p, q] = link[0];
            let [r, t] = link[1];
            let cross = |a: Pt, b: Pt, c: Pt| (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            if cross(p.p, r.p, q.p) * cross(p.p, r.p, t.p) < 0.
                && cross(q.p, t.p, p.p) * cross(q.p, t.p, r.p) < 0.
            {
                let (x, y) = p.p;
                let (u, v) = r.p;
                let bounds = [
                    x.min(u) - 0.3,
                    y.min(v) - 0.3,
                    x.max(u) + 0.3,
                    y.max(v) + 0.3,
                ];
                let name = s(&pair["name"]);
                witnesses.push(json!({
                    "witness_id":format!("cross-{}",witnesses.len()),"kind":"diff_pair_polarity_cross",
                    "signature":crate::signature::signature("diff_pair_polarity_cross",name,layers,bounds),
                    "evidence_level":"OBSERVED_GEOM_VIOLATION","object_refs":[name],"layer_ids":layers,
                    "region_bbox":{"min_x_mm":bounds[0],"min_y_mm":bounds[1],"max_x_mm":bounds[2],"max_y_mm":bounds[3]},
                    "blocking_comp_ids":[p.comp,r.comp],"suggested_actions":["rotate_rigid_group"]
                }))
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
        {
            let width = rule(req, net).width;
            witnesses.push(json!({
                "witness_id":format!("sealed-{}",witnesses.len()),"kind":"keepout_clearance",
                "signature":crate::signature::signature("keepout_clearance",net,layers,bounds),
                "evidence_level":"CAPACITY_CUT_PROOF","object_refs":[net],"layer_ids":layers,
                "blocking_comp_ids":[p.comp],"demand_mm":width,"capacity_mm":0.0,"overflow_mm":width,
                "assumptions":["Copper exclusion and layer stack remain fixed","Distinct lands cannot overlap","Orientation fixed, translation within 0.25 mm per axis"],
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
    json!({"total_endpoints":total,"connected_endpoints":total-missing.len(),"unconnected_endpoints":missing,"iteration":req["iteration"].as_u64().unwrap_or(0),"witnesses":witnesses,"relocation_quotes":quotes,"channel_loads":arr(&req["channel_loads"]),"unrouted_nets":errors.keys().collect::<Vec<_>>(),"converged":witnesses.is_empty(),"routed_ratio":1.-errors.len() as f64/count.max(1) as f64})
}
