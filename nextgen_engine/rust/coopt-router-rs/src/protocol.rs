use crate::geometry::{Pad, Pt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveStatus {
    Feasible,
    InfeasibleProven,
    SearchExhausted,
    BudgetExhausted,
    CandidateTruncated,
    Unsupported,
    #[default]
    Unverified,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LengthMetricKind {
    #[default]
    #[serde(rename = "trace_centerline_2d")]
    TraceCenterline2d,
    TracePlusVertical,
    DelayWeighted,
    CustomPathMetric,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DefectKey {
    pub rule_id: String,
    pub feature_ids: Vec<String>,
    pub layer_id: Option<i64>,
    pub geometry_fingerprint: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DefectDiff {
    pub inherited: Vec<DefectKey>,
    pub new: Vec<DefectKey>,
    pub worsened: Vec<DefectKey>,
    pub resolved: Vec<DefectKey>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalState {
    CertainContact,
    NumericallyAmbiguous,
    CertainSeparation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactEvidence {
    pub a_id: String,
    pub b_id: String,
    pub layer_id: i64,
    pub physical_state: PhysicalState,
    pub distance_mm: f64,
    pub uncertainty_bound_mm: f64,
    pub overlap_width_mm: f64,
    pub baseline_contact_id: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct Ablation {
    pub ablate_negotiation: bool,
    pub ablate_shadow_price: bool,
    pub ablate_ul_proof: bool,
    pub ablate_continuous_shove: bool,
    pub ablate_swap_chains: bool,
    pub ablate_force_push: bool,
    pub ablate_density_cuts: bool,
    pub ablate_phase2_tighten: bool,
}

#[derive(Deserialize)]
pub struct Request {
    pub board: Value,
    pub placement: Value,
    pub contract: Value,
    #[serde(default, flatten)]
    pub options: serde_json::Map<String, Value>,
}
impl Request {
    pub fn into_json(self) -> Value {
        let mut v = Value::Object(self.options);
        v["board"] = self.board;
        v["placement"] = self.placement;
        v["contract"] = self.contract;
        v
    }
}
pub fn describe() -> String {
    json!({"engine_name":env!("CARGO_PKG_NAME"),"engine_version":env!("CARGO_PKG_VERSION"),"protocol_version":"2.0","role":"routing",
"semantic_capabilities":["certain_connectivity.v1","length_metric.trace_2d.v1","manufacturing_rules.v1","drill_geometry.slot.v1","layer_operation_policy.v1","preserved_features.v1","writeback_expressibility.v1"],
"optimization_capabilities":["delta_transactions.v1","boundary_ports.v1","leaf_ripup.v1","trunk_ripup.v1","negotiated_congestion.v1","pareto_s2.v1","dp_beam_search.v1","verified_plane_fanout.v1","joint_package_escape.v1"], "supports_polygon_regions":true,"supports_typed_endpoints":true,"supports_rigid_rotation":false,"supports_benders_cuts":false,"supports_coupled_diff_pair":true,"supports_4layer_plane_fanout":true,"supports_local_window":true,"supports_witness_levels":["HEURISTIC_CONGESTION","OBSERVED_GEOM_VIOLATION","CAPACITY_CUT_PROOF"]}).to_string()
}
pub fn arr(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}
pub fn s(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}
pub fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_default()
}
pub fn matches(p: &Pad, r: &Value) -> bool {
    r["net"] == p.net
        && r["comp_id"] == p.comp
        && r["pad_number"] == p.number
        && (s(&r["pad_id"]).is_empty() || r["pad_id"] == p.id)
}
pub fn bbox(v: &Value) -> [f64; 4] {
    ["min_x_mm", "min_y_mm", "max_x_mm", "max_y_mm"].map(|k| f(&v[k]))
}
pub fn inside(p: Pt, b: [f64; 4]) -> bool {
    p.0 >= b[0] && p.1 >= b[1] && p.0 <= b[2] && p.1 <= b[3]
}
pub fn ends(t: &Value) -> (Pt, Pt) {
    (
        (f(&t["start_x_mm"]), f(&t["start_y_mm"])),
        (f(&t["end_x_mm"]), f(&t["end_y_mm"])),
    )
}
pub fn xy(v: &Value) -> Pt {
    (f(&v["x_mm"]), f(&v["y_mm"]))
}
#[derive(Clone, Copy, Default)]
pub struct Rule {
    pub width: f64,
    pub neck_width: Option<f64>,
    pub neck_max_len: f64,
    pub neck_clearance: Option<f64>,
    pub drill: f64,
    pub diameter: f64,
}
pub(crate) fn class_rule(c: &Value) -> Rule {
    let profile = &c["width_profile"];
    let neck = &profile["neck_down"];
    let width = profile["nominal_width_mm"]
        .as_f64()
        .unwrap_or_else(|| f(&c["width_mm"]));
    let neck_max_len = f(&neck["max_length_mm"]);
    Rule {
        width,
        neck_width: neck["min_width_mm"].as_f64().filter(|&w| {
            w > 0.
                && w < width
                && neck_max_len > 0.
                && neck["scope"]
                    .as_str()
                    .is_none_or(|scope| scope == "pad_entry")
        }),
        neck_max_len,
        neck_clearance: neck["min_clearance_mm"]
            .as_f64()
            .filter(|&gap| gap >= 0. && gap <= f(&c["clearance_mm"])),
        drill: c["via_drill_mm"].as_f64().unwrap_or(0.3),
        diameter: c["via_diameter_mm"].as_f64().unwrap_or(0.6),
    }
}
pub fn rule(r: &Value, n: &str) -> Rule {
    let b = &r["board"];
    if let Some(c) = arr(&r["contract"]["net_classes"])
        .iter()
        .find(|c| arr(&c["nets"]).iter().any(|v| v == n))
    {
        class_rule(c)
    } else {
        Rule {
            width: b["default_track_width_mm"].as_f64().unwrap_or(0.2),
            drill: b["default_via_drill_mm"].as_f64().unwrap_or(0.3),
            diameter: b["default_via_diameter_mm"].as_f64().unwrap_or(0.6),
            ..Default::default()
        }
    }
}

use crate::geometry::{ids, Bounds};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq)]
pub enum Vip {
    Forbidden,
    AuthorizedOnly,
    Allow,
}

/// Only through vias are generated. Resolve writeback feasibility once per world.
#[derive(Clone)]
pub struct ResolvedRule {
    pub same: f64,
    pub diff: f64,
    pub plated: f64,
    pub hole_copper: f64,
    pub drill_edge: f64,
    pub copper_edge: f64,
    pub native_track: f64,
    pub native_contact: f64,
    pub ring: f64,
    pub mask_bridge: f64,
    pub mask: [Option<f64>; 2],
    pub vip: Vip,
    pub approved: Vec<String>,
    diameter: (f64, f64),
    drill: (f64, f64),
    through: bool,
}
impl ResolvedRule {
    pub fn new(req: &Value, active: &[i64]) -> Self {
        let r = if req["resolved_rules"].is_object() {
            &req["resolved_rules"]
        } else {
            &req["contract"]["manufacturing"]
        };
        let spans = if r["authorized_via_spans"].is_array() {
            &r["authorized_via_spans"]
        } else {
            &req["board"]["authorized_via_spans"]
        };
        let through = arr(&r["rule_conflicts"]).is_empty()
            && (!spans.is_array()
                || arr(spans).iter().any(|s| {
                    let layers = ids(s);
                    layers == active
                }));
        Self {
            same: f(&r["same_net_drill_clearance_mm"]),
            diff: f(&r["diff_net_drill_clearance_mm"]),
            plated: f(&r["hole_to_hole_plated_mm"]),
            hole_copper: f(&r["hole_to_copper_clearance_mm"]),
            drill_edge: f(&r["drill_to_edge_mm"]),
            copper_edge: f(&r["copper_to_edge_mm"]).max(f(&r["native_edge_mm"])),
            native_track: f(&r["native_track_mm"]),
            native_contact: f(&r["native_contact_mm"]),
            ring: f(&r["min_annular_ring_mm"]),
            mask_bridge: f(&r["min_solder_mask_bridge_mm"]),
            mask: [
                r["top_solder_expansion_mm"].as_f64(),
                r["bottom_solder_expansion_mm"].as_f64(),
            ],
            vip: match s(&r["via_in_pad_policy"]) {
                "forbid" => Vip::Forbidden,
                "allow" => Vip::Allow,
                _ => Vip::AuthorizedOnly,
            },
            approved: arr(&r["approved_via_structures"])
                .iter()
                .map(|v| s(v).to_owned())
                .collect(),
            diameter: (
                f(&r["via_min_diameter_mm"]),
                r["via_max_diameter_mm"].as_f64().unwrap_or(f64::INFINITY),
            ),
            drill: (
                f(&r["via_min_drill_mm"]),
                r["via_max_drill_mm"].as_f64().unwrap_or(f64::INFINITY),
            ),
            through,
        }
    }
    pub fn expressible(&self, diameter: f64, drill: f64) -> bool {
        let fits = |v: f64, (a, b): (f64, f64)| v + 1e-9 >= a && v <= b + 1e-9;
        self.through
            && drill > 0.
            && diameter > drill
            && fits(diameter, self.diameter)
            && fits(drill, self.drill)
            && diameter - drill + 1e-9 >= self.ring * 2.
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Permission {
    Allow,
    Avoid(f64),
    Deny,
    Validate,
}
impl Permission {
    fn from(v: &Value, mult: f64) -> Self {
        match s(v) {
            "forbid" => Self::Deny,
            "requires_validation" => Self::Validate,
            "prefer_avoid" => Self::Avoid(mult.max(1.)),
            _ => Self::Allow,
        }
    }
    pub fn permits(self) -> bool {
        matches!(self, Self::Allow | Self::Avoid(_))
    }
}
#[derive(Clone)]
pub struct LayerOperationPolicy {
    pub area: Option<Bounds>,
    filter: Vec<usize>,
    preferred_nets: Vec<usize>,
    pub track: Permission,
    pub drill: Permission,
    pub land: Permission,
    pub attach: Permission,
}
impl LayerOperationPolicy {
    pub fn compile(v: &Value, names: &mut HashMap<String, usize>) -> Self {
        let op = |k: &str| Permission::from(&v[k], f(&v["overflow_cost_multiplier"]));
        let mut selectors = |key: &str| {
            arr(&v[key])
                .iter()
                .map(|n| {
                    let next = names.len() + 1;
                    *names.entry(s(n).to_owned()).or_insert(next)
                })
                .collect()
        };
        Self {
            area: v["region_bbox"]
                .as_object()
                .map(|_| Bounds::parse(&v["region_bbox"])),
            filter: selectors("net_filter"),
            preferred_nets: selectors("preferred_nets"),
            track: op("route_track"),
            drill: op("drill_through"),
            land: op("place_via_land"),
            attach: op("attach_to_copper"),
        }
    }
    pub fn matches(&self, id: usize) -> bool {
        self.filter.is_empty() || self.filter.contains(&id)
    }
    pub fn track_cost(&self, id: usize) -> Permission {
        if self.preferred_nets.is_empty() || !self.track.permits() {
            self.track
        } else if self.preferred_nets.contains(&id) {
            Permission::Allow
        } else if matches!(self.track, Permission::Allow) {
            Permission::Avoid(1.15)
        } else {
            self.track
        }
    }
}

fn includes(span: &Value, l: i64) -> bool {
    arr(span).is_empty() || arr(span).iter().any(|x| x == l || x == 12)
}
pub(crate) fn on_layer(v: &Value, l: i64) -> bool {
    includes(&v["layer_ids"], l)
}
pub fn via_land(v: &Value, l: i64) -> bool {
    v["span_kind"] != "unknown_span"
        && on_layer(v, l)
        && includes(&v["conductive_span"], l)
        && !arr(&v["unused_inner_layers"]).iter().any(|x| x == l)
}
pub fn preserved(v: &Value) -> bool {
    v["locked"] == true || v["mutation_policy"] == "preserve" || v["span_kind"] == "unknown_span"
}
