use crate::geometry::{Pad, Pt};
use serde::Deserialize;
use serde_json::{json, Value};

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
"supports_polygon_regions":true,"supports_typed_endpoints":true,"supports_rigid_rotation":false,"supports_benders_cuts":false,"supports_coupled_diff_pair":true,"supports_4layer_plane_fanout":true,"supports_local_window":true,"supports_witness_levels":["HEURISTIC_CONGESTION","OBSERVED_GEOM_VIOLATION","CAPACITY_CUT_PROOF"]}).to_string()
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
#[cfg(test)]
pub fn ends(t: &Value) -> (Pt, Pt) {
    (
        (f(&t["start_x_mm"]), f(&t["start_y_mm"])),
        (f(&t["end_x_mm"]), f(&t["end_y_mm"])),
    )
}
pub fn xy(v: &Value) -> Pt {
    (f(&v["x_mm"]), f(&v["y_mm"]))
}
#[derive(Clone, Copy)]
pub struct Rule {
    pub width: f64,
    pub drill: f64,
    pub diameter: f64,
}
pub fn rule(r: &Value, n: &str) -> Rule {
    let b = &r["board"];
    if let Some(c) = arr(&r["contract"]["net_classes"])
        .iter()
        .find(|c| arr(&c["nets"]).iter().any(|v| v == n))
    {
        Rule {
            width: f(&c["width_mm"]),
            drill: c["via_drill_mm"].as_f64().unwrap_or(0.3),
            diameter: c["via_diameter_mm"].as_f64().unwrap_or(0.6),
        }
    } else {
        Rule {
            width: b["default_track_width_mm"].as_f64().unwrap_or(0.2),
            drill: b["default_via_drill_mm"].as_f64().unwrap_or(0.3),
            diameter: b["default_via_diameter_mm"].as_f64().unwrap_or(0.6),
        }
    }
}
