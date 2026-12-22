use super::*;

fn fixture(net: &str, l: i64) -> Value {
    let ring = json!([[0., 0.], [14., 0.], [14., 6.], [0., 6.]]);
    json!({"pour_realization_mode":"conservative_preview","board":{"active_copper_layers":[1,l,8,2],
 "layer_operation_policies":[{"layer_id":l,"route_track":"forbid","drill_through":"allow"}],
 "geometry_regions":[{"kind":"board_outline","outer_ring_mm":ring},
 {"kind":"copper_zone","feature_role":"pour_intent","layer_ids":[l],"net":net,"outer_ring_mm":ring}],
 "components":[{"id":"u","x_mm":2.,"y_mm":3.,"pads":[
 {"pad_id":"a","net":net,"width_mm":0.5,"height_mm":0.5,"layer_id":1},
 {"pad_id":"b","net":net,"rel_x_mm":10.,"width_mm":0.5,"height_mm":0.5,"layer_id":1}]}]},
 "placement":{},"contract":{}})
}
fn routed(req: &Value) -> Value {
    let out = route(serde_json::from_value(req.clone()).unwrap()).unwrap();
    assert_eq!(out["feedback"]["converged"], true, "{out}");
    out
}
#[test]
fn vertical_fanout_is_label_independent() {
    let mut reference = None;
    for (net, l) in [("supply", 7), ("other", 19)] {
        let out = routed(&fixture(net, l));
        let m = &out["feedback"]["search_metrics"];
        assert_eq!(m["plane_fanout_vias"], 2, "{out}");
        assert_eq!(m["plane_islands_verified"], 1);
        let result = &out["result"];
        let sites: Vec<_> = arr(&result["vias"]).iter().map(xy).collect();
        assert!(arr(&result["tracks"]).iter().all(|t| t["layer_id"] != l));
        assert_eq!(reference.get_or_insert(sites.clone()), &sites);
    }
}
#[test]
fn split_requires_explicit_bridge() {
    let mut req = fixture("n", 7);
    req["board"]["geometry_regions"].as_array_mut().unwrap().push(json!({"kind":"keepout","layer_ids":[7],"prohibit_types":["COPPER"],"outer_ring_mm":[[6.,0.],[8.,0.],[8.,6.],[6.,6.]]}));
    let out = routed(&req);
    let m = &out["feedback"]["search_metrics"];
    assert_eq!(m["plane_splits_detected"], 1, "{out}");
    assert_eq!(m["plane_fanout_fallbacks"], 1);
    let tracks = arr(&out["result"]["tracks"]);
    let stubs: Vec<_> = tracks
        .iter()
        .filter(|t| (f(&t["start_x_mm"]) - 7.) * (f(&t["end_x_mm"]) - 7.) > 0.)
        .cloned()
        .collect();
    assert!(stubs.len() < tracks.len());
    let vias = arr(&out["result"]["vias"]);
    assert_eq!(
        arr(&views::inspect(&req, &stubs, vias)["partition"]["n"]).len(),
        2
    );
}
#[test]
fn late_antipads_disconnect_fanout() {
    let req = fixture("n", 7);
    let out = routed(&req);
    let mut vias = arr(&out["result"]["vias"]).to_vec();
    vias.extend((0..7).map(|i|json!({"id":format!("block{i}"),"net":"x","diameter_mm":0.8,"drill_mm":0.3,"x_mm":7.,"y_mm":i})));
    let report = views::inspect(&req, arr(&out["result"]["tracks"]), &vias);
    assert_eq!(arr(&report["partition"]["n"]).len(), 2, "{report}");
}
#[test]
fn stale_fill_cannot_join_pads() {
    let mut req = fixture("n", 7);
    req["board"]["geometry_regions"][1] = json!({"kind":"copper_zone","feature_role":"derived_fill","fill_validity":"stale","is_filled":true,"layer_ids":[1],"net":"n","outer_ring_mm":req["board"]["geometry_regions"][0]["outer_ring_mm"]});
    for mode in ["disabled", "conservative_preview"] {
        req["pour_realization_mode"] = json!(mode);
        assert_eq!(
            arr(&views::inspect(&req, &[], &[])["partition"]["n"]).len(),
            2
        );
    }
}

#[test]
fn out_of_pour_pad_needs_a_track() {
    let mut req = fixture("n", 7);
    req["board"]["geometry_regions"][1]["outer_ring_mm"] =
        json!([[0., 0.], [6., 0.], [6., 6.], [0., 6.]]);
    let out = routed(&req);
    let metrics = &out["feedback"]["search_metrics"];
    assert_eq!(metrics["plane_fanout_vias"], 1, "{out}");
    assert_eq!(metrics["plane_fanout_fallbacks"], 1);
}
