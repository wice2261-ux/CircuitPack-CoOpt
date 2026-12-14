use coopt_router_rs::{route, transaction::ImmutableBase, views::ElectricalConnectivityView};
use serde_json::{json, Value};

fn crossing() -> Value {
    // Non-consecutive copper IDs exercise the same code on an inner layer.
    let stack = [3, 7, 9, 11];
    let layer = stack[1];
    let land = |key: &str, x: f64| {
        json!({"id":key,"designator":key,"x_mm":x,"y_mm":3.,
        "pads":[{"pad_id":key,"pad_number":key,"net":"through","width_mm":0.4,
        "height_mm":0.4,"layer_id":layer}]})
    };
    json!({"board":{"active_copper_layers":stack,"components":[land("west",2.),land("east",6.)],
        "tracks":[{"id":"prior","net":"through","layer_id":layer,"start_x_mm":2.,"end_x_mm":6.,
        "start_y_mm":3.,"end_y_mm":3.,"width_mm":0.2}],
        "geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[8,0],[8,7],[0,7]]},
        {"kind":"keepout","layer_ids":[layer],"prohibit_types":["TRACK","VIA"],
        "outer_ring_mm":[[3.7,2.7],[4.3,2.7],[4.3,3.3],[3.7,3.3]]}]},
        "local_window":{"min_x_mm":3.,"min_y_mm":1.,"max_x_mm":5.,"max_y_mm":6.},
        "placement":{},"contract":{},"target_nets":["through"]})
}

#[test]
fn exterior_endpoints_are_still_connected_after_local_detour() {
    let req = crossing();
    let response = route(serde_json::from_value(req.clone()).unwrap()).unwrap();
    let result = &response["result"];
    let tracks = result["tracks"].as_array().unwrap();
    assert!(tracks.len() > 3, "{result}");
    assert_eq!(tracks[0]["end_x_mm"], 3.);
    assert_eq!(tracks[1]["start_x_mm"], 5.);
    let base = ImmutableBase::from_routing(&req, tracks, result["vias"].as_array().unwrap());
    let graph = ElectricalConnectivityView::new(&base.view());
    assert_eq!(graph.partition["through"].len(), 1);
    assert_eq!(graph.partition["through"][0].len(), 2);
    assert_eq!(
        response["feedback"]["search_metrics"]["leaf_ripup_attempts"],
        0
    );
}

#[test]
fn window_cannot_modify_out_of_scope_or_frozen_copper() {
    for mode in 0..3 {
        let mut req = crossing();
        match mode {
            0 => req["target_nets"] = json!([]),
            1 => req["contract"]["run_policy"]["routing_retention"] = json!("preserve_existing"),
            _ => req["time_budget_s"] = json!(0.),
        }
        let response = route(serde_json::from_value(req.clone()).unwrap()).unwrap();
        assert_eq!(response["result"]["tracks"], req["board"]["tracks"]);
    }
}
