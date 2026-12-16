use coopt_router_rs::route;
use serde_json::{json, Value};
fn request() -> Value {
    let part = |id: &str, x: f64| {
        json!({"id":id,"designator":id,"x_mm":x,"y_mm":4.,
 "pads":[{"pad_id":"p","pad_number":"p","net":"trace","width_mm":0.4,"height_mm":0.4,"layer_id":1}]})
    };
    json!({"board":{"components":[part("a",1.),part("b",11.),null],
 "geometry_regions":[{"kind":"board_outline","outer_ring_mm":[[0,0],[12,0],[12,8],[0,8]]},null],
 "active_copper_layers":[1,2]},"placement":{},"contract":{}})
}
fn run(req: Value) -> Value {
    route(serde_json::from_value(req).unwrap()).unwrap()
}
#[test]
fn geometry_proof_requires_independent_evidence_and_no_timeout() {
    let mut req = request();
    req["board"]["geometry_regions"][1] = json!({"kind":"keepout","prohibit_types":["TRACK","VIA"],"outer_ring_mm":[[0,2],[3,2],[3,6],[0,6]]});
    let proof = |v: &Value| {
        v["feedback"]["witnesses"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["evidence_level"] == "CAPACITY_CUT_PROOF")
    };
    assert!(proof(&run(req.clone())));
    req["resolved_rules"] = json!({"unverified_rules":["unknown"]});
    assert!(!proof(&run(req.clone())));
    req["resolved_rules"] = Value::Null;
    req["time_budget_s"] = json!(0.);
    let response = run(req);
    assert!(!proof(&response));
    assert_eq!(
        response["feedback"]["route_failures"][0]["code"],
        "Deadline"
    );
    assert_eq!(response["feedback"]["solve_status"], "budget_exhausted");
}
#[test]
fn pour_keepout_does_not_prove_a_sealed_pad_when_a_different_wall_blocks_routing() {
    let mut req = request();
    let regions = req["board"]["geometry_regions"].as_array_mut().unwrap();
    regions[1] = json!({"kind":"keepout","prohibit_types":["COPPER"],
        "outer_ring_mm":[[0,2],[3,2],[3,6],[0,6]]});
    regions.push(json!({"kind":"keepout","prohibit_types":["TRACK","VIA"],
        "outer_ring_mm":[[5,0],[7,0],[7,8],[5,8]]}));
    let response = run(req);
    let feedback = &response["feedback"];
    assert_eq!(feedback["connected_endpoints"], 0);
    assert!(feedback["witnesses"]
        .as_array()
        .unwrap()
        .iter()
        .all(|w| w["kind"] != "keepout_clearance"));
}

#[test]
fn detour_around_keepout() {
    let mut req = request();
    req["board"]["geometry_regions"][1] = json!({"kind":"keepout","prohibit_types":["TRACK","VIA"],"outer_ring_mm":[[5,3],[7,3],[7,5],[5,5]]});
    req["board"]["components"][2] = json!({"id":"obstacle","x_mm":3.,"y_mm":4.,
 "pads":[{"pad_id":"q","pad_number":"q","net":"foreign","width_mm":0.4,"height_mm":0.4}]});
    let result = run(req);
    assert_eq!(result["feedback"]["connected_endpoints"], 3, "{result}");
    let mut length = 0.;
    for t in result["result"]["tracks"].as_array().unwrap() {
        let delta = |k: &str| {
            t[format!("start_{k}_mm")].as_f64().unwrap()
                - t[format!("end_{k}_mm")].as_f64().unwrap()
        };
        let (x, y) = (delta("x").abs(), delta("y").abs());
        assert!(x.min(y) < 1e-7 || (x - y).abs() < 1e-7);
        length += x.hypot(y);
    }
    assert!(length > 10., "{result}");
}
#[test]
fn plane_fanout() {
    let mut req = request();
    req["board"]["plane_layer_nets"] = json!({"7":"trace"});
    req["board"]["active_copper_layers"] = json!([1, 7, 8, 2]);
    for filled in [true, false] {
        req["board"]["geometry_regions"][1] = json!({"kind":"copper_zone","is_filled":filled,"net":"trace",
 "layer_ids":[7],"outer_ring_mm":[[0,0],[12,0],[12,8],[0,8]]});
        let result = run(req.clone());
        assert_eq!(result["feedback"]["connected_endpoints"], 2, "{result}");
        assert_eq!(
            result["result"]["vias"].as_array().unwrap().len(),
            2,
            "{result}"
        );
        assert_eq!(
            result["feedback"]["search_metrics"]["escape_commits"], 2,
            "{result}"
        );
        if !filled {
            assert!(result["result"]["tracks"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["layer_id"] == 7));
        }
    }
}

#[test]
fn plane_fanout_written_bores_have_positive_margin_on_both_fill_states() {
    let mut req = request();
    let centers = [(1., 2.), (10., 5.)];
    for (i, (x, y)) in centers.into_iter().enumerate() {
        req["board"]["components"][i]["x_mm"] = json!(x);
        req["board"]["components"][i]["y_mm"] = json!(y);
    }
    req["board"]["plane_layer_nets"] = json!({"7":"trace"});
    req["board"]["active_copper_layers"] = json!([1, 7, 8, 2]);
    for filled in [true, false] {
        req["board"]["geometry_regions"][1] = json!({"kind":"copper_zone","is_filled":filled,
            "net":"trace","layer_ids":[7],"outer_ring_mm":[[0.5,0.5],[11.5,0.5],[11.5,7.5],[0.5,7.5]]});
        let response = run(req.clone());
        assert_eq!(response["feedback"]["connected_endpoints"], 2, "{response}");
        let vias = response["result"]["vias"].as_array().unwrap();
        assert_eq!(vias.len(), 2, "{response}");
        for via in vias {
            assert_eq!(via["net"], "trace");
            let rounded = |key: &str| (via[key].as_f64().unwrap() * 1000.).round() / 1000.;
            let drill_radius = rounded("drill_mm") * 0.5;
            for (x, y) in centers {
                let dx = ((rounded("x_mm") - x).abs() - 0.2).max(0.);
                let dy = ((rounded("y_mm") - y).abs() - 0.2).max(0.);
                assert!(dx.hypot(dy) - drill_radius > 0.001, "{via}");
            }
        }
        if !filled {
            assert!(response["result"]["tracks"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["layer_id"] == 7));
        }
    }
}

#[test]
fn f22_shared_via_is_reused_by_two_physical_branches() {
    let mut req = request();
    req["board"]["geometry_regions"]
        .as_array_mut()
        .unwrap()
        .pop();
    req["board"]["plane_layer_nets"] = json!({"2":"trace"});
    for (i, (x, y, layer)) in [(3., 3., 1), (3., 5., 1), (10., 4., 2)]
        .into_iter()
        .enumerate()
    {
        req["board"]["components"][i] = json!({"id":format!("land{i}"),"x_mm":x,"y_mm":y,
            "pads":[{"pad_id":"p","pad_number":"p","net":"trace","width_mm":0.4,"height_mm":0.4,"layer_id":layer}]});
    }
    req["board"]["vias"] = json!([{"id":"junction","net":"trace","x_mm":3.,"y_mm":4.,"diameter_mm":0.6,"drill_mm":0.3,"locked":true}]);
    req["board"]["tracks"] = json!([{"id":"trunk","net":"trace","start_x_mm":3.,"start_y_mm":4.,"end_x_mm":10.,"end_y_mm":4.,"width_mm":0.2,"layer_id":2,"locked":true}]);
    let result = run(req.clone());
    assert_eq!(result["result"]["vias"], req["board"]["vias"], "{result}");
    assert_eq!(result["feedback"]["connected_endpoints"], 3, "{result}");
    assert_eq!(
        result["feedback"]["search_metrics"]["escape_commits"], 2,
        "{result}"
    );
}

#[test]
fn blocked_land_names_foreign_copper() {
    let mut req = request();
    req["board"]["geometry_regions"]
        .as_array_mut()
        .unwrap()
        .pop();
    req["board"]["components"][2] = json!({"id":"wall","x_mm":1.,"y_mm":4.,
        "pads":[{"pad_id":"block","pad_number":"q","net":"foreign","width_mm":0.6,"height_mm":0.6}]});
    let response = run(req);
    let failure = &response["feedback"]["route_failures"][0];
    assert_eq!(failure["code"], "NoLegalContact");
    assert_eq!(failure["top_blockers"][0]["object_id"], "wall:q:block");
    assert!(failure["min_margin_mm"].as_f64().unwrap() < 0.);
}
