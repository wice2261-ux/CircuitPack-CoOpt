use super::*;

fn fixture(mode: &str) -> Value {
    let xy = |x: f64, y: f64| match mode {
        "rotate90" => (10. - y, x),
        "rotate180" => (10. - x, 10. - y),
        "mirror" => (10. - x, y),
        _ => (x, y),
    };
    let prefix = if mode == "designators" {
        "changed"
    } else {
        "part"
    };
    let mut row = vec![];
    let mut pin = |id: String, n: &str, x, y, width| {
        let (x, y) = xy(x, y);
        let height = if id == "left" || id == "right" {
            2.6
        } else {
            0.2
        };
        let (w, h) = if mode == "rotate90" {
            (height, width)
        } else {
            (width, height)
        };
        row.push(json!({"pad_id":id,"pad_number":id,"net":n,"layer_id":1,"shape":"RECT","rel_x_mm":x-5.,"rel_y_mm":y-5.,"width_mm":w,"height_mm":h}));
    };
    let mut parts = vec![];
    let mut nets = vec![];
    for i in 0..5 {
        let x = 4. + 0.5 * i as f64;
        let n = if mode == "nets" {
            format!("renamed{}", 9 - i)
        } else if mode == "mixed" && i == 1 {
            "n0".into()
        } else {
            format!("n{i}")
        };
        pin(i.to_string(), &n, x, 4., 0.2);
        if mode == "mixed" && i == 1 {
            continue;
        }
        let (x, y) = xy(x, 7.);
        let id = format!("{prefix}{i}");
        parts.push(json!({"id":id,"designator":id,"layer":"BOTTOM","layer_id":2,"x_mm":x,"y_mm":y,"pads":[{"pad_id":id,"net":n,"layer_id":2,"shape":"RECT","width_mm":0.2,"height_mm":0.2}]}));
        nets.push(n);
    }
    pin("left".into(), "guardL", 3.4, 5.2, 0.2);
    pin("right".into(), "guardR", 6.6, 5.2, 0.2);
    pin("back".into(), "guardB", 5., 3.5, 3.2);
    if mode == "sealed" {
        pin("seal".into(), "guardC", 5., 4.4, 0.2)
    }
    parts.insert(
        0,
        json!({"id":prefix,"designator":prefix,"x_mm":5.,"y_mm":5.,"pads":row}),
    );
    let mut req = json!({"board":{"components":parts,"active_copper_layers":[1,2],"default_track_width_mm":0.08,"default_via_diameter_mm":0.6,"default_clearance_mm":0.15,"geometry_regions":[{"kind":"board_outline","region_id":"outline","outer_ring_mm":[[0,0],[10,0],[10,10],[0,10]]}]},"target_nets":nets,"placement":{},"contract":{}});
    if mode == "mixed" {
        req["board"]["geometry_regions"].as_array_mut().unwrap().push(json!({"region_id":"divider","kind":"keepout","layer_ids":[1],"prohibit_types":["TRACK"],"outer_ring_mm":[[4.24,3.85],[4.26,3.85],[4.26,4.15],[4.24,4.15]]}));
        req["contract"]["net_classes"] = json!([{"nets":["n4"],"width_mm":0.08,"clearance_mm":0.15,"independent_branches":true}]);
    }
    req
}
fn check(mode: &str) -> Value {
    let req = fixture(mode);
    let out = route(serde_json::from_value(req).unwrap()).unwrap();
    let f = &out["feedback"];
    let m = &f["search_metrics"];
    let vias = arr(&out["result"]["vias"]);
    let expected = if mode == "sealed" { 4 } else { 5 };
    assert!(
        m["joint_escape_clusters"].as_u64().unwrap() > 0
            && m["joint_escape_commits"].as_u64().unwrap() > 0
            && m["joint_escape_pins_escaped"].as_u64().unwrap() >= expected,
        "{mode} {m} {vias:?}"
    );
    if mode == "sealed" {
        assert_eq!(f["unrouted_nets"], json!(["n2"]));
        assert!(vias.iter().all(|v| v["net"] != "n2"))
    } else {
        assert_eq!(f["converged"], true, "{mode} {f} {vias:?}");
        assert_eq!(f["connected_endpoints"], f["total_endpoints"]);
    }
    if mode != "mixed" {
        let axis = if mode == "rotate90" { "x_mm" } else { "y_mm" };
        assert!(
            vias.iter().any(|v| vias
                .iter()
                .any(|u| (protocol::f(&u[axis]) - protocol::f(&v[axis])).abs() >= 0.5)),
            "{vias:?}"
        );
    }
    out
}
#[test]
fn staggered_row() {
    check("");
}
#[test]
fn transformed_rows() {
    for mode in ["rotate90", "rotate180", "mirror", "nets", "designators"] {
        check(mode);
    }
}
#[test]
fn sealed_pin() {
    check("sealed");
}
#[test]
fn shared_and_independent() {
    let result = check("mixed");
    assert_eq!(arr(&result["result"]["vias"]).len(), 4);
    let req = fixture("mixed");
    let mut run = Session {
        req: &req,
        world: World::new(&req),
        tracks: vec![],
        vias: vec![],
        layers: vec![1, 2],
        pitch: 0.15,
        deadline: Instant::now() + Duration::from_secs(2),
        prices: vec![],
        ids: Default::default(),
        metrics: Default::default(),
        telemetry: Default::default(),
        failures: vec![],
        escapes: Default::default(),
    };
    let pads = geometry::pads(&req);
    let dense = escape::dense_pads(&run, &pads);
    let targets: Vec<_> = pads.iter().filter(|p| p.net.starts_with('n')).collect();
    run.allocate(&targets, None, &dense, run.deadline);
    let users = &run.escapes.users;
    assert!(
        users
            .values()
            .any(|u| u.len() == 2 && u.iter().all(|s| s.starts_with("shared:"))),
        "{users:?}"
    );
    let private: Vec<_> = users
        .values()
        .filter(|u| u.iter().any(|s| s.starts_with("private:")))
        .collect();
    assert_eq!(private.len(), 1);
    assert_eq!(private[0].len(), 1);
}
