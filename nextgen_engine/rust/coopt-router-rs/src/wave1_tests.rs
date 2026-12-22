//! Reuse the exact geometry audited independently in Python.
use super::*;

fn repair(case: &str, expected: bool) -> Value {
    let fixtures: Value = serde_json::from_str(include_str!("../../../tests/m5_repairs.json")).unwrap();
    let req = &fixtures[case];
    let output = route(serde_json::from_value(req.clone()).unwrap()).unwrap();
    let feedback = &output["feedback"];
    assert_eq!(feedback["converged"], expected, "{feedback}");
    if expected {
        assert_eq!(feedback["connected_endpoints"], feedback["total_endpoints"]);
    } else {
        for kind in ["tracks", "vias"] {
            assert_eq!(output["result"][kind], req["previous_routing"][kind]);
        }
    }
    feedback["search_metrics"].clone()
}

#[test]
fn three_way_trunk() {
    let m = repair("trunk", true);
    assert_eq!(m["leaf_ripup_commits"], 0);
    assert_eq!(m["trunk_repair_commits"], 1);
}

#[test]
fn two_net_exchange() {
    let m = repair("exchange", true);
    assert_eq!(f(&m["leaf_ripup_commits"]) + f(&m["trunk_repair_commits"]), 1.);
}

#[test]
fn cyclic_conflict() {
    let m = repair("cycle", true);
    assert_eq!(m["multinet_repair_commits"], 1);
    assert!(f(&m["multinet_repair_attempts"]) >= 2.);
}

#[test]
fn shared_via() {
    assert_eq!(repair("shared", true)["trunk_repair_commits"], 1);
}

#[test]
fn shared_via_rollback() {
    assert!(f(&repair("rollback", false)["trunk_repair_rollbacks"]) > 0.);
}

#[test]
fn impossible_channel() {
    assert_eq!(repair("impossible", false)["trunk_repair_commits"], 0);
}

#[test]
fn historical_trap() {
    let solve = |mode: &str| {
        let mut req: Value = serde_json::from_str(include_str!("../../../tests/m5_history.json")).unwrap();
        req["negotiation_mode"] = json!(mode);
        route(serde_json::from_value(req).unwrap()).unwrap()
    };
    let full = solve("full");
    let present = solve("present_only");
    let off = solve("off");
    assert_eq!(full["feedback"]["connected_endpoints"], 4);
    for run in [&present, &off] {
        assert!(run["feedback"]["connected_endpoints"].as_u64().unwrap() < 4);
    }
    assert_eq!(full["feedback"]["converged"], true, "{full}");
    assert_eq!(present["feedback"]["converged"], false, "{present}");
    assert!(f(&full["feedback"]["search_metrics"]["congestion_history_updates"]) > 0.);
    assert_eq!(present["feedback"]["search_metrics"]["congestion_history_updates"], 0);
}
