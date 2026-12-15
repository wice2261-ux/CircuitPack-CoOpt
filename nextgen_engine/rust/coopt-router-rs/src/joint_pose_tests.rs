use super::*;

#[test]
fn moving_out_of_the_blocked_launch_requires_a_turn() {
    let mut req: Value = serde_json::from_str(include_str!("../../../tests/m5_joint_pose.json")).unwrap();
    let solve = |input: &Value| {
        let out = route(serde_json::from_value(input.clone()).unwrap()).unwrap();
        out["feedback"]["converged"] == true
    };
    assert!(!solve(&req));
    req["placement"]["poses"] = json!([{
        "comp_id":"A","x_mm":2.2,"y_mm":1.7,"layer":"TOP","angle_deg":180.
    }]);
    assert!(!solve(&req));
    req["placement"]["poses"][0]["angle_deg"] = json!(0.);
    assert!(solve(&req));
}
