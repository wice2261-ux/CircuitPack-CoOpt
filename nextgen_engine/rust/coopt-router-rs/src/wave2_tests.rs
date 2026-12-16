use super::*;

fn chain(case: &str) -> Value {
    let fixtures: Value = serde_json::from_str(include_str!("../../../tests/m5_chains.json")).unwrap();
    let output = route(serde_json::from_value(fixtures[case].clone()).unwrap()).unwrap();
    let feedback = &output["feedback"];
    let rows = &feedback["diff_pair_diagnostics"];
    assert_eq!(feedback["converged"], true, "{rows}");
    assert!(arr(rows).iter().any(|row| {
        row["link_kind"] == "transaction_commit" && row["outcome"] == "committed"
    }), "{rows}");
    feedback["search_metrics"].clone()
}

#[test]
fn folded_chain_backtracks() {
    let metrics = chain("fold");
    assert!(f(&metrics["dp_backtrack_commits"]) >= 1., "{metrics}");
    assert!(f(&metrics["dp_backtrack_attempts"]) >= f(&metrics["dp_backtrack_commits"]));
}

#[test]
fn redundant_lands_commit() {
    assert_eq!(chain("lands")["dp_backtrack_commits"], 0);
}
