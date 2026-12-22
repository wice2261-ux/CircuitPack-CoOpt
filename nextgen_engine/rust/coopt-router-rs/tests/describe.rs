use std::process::Command;

#[test]
fn reports_protocol_v2_routing_capabilities() {
    let output = Command::new(env!("CARGO_BIN_EXE_coopt-router-rs"))
        .arg("--describe")
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(r#""protocol_version":"2.0""#));
    assert!(stdout.contains(r#""engine_version":"0.2.0""#));
    assert!(stdout.contains(r#""role":"routing""#));
    assert!(stdout.contains(r#""supports_polygon_regions":true"#));
}

#[test]
fn rejects_empty_input() {
    let output = Command::new(env!("CARGO_BIN_EXE_coopt-router-rs"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
}
