/// The Phase 1 binary implements capability discovery only.
pub fn describe() -> String {
    format!(
        concat!(
            r#"{{"engine_name":"{}","engine_version":"{}","protocol_version":"2.0","role":"routing","#,
            r#""supports_polygon_regions":false,"supports_typed_endpoints":false,"supports_rigid_rotation":false,"#,
            r#""supports_benders_cuts":false,"supports_coupled_diff_pair":false,"supports_4layer_plane_fanout":false,"#,
            r#""supports_local_window":false,"supports_witness_levels":[]}}"#,
        ),
        env!("CARGO_PKG_NAME"),
        env!("CARGO_PKG_VERSION"),
    )
}
