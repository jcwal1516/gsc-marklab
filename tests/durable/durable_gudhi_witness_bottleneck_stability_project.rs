#![cfg(feature = "cli")]

use crate::{
    durable_gudhi_witness_stability_project::dense_stability_spec, support::input_files::InputFiles,
};

#[test]
fn witness_bottleneck_stability_replays_without_more_gudhi_executions() {
    let request = serde_json::json!({
        "stability": {
            "points": [
                {"id":"a","coordinates_um":[0.0,0.0]},
                {"id":"b","coordinates_um":[2.0,0.0]},
                {"id":"c","coordinates_um":[0.0,2.0]},
                {"id":"d","coordinates_um":[2.0,2.0]},
                {"id":"e","coordinates_um":[1.0,1.0]}
            ],
            "landmark_method":"farthest_point",
            "landmark_count":3,
            "maximum_dimension":2,
            "nu":0,
            "max_scale_um":4.0,
            "coefficient_field":2,
            "maximum_simplices":1_000,
            "timeout_seconds":60,
            "perturbation_replicates":1,
            "maximum_coordinate_jitter_um":0.0,
            "seed":23,
            "minimum_landmark_id_match_fraction":1.0,
            "maximum_coverage_radius_change_um":0.0,
            "maximum_simplex_count_l1_change":0,
            "maximum_total_persistence_change_um_squared":0.0,
            "maximum_backend_executions":2,
            "maximum_total_point_work":10,
            "maximum_total_simplex_budget":2_000,
            "maximum_total_timeout_seconds":120
        },
        "maximum_bottleneck_distance_um_squared":0.0,
        "maximum_bottleneck_comparisons":3,
        "maximum_bottleneck_interval_budget":6_000,
        "maximum_bottleneck_backend_executions":1,
        "bottleneck_timeout_seconds":60,
        "maximum_total_backend_executions":3
    });
    let inputs = InputFiles::new(&[("--input", &request.to_string())]);
    inputs.assert_replays("witness-persistence-bottleneck-stability");
}

#[test]
fn dense_witness_bottleneck_stability_above_one_mib_replays_without_more_gudhi_executions() {
    let request = serde_json::json!({
        "stability": dense_stability_spec(),
        "maximum_bottleneck_distance_um_squared":1000000000.0,
        "maximum_bottleneck_comparisons":3,
        "maximum_bottleneck_interval_budget":3_000_000,
        "maximum_bottleneck_backend_executions":1,
        "bottleneck_timeout_seconds":180,
        "maximum_total_backend_executions":3
    });
    let inputs = InputFiles::new(&[("--input", &request.to_string())]);
    let result = inputs.replay_bytes("witness-persistence-bottleneck-stability");
    assert!(result.len() > 1024 * 1024);
}
