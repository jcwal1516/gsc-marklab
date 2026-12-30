#![cfg(feature = "cli")]

use crate::{durable_gudhi_witness_project::dense_field, support::input_files::InputFiles};

#[test]
fn witness_stability_replays_without_more_gudhi_executions() {
    let spec = serde_json::json!({
        "points":[
            {"id":"a","coordinates_um":[0.0]},
            {"id":"b","coordinates_um":[1.0]},
            {"id":"c","coordinates_um":[2.0]},
            {"id":"d","coordinates_um":[3.0]},
            {"id":"e","coordinates_um":[4.0]}
        ],
        "landmark_method":"farthest_point",
        "landmark_count":3,
        "maximum_dimension":1,
        "nu":0,
        "max_scale_um":1.0,
        "coefficient_field":2,
        "maximum_simplices":100,
        "timeout_seconds":30,
        "perturbation_replicates":2,
        "maximum_coordinate_jitter_um":0.1,
        "seed":20260829,
        "minimum_landmark_id_match_fraction":0.66,
        "maximum_coverage_radius_change_um":0.25,
        "maximum_simplex_count_l1_change":10,
        "maximum_total_persistence_change_um_squared":1.0,
        "maximum_backend_executions":3,
        "maximum_total_point_work":15,
        "maximum_total_simplex_budget":300,
        "maximum_total_timeout_seconds":90
    });
    let inputs = InputFiles::new(&[("--input", &spec.to_string())]);
    let result = inputs.assert_replays("witness-persistence-stability");
    assert_eq!(result["format"], "marklab.witness_persistence_stability");
    assert_eq!(result["backend_executions"], 3);
    let replicates = result["perturbations"]
        .as_array()
        .expect("replicate results");
    assert_eq!(replicates.len(), 2);
    for replicate in replicates {
        assert!(
            replicate["coverage_radius_change_um"].as_f64().unwrap() > 0.0,
            "a perturbed replicate reused the original points: {replicate}"
        );
    }
}

#[test]
fn dense_witness_stability_above_one_mib_replays_without_more_gudhi_executions() {
    let inputs = InputFiles::new(&[("--input", &dense_stability_spec().to_string())]);
    let result = inputs.replay_bytes("witness-persistence-stability");
    assert!(result.len() > 1024 * 1024);
}

/// Its result is larger than 1 MiB.
pub fn dense_stability_spec() -> serde_json::Value {
    serde_json::json!({
        "points":dense_field(),
        "landmark_method":"farthest_point",
        "landmark_count":64,
        "maximum_dimension":2,
        "nu":0,
        "max_scale_um":200.0,
        "coefficient_field":2,
        "maximum_simplices":500000,
        "timeout_seconds":180,
        "perturbation_replicates":1,
        "maximum_coordinate_jitter_um":1.0,
        "seed":20260830,
        "minimum_landmark_id_match_fraction":0.5,
        "maximum_coverage_radius_change_um":25.0,
        "maximum_simplex_count_l1_change":500000,
        "maximum_total_persistence_change_um_squared":1000000000.0,
        "maximum_backend_executions":2,
        "maximum_total_point_work":1024,
        "maximum_total_simplex_budget":1000000,
        "maximum_total_timeout_seconds":360
    })
}
