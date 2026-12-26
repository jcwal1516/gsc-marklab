#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

fn sparse_car_spec(seed: u64, maximum_work: u64) -> serde_json::Value {
    serde_json::json!({
        "graph_definition": "symmetric three-region chain with preserved unit weights",
        "coordinate_frame": "synthetic_region_index",
        "observations": [
            {"region_id": "r1", "prior_mean": 0.2, "value": 1.2, "noise_sd": 0.5},
            {"region_id": "r2", "prior_mean": -0.1, "value": null, "noise_sd": 0.8},
            {"region_id": "r3", "prior_mean": 0.3, "value": -0.4, "noise_sd": 0.7}
        ],
        "edges": [
            {"source_region": "r1", "target_region": "r2", "weight": 1.0},
            {"source_region": "r2", "target_region": "r1", "weight": 1.0},
            {"source_region": "r2", "target_region": "r3", "weight": 1.0},
            {"source_region": "r3", "target_region": "r2", "weight": 1.0}
        ],
        "rho": 0.6,
        "tau": 1.4,
        "draws": 4096,
        "seed": seed,
        "solve_tolerance": 1.0e-10,
        "maximum_iterations": 100,
        "maximum_work": maximum_work,
        "memory_budget_bytes": 4194304
    })
}

#[test]
fn sparse_car_direct_fit_and_durable_replay_share_the_native_result() {
    let mut inputs =
        InputFiles::new(&[("--input", &sparse_car_spec(20260912, 1_000_000).to_string())]);
    let bytes = inputs.replay_bytes("sparse-car-fit");
    assert_eq!(bytes, inputs.run_bytes("bayes sparse-car-fit"));
    let result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(result["format"], "marklab.sparse_car_fit");
    assert_eq!(result["version"], 1);
    assert_eq!(result["fit_state"], "complete");
    let regions = result["regions"].as_array().expect("region results");
    assert_eq!(regions.len(), 3);
    assert!(regions.iter().any(|region| region["region_id"] == "r2"));
    for region in regions {
        for field in [
            "posterior_mean",
            "posterior_sd",
            "lower_95",
            "upper_95",
            "predictive_sd",
            "sd_mcse",
        ] {
            assert!(region[field].as_f64().is_some(), "finite {field}");
        }
    }

    inputs.write("--input", sparse_car_spec(20260913, 1_000_000).to_string());
    inputs.assert_executes_again("sparse-car-fit");

    let mut rejected_spec = sparse_car_spec(20260912, 1_000_000);
    rejected_spec["memory_budget_bytes"] = serde_json::json!(1);
    InputFiles::new(&[("--input", &rejected_spec.to_string())])
        .assert_project_rejected("sparse-car-fit");
}
