#![cfg(feature = "cli")]

use super::fixtures::on_path;
use crate::support::command::run;

#[test]
fn exact_heat_kernel_has_identity_zero_time_and_diffusion_oracles() {
    let result = run(
        "graph heat",
        on_path(serde_json::json!({
            "times": [0.0, 1.0],
            "diffusion_pairs": [{"source_id": "a", "target_id": "c"}]
        })),
    );
    assert_eq!(result["format"], "marklab.graph_heat");
    let at_zero = &result["times"][0];
    assert_eq!(at_zero["time"], 0.0);
    for row in 0..3 {
        for column in 0..3 {
            let expected = if row == column { 1.0 } else { 0.0 };
            assert!((at_zero["kernel"][row][column].as_f64().unwrap() - expected).abs() < 1e-10);
        }
    }
    for (actual, expected) in at_zero["applied_signal"]
        .as_array()
        .unwrap()
        .iter()
        .zip([1.0, 0.0, -1.0])
    {
        assert!((actual.as_f64().unwrap() - expected).abs() < 1e-10);
    }
    for value in at_zero["heat_kernel_signature"].as_array().unwrap() {
        assert!((value.as_f64().unwrap() - 1.0).abs() < 1e-10);
    }
    assert!(
        (at_zero["diffusion_distances"][0]["distance"]
            .as_f64()
            .unwrap()
            - 2.0_f64.sqrt())
        .abs()
            < 1e-10
    );
    let at_one = &result["times"][1];
    for row in at_one["kernel"].as_array().unwrap() {
        let sum = row
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .sum::<f64>();
        assert!((sum - 1.0).abs() < 1e-10);
    }
    let smoothed_energy = at_one["applied_signal"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap().powi(2))
        .sum::<f64>();
    assert!(smoothed_energy < 2.0);
}
