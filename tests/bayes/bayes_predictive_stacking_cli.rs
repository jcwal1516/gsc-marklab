#![cfg(feature = "cli")]

use std::fs;

use assert_cmd::Command;

#[test]
fn predictive_stacking_optimizes_patient_grouped_loo_densities() {
    let directory = tempfile::tempdir().expect("tempdir");
    let input = directory.path().join("log_densities.csv");
    let mut fixture = "patient_id,held_out_unit,model_a,model_b\n".to_owned();
    for index in 0..8 {
        let (a, b) = if index < 5 {
            (0.8_f64, 0.2_f64)
        } else {
            (0.2, 0.8)
        };
        fixture.push_str(&format!("p{index},patient,{},{}\n", a.ln(), b.ln()));
    }
    fs::write(&input, fixture).expect("fixture");
    let output = directory.path().join("result.json");

    Command::cargo_bin("marklab")
        .expect("binary")
        .args([
            "bayes",
            "predictive-stacking",
            "--input",
            input.to_str().expect("input path"),
            "--timeout-seconds",
            "30",
            "--out",
            output.to_str().expect("output path"),
        ])
        .assert()
        .success();

    let result: serde_json::Value =
        serde_json::from_slice(&fs::read(output).expect("result")).expect("JSON");
    assert_eq!(result["format"], "marklab.predictive_stacking");
    assert_eq!(result["held_out_unit"], "patient");
    assert_eq!(result["patient_count"], 8);
    let weights = result["weights"].as_array().unwrap();
    assert_eq!(weights.len(), 2);
    // With `a` patients favouring A and `b` favouring B, the mixture density of an A patient is
    // p = 0.2 + 0.6 w and that of a B patient is 1 - p, so p = a / (a + b) at the optimum.
    let weight_a = |a: f64, b: f64| (a / (a + b) - 0.2) / 0.6;
    let near = |value: &serde_json::Value, expected: f64| {
        let value = value.as_f64().unwrap();
        // WHY: the optimizer's objective tolerance of 1e-12 leaves about 4e-7 in a weight.
        assert!((value - expected).abs() < 1e-6, "{value} != {expected}");
    };
    near(&weights[0]["weight"], weight_a(5.0, 3.0));
    near(&weights[1]["weight"], 1.0 - weight_a(5.0, 3.0));
    assert!(
        (weights
            .iter()
            .map(|row| row["weight"].as_f64().unwrap())
            .sum::<f64>()
            - 1.0)
            .abs()
            < 1e-12
    );
    assert_eq!(
        result["grouped_mixture_log_predictive_density"]
            .as_array()
            .unwrap()
            .len(),
        8
    );
    let sensitivity = result["leave_one_patient_out_sensitivity"]
        .as_array()
        .unwrap();
    assert_eq!(sensitivity.len(), 2);
    let [without_a, without_b] = [weight_a(4.0, 3.0), weight_a(5.0, 2.0)];
    for (row, [minimum, maximum]) in sensitivity
        .iter()
        .zip([[without_a, without_b], [1.0 - without_b, 1.0 - without_a]])
    {
        near(&row["leave_one_patient_out_minimum"], minimum);
        near(&row["leave_one_patient_out_maximum"], maximum);
    }
    assert_eq!(
        result["weight_interpretation"],
        "predictive_optimization_weights_not_posterior_model_probabilities"
    );
}
