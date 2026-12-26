#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn five_positive_pairs_match_exact_hidden_bias_bounds() {
    let sets = (0..5)
        .map(|index| {
            serde_json::json!({
                "set_id": format!("s{index}"),
                "observations": [
                    {"unit_id": format!("t{index}"), "treatment": true, "outcome": 1.0},
                    {"unit_id": format!("c{index}"), "treatment": false, "outcome": 0.0}
                ]
            })
        })
        .collect::<Vec<_>>();
    let input = serde_json::json!({
        "matched_sets": sets,
        "gamma_grid": [1.0, 2.0, 4.0],
        "alpha": 0.05,
        "maximum_set_gamma_evaluations": 100
    });
    let result = run("causal rosenbaum-sign-sensitivity", input.to_string());
    assert_eq!(
        result["format"],
        "marklab.rosenbaum_matched_pair_sign_sensitivity"
    );
    assert_eq!(result["positive_differences"], 5);
    assert_eq!(result["ties"], 0);
    assert_close(
        result["curve"][0]["upper_p_value"].as_f64().unwrap(),
        0.5_f64.powi(5),
    );
    assert_close(
        result["curve"][1]["lower_p_value"].as_f64().unwrap(),
        (1.0_f64 / 3.0).powi(5),
    );
    assert_close(
        result["curve"][1]["upper_p_value"].as_f64().unwrap(),
        (2.0_f64 / 3.0).powi(5),
    );
    assert_close(
        result["curve"][2]["upper_p_value"].as_f64().unwrap(),
        0.8_f64.powi(5),
    );
    assert_eq!(result["critical_gamma"], 1.0);
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1.0e-12,
        "{actual} != {expected}"
    );
}
