#![cfg(feature = "cli")]

use crate::support::command::run_twice;

#[test]
fn nested_monte_carlo_eig_matches_gaussian_oracle_and_replays() {
    let input = serde_json::json!({
        "candidate_id": "unit_sensitivity",
        "prior_mean": 0.0,
        "prior_sd": 1.0,
        "sensitivity": 1.0,
        "noise_sd": 1.0,
        "outer_samples": 1000,
        "inner_samples": 500,
        "seed": 20260825,
        "maximum_likelihood_evaluations": 600000
    });
    let result = run_twice("causal gaussian-eig", input.to_string());
    assert_eq!(
        result["format"],
        "marklab.gaussian_expected_information_gain"
    );
    let analytic = result["analytic_eig"].as_f64().unwrap();
    assert!((analytic - 0.5 * 2.0_f64.ln()).abs() < 1.0e-15);
    let estimate = result["estimate"].as_f64().unwrap();
    let se = result["monte_carlo_se"].as_f64().unwrap();
    assert!((estimate - analytic).abs() <= 4.0 * se + 0.05);
    assert_eq!(result["likelihood_evaluations"], 501000);
    assert_eq!(
        result["claim_status"],
        "analytic_scalar_design_utility_only"
    );
}
