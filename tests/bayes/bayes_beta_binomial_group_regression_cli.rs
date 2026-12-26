#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL_GROUP, BETA_BINOMIAL_GROUP_CSV},
    command::run,
};

#[test]
fn beta_binomial_group_regression_recovers_a_patient_unit_probability_contrast() {
    let result = run(
        &format!(
            "bayes beta-binomial-group-regression {BETA_BINOMIAL_GROUP} --tune 1500 \
             --draws 2000 --target-accept 0.95 --seed 20260827 --timeout-seconds 180"
        ),
        BETA_BINOMIAL_GROUP_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_regression"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["model"]["biological_unit"], "patient");
    assert_eq!(result["model"]["reference_group"], "MSS");
    assert_eq!(result["model"]["comparison_group"], "MSI");
    assert!(
        result["posterior"]["group_log_odds_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    assert!(
        result["posterior"]["probability_difference_comparison_minus_reference"]["mean"]
            .as_f64()
            .unwrap()
            > 0.2
    );
    assert!(result["posterior"]["odds_ratio"]["mean"].as_f64().unwrap() > 1.0);
    assert_eq!(result["patients"].as_array().unwrap().len(), 16);
    for field in [
        "probability_replicated_reference_successes_at_least_observed",
        "probability_replicated_comparison_successes_at_least_observed",
        "probability_replicated_difference_at_least_observed",
    ] {
        assert!((0.0..=1.0).contains(&result["posterior_predictive"][field].as_f64().unwrap()));
    }
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_patient_group_composition"
    );
}
