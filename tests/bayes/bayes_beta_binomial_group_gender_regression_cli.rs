#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL_GROUP_GENDER, BETA_BINOMIAL_GROUP_GENDER_CSV},
    command::run,
};

#[test]
fn beta_binomial_group_gender_regression_recovers_both_patient_unit_effects() {
    let result = run(
        &format!(
            "bayes beta-binomial-group-gender-regression {BETA_BINOMIAL_GROUP_GENDER} \
             --tune 1500 --draws 2000 --target-accept 0.95 --seed 20260827 \
             --timeout-seconds 180"
        ),
        BETA_BINOMIAL_GROUP_GENDER_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_regression"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["model"]["biological_unit"], "patient");
    assert_eq!(result["model"]["reference_group"], "MSS");
    assert_eq!(result["model"]["reference_gender"], "Male");
    assert!(
        result["posterior"]["group_log_odds_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    assert!(
        result["posterior"]["gender_log_odds_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 0.1
    );
    assert!(
        result["posterior"]["marginal_probability_difference_comparison_minus_reference"]["mean"]
            .as_f64()
            .unwrap()
            > 0.15
    );
    assert_eq!(result["patients"].as_array().unwrap().len(), 16);
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_patient_group_composition_adjusted_for_gender"
    );
}
