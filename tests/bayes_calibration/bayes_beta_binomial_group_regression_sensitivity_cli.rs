#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL_GROUP, BETA_BINOMIAL_GROUP_CSV},
    command::run,
};

#[test]
fn beta_binomial_group_regression_reports_one_at_a_time_prior_sensitivity() {
    let result = run(
        &format!(
            "bayes beta-binomial-group-regression-sensitivity {BETA_BINOMIAL_GROUP} \
             --lower-scale-multiplier 0.5 --upper-scale-multiplier 2 \
             --material-standardized-shift 0.75 --tune 1500 --draws 2000 --target-accept 0.99 \
             --seed 20260827 --timeout-seconds 240"
        ),
        BETA_BINOMIAL_GROUP_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_regression_sensitivity"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["scenarios"].as_array().unwrap().len(), 7);
    assert_eq!(result["scenarios"][0]["scenario_id"], "baseline");
    assert!(result["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .all(|scenario| {
            scenario["fit_state"] == "complete"
                && scenario["group_effect_standardized_shift"]
                    .as_f64()
                    .unwrap()
                    .is_finite()
                && scenario["probability_difference_standardized_shift"]
                    .as_f64()
                    .unwrap()
                    .is_finite()
                && scenario["concentration_standardized_shift"]
                    .as_f64()
                    .unwrap()
                    .is_finite()
                && scenario["patient_probability_rms_standardized_shift"]
                    .as_f64()
                    .unwrap()
                    .is_finite()
        }));
    assert_eq!(
        result["sensitivity_status"],
        "sensitive_within_declared_grid"
    );
    let changed_prior = result["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .find(|scenario| scenario["scenario_id"] == "concentration_sd_upper")
        .expect("declared prior scenario");
    let shift = changed_prior["concentration_standardized_shift"]
        .as_f64()
        .unwrap();
    assert!(
        (1.6..=3.1).contains(&shift),
        "unexpected signed shift: {shift}"
    );
    assert_eq!(result["claim_status"], "experimental_prior_sensitivity");
}
