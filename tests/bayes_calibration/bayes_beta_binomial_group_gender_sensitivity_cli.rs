#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL_GROUP_GENDER, BETA_BINOMIAL_GROUP_GENDER_CSV},
    command::run,
};

#[test]
fn group_gender_regression_reports_nine_fit_prior_sensitivity() {
    let result = run(
        &format!(
            "bayes beta-binomial-group-gender-regression-sensitivity \
             {BETA_BINOMIAL_GROUP_GENDER} --lower-scale-multiplier 0.5 \
             --upper-scale-multiplier 2 --material-standardized-shift 0.75 --tune 1500 \
             --draws 2000 --target-accept 0.99 --seed 20260827 --timeout-seconds 300"
        ),
        BETA_BINOMIAL_GROUP_GENDER_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_sensitivity"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["scenarios"].as_array().unwrap().len(), 9);
    assert_eq!(result["scenarios"][0]["scenario_id"], "baseline");
    assert!(result["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .all(|scenario| {
            scenario["fit_state"] == "complete"
                && scenario["maximum_absolute_standardized_shift"]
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
    let shift = changed_prior["parameter_standardized_shifts"]["concentration"]
        .as_f64()
        .unwrap();
    assert!(
        (1.8..=3.5).contains(&shift),
        "unexpected signed shift: {shift}"
    );
}
