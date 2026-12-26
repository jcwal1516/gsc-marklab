#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL, BETA_BINOMIAL_CSV},
    command::run,
};

#[test]
fn beta_binomial_hierarchy_reports_one_at_a_time_prior_sensitivity() {
    let result = run(
        &format!(
            "bayes beta-binomial-hierarchy-sensitivity {BETA_BINOMIAL} \
             --lower-scale-multiplier 0.5 --upper-scale-multiplier 2 \
             --material-standardized-shift 1.0 --tune 1500 --draws 2000 --target-accept 0.99 \
             --seed 20260827 --timeout-seconds 240"
        ),
        BETA_BINOMIAL_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_hierarchy_sensitivity"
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
                && scenario["population_probability_standardized_shift"]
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
    // The largest expected shift is about 0.72. Check a margin below the 1.0 stability
    // threshold.
    for scenario in result["scenarios"].as_array().unwrap() {
        let maximum = scenario["maximum_absolute_standardized_shift"]
            .as_f64()
            .unwrap();
        assert!(
            maximum < 0.95,
            "{} shift {maximum} is too close to the material threshold",
            scenario["scenario_id"]
        );
    }
    assert_eq!(result["sensitivity_status"], "stable_within_declared_grid");
    let changed_prior = result["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .find(|scenario| scenario["scenario_id"] == "concentration_sd_lower")
        .expect("declared prior scenario");
    let shift = changed_prior["concentration_standardized_shift"]
        .as_f64()
        .unwrap();
    assert!(
        (-0.95..=-0.45).contains(&shift),
        "unexpected signed shift: {shift}"
    );
    assert_eq!(result["claim_status"], "experimental_prior_sensitivity");
}
