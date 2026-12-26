#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{dirichlet_multinomial, DIRICHLET_MULTINOMIAL},
    command::run,
};

#[test]
fn dirichlet_multinomial_group_reports_one_at_a_time_prior_sensitivity() {
    let result = run(
        &format!(
            "bayes dirichlet-multinomial-group-sensitivity {DIRICHLET_MULTINOMIAL} \
             --lower-scale-multiplier 0.5 --upper-scale-multiplier 2 \
             --material-standardized-shift 0.75 --tune 1200 --draws 1600 --target-accept 0.97 \
             --seed 20260828 --timeout-seconds 180"
        ),
        dirichlet_multinomial(),
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_dirichlet_multinomial_group_sensitivity"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    let scenarios = result["scenarios"].as_array().expect("scenarios");
    assert_eq!(scenarios.len(), 7);
    assert_eq!(scenarios[0]["scenario_id"], "baseline");
    assert!(scenarios.iter().all(|scenario| {
        scenario["fit_state"] == "complete"
            && scenario["maximum_absolute_standardized_shift"]
                .as_f64()
                .unwrap()
                .is_finite()
            && scenario["class_probability_rms_standardized_shift"]
                .as_f64()
                .unwrap()
                .is_finite()
            && scenario["concentration_standardized_shift"]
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
        (2.0..=4.0).contains(&shift),
        "unexpected signed shift: {shift}"
    );
    assert_eq!(result["claim_status"], "experimental_prior_sensitivity");
}
