#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{beta_binomial_slides, BETA_BINOMIAL_SLIDES},
    command::run,
};

#[test]
fn repeated_slide_hierarchy_reports_eleven_fit_prior_sensitivity() {
    let result = run(
        &format!(
            "bayes beta-binomial-group-gender-slide-hierarchy-sensitivity \
             {BETA_BINOMIAL_SLIDES} --lower-scale-multiplier 0.5 --upper-scale-multiplier 2 \
             --material-standardized-shift 0.75 --tune 1500 --draws 2000 --seed 20260827 \
             --timeout-seconds 300"
        ),
        beta_binomial_slides(),
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_slide_hierarchy_sensitivity"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["scenarios"].as_array().unwrap().len(), 11);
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
                && scenario["patient_probability_rms_standardized_shift"]
                    .as_f64()
                    .unwrap()
                    .is_finite()
                && scenario["patient_random_effect_rms_standardized_shift"]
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
        .find(|scenario| scenario["scenario_id"] == "slide_concentration_sd_upper")
        .expect("declared prior scenario");
    let baseline = result["scenarios"][0]["patients"].as_array().unwrap();
    let changed = changed_prior["patients"].as_array().unwrap();
    assert_eq!(baseline.len(), changed.len());
    for (quantity, reported) in [
        (
            "posterior_probability",
            "patient_probability_rms_standardized_shift",
        ),
        (
            "random_log_odds_effect",
            "patient_random_effect_rms_standardized_shift",
        ),
    ] {
        let squared = baseline
            .iter()
            .zip(changed)
            .map(|(before, after)| {
                assert_eq!(before["patient_id"], after["patient_id"]);
                let delta = after[quantity]["mean"].as_f64().unwrap()
                    - before[quantity]["mean"].as_f64().unwrap();
                (delta / before[quantity]["sd"].as_f64().unwrap()).powi(2)
            })
            .sum::<f64>();
        let expected = (squared / baseline.len() as f64).sqrt();
        assert!(
            (changed_prior[reported].as_f64().unwrap() - expected).abs() < 1e-12,
            "{reported}"
        );
    }
    let shift = changed_prior["parameter_standardized_shifts"]["slide_concentration"]
        .as_f64()
        .unwrap();
    assert!(
        (2.7..=5.0).contains(&shift),
        "unexpected signed shift: {shift}"
    );
}
