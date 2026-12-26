#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{beta_binomial_slides, BETA_BINOMIAL_SLIDES},
    command::run,
};

#[test]
fn slide_hierarchy_recovers_group_gender_and_patient_variation() {
    let result = run(
        &format!(
            "bayes beta-binomial-group-gender-slide-hierarchy {BETA_BINOMIAL_SLIDES} \
             --tune 2000 --draws 4000 --seed 20260827 --timeout-seconds 600"
        ),
        beta_binomial_slides(),
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_slide_hierarchy"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["patients"].as_array().unwrap().len(), 16);
    assert_eq!(result["slides"].as_array().unwrap().len(), 32);
    assert!(
        result["posterior"]["group_log_odds_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 0.8
    );
    assert!(
        result["posterior"]["gender_log_odds_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 0.4
    );
    assert!(
        result["posterior"]["patient_log_odds_sd"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(
        result["posterior"]["slide_concentration"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(
        result["posterior_predictive"]["observed_total_successes"],
        2864
    );
}
