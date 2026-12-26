#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{hurdle, HURDLE},
    command::run,
};

#[test]
fn hurdle_beta_binomial_separates_presence_and_positive_abundance_shifts() {
    let result = run(
        &format!("bayes hurdle-beta-binomial-group {HURDLE} --seed 20260831"),
        hurdle(),
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_hurdle_beta_binomial_group"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["model"]["biological_unit"], "patient");
    assert_eq!(result["input"]["patient_count"], 24);
    assert_eq!(result["input"]["zero_count"], 10);
    assert!(
        result["posterior"]["presence_group_log_odds_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 1.0
    );
    assert!(
        result["posterior"]["positive_abundance_group_log_odds_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 1.0
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_patient_hurdle_group_association"
    );
}
