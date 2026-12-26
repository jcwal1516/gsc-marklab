#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{ordinal_group, ORDINAL_GROUP},
    command::run,
};

#[test]
fn ordinal_group_recovers_patient_level_ordered_shift() {
    let result = run(
        &format!("bayes ordinal-group {ORDINAL_GROUP} --seed 20260831"),
        ordinal_group(),
    );
    assert_eq!(result["format"], "marklab.bayesian_ordinal_group");
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["model"]["biological_unit"], "patient");
    assert_eq!(result["input"]["patient_count"], 24);
    assert_eq!(result["input"]["level_count"], 4);
    assert!(
        result["posterior"]["group_log_odds_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 2.0
    );
    assert!(
        result["posterior"]["comparison_expected_code"]["mean"]
            .as_f64()
            .unwrap()
            > result["posterior"]["reference_expected_code"]["mean"]
                .as_f64()
                .unwrap()
                + 1.0
    );
    assert_eq!(
        result["posterior_predictive"]["levels"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_patient_ordinal_group_association"
    );
}
