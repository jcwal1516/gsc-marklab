#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{STUDENT_T, STUDENT_T_CSV},
    command::run,
};

#[test]
fn student_t_hierarchy_reports_one_at_a_time_prior_and_tail_sensitivity() {
    let result = run(
        &format!(
            "bayes student-t-hierarchy-sensitivity {STUDENT_T} --between-patient-sd-prior 1 \
             --lower-scale-multiplier 0.5 --upper-scale-multiplier 2 \
             --material-standardized-shift 0.75 --tune 2000 --seed 20260827 \
             --timeout-seconds 240"
        ),
        STUDENT_T_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_student_t_hierarchy_sensitivity"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["scenarios"].as_array().unwrap().len(), 9);
    assert_eq!(result["scenarios"][0]["scenario_id"], "baseline");
    assert!(result["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .all(|scenario| scenario["fit_state"] == "complete"));
    assert_eq!(
        result["sensitivity_state"],
        "sensitive_within_declared_grid"
    );
    let changed_prior = result["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .find(|scenario| scenario["scenario_id"] == "between_sd_lower")
        .expect("declared prior scenario");
    let shift = changed_prior["between_patient_sd_shift_standardized"]
        .as_f64()
        .unwrap();
    assert!(
        (-1.25..=-0.8).contains(&shift),
        "unexpected signed shift: {shift}"
    );
    assert_eq!(
        result["claim_status"],
        "experimental_prior_tail_sensitivity"
    );
}
