#![cfg(feature = "cli")]

use crate::{
    sbc_diagnostics::{assert_calibrated, ACCEPTANCE},
    support::command::run,
};

#[test]
fn student_t_hierarchy_sbc_has_complete_ranks_coverage_and_disposition() {
    let mut shape = String::from("patient_id,observation\n");
    for patient in 1..=12 {
        for _ in 0..8 {
            shape.push_str(&format!("p-{patient},0\n"));
        }
    }
    let result = run(
        &format!(
            "bayes student-t-hierarchy-sbc --global-prior-mean 0 --global-prior-sd 1 \
             --between-patient-sd-prior 0.5 --observation-sd-prior 0.5 \
             --degrees-of-freedom-excess-rate 0.2 {ACCEPTANCE} --chains 4 --tune 2000 \
             --draws 4000 --target-accept 0.99 --seed 20260827 --timeout-seconds 600"
        ),
        shape,
    );
    assert_eq!(result["format"], "marklab.bayesian_student_t_hierarchy_sbc");
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["replicates"].as_array().unwrap().len(), 20);
    assert!(result["failures"].as_array().unwrap().is_empty());
    for parameter in [
        "global_mean",
        "between_patient_sd",
        "observation_sd",
        "degrees_of_freedom",
    ] {
        assert_calibrated(&result["diagnostics"][parameter], 0.7);
    }
    assert_eq!(
        result["claim_status"],
        "experimental_simulation_calibration"
    );
}
