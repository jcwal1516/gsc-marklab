#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{STUDENT_T, STUDENT_T_CSV},
    input_files::InputFiles,
};

#[test]
fn student_t_hierarchy_runs_once_then_replays_without_starting_pymc() {
    let inputs = InputFiles::new(&[("--input", STUDENT_T_CSV)]);
    let fit = |seed| {
        format!(
            "student-t-hierarchy {STUDENT_T} --between-patient-sd-prior 2 --tune 1500 \
             --timeout-seconds 180 --seed {seed}"
        )
    };
    let result = inputs.assert_replays(&fit(20260827));
    assert_eq!(result["format"], "marklab.bayesian_student_t_hierarchy");
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["backend"]["name"], "pymc");
    assert_eq!(
        result["model"]["family"],
        "student_t_patient_varying_intercept"
    );

    inputs.assert_needs_backend(&fit(20260828));
    inputs.assert_execution(
        "pymc-student-t-hierarchy",
        "marklab.pymc_student_t_hierarchy_worker_result",
    );
}
