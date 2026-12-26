#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{ordinal_group, ORDINAL_GROUP},
    input_files::InputFiles,
};

#[test]
fn ordinal_group_runs_once_then_replays_without_starting_pymc() {
    let inputs = InputFiles::new(&[("--input", &ordinal_group())]);
    let fit = |seed| format!("ordinal-group {ORDINAL_GROUP} --seed {seed}");
    let result = inputs.assert_replays(&fit(20260831));
    assert_eq!(result["format"], "marklab.bayesian_ordinal_group");
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["input"]["patient_count"], 24);

    inputs.assert_needs_backend(&fit(20260901));
    inputs.assert_execution(
        "pymc-ordinal-group",
        "marklab.pymc_ordinal_group_worker_result",
    );
}
