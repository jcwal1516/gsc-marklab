#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{hurdle, HURDLE},
    input_files::InputFiles,
};

#[test]
fn hurdle_beta_binomial_group_runs_once_then_replays_without_starting_pymc() {
    let inputs = InputFiles::new(&[("--input", &hurdle())]);
    let fit = |seed| format!("hurdle-beta-binomial-group {HURDLE} --seed {seed}");
    let result = inputs.assert_replays(&fit(20260831));
    assert_eq!(
        result["format"],
        "marklab.bayesian_hurdle_beta_binomial_group"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");

    inputs.assert_needs_backend(&fit(20260901));
    inputs.assert_execution(
        "pymc-hurdle-beta-binomial-group",
        "marklab.pymc_hurdle_beta_binomial_group_worker_result",
    );
}
