#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL, BETA_BINOMIAL_CSV},
    input_files::InputFiles,
};

#[test]
fn beta_binomial_hierarchy_runs_once_then_replays_without_starting_pymc() {
    let inputs = InputFiles::new(&[("--input", BETA_BINOMIAL_CSV)]);
    let fit = |seed| {
        format!(
            "beta-binomial-hierarchy {BETA_BINOMIAL} --tune 1500 --draws 2000 \
             --target-accept 0.95 --timeout-seconds 180 --seed {seed}"
        )
    };
    let result = inputs.assert_replays(&fit(20260827));
    assert_eq!(result["format"], "marklab.bayesian_beta_binomial_hierarchy");
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["backend"]["name"], "pymc");
    assert_eq!(result["model"]["family"], "patient_beta_binomial_hierarchy");

    inputs.assert_needs_backend(&fit(20260828));
    inputs.assert_execution(
        "pymc-beta-binomial-hierarchy",
        "marklab.pymc_beta_binomial_hierarchy_worker_result",
    );
}
