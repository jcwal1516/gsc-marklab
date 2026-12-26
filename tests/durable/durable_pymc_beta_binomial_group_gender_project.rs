#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{BETA_BINOMIAL_GROUP_GENDER, BETA_BINOMIAL_GROUP_GENDER_CSV},
    input_files::InputFiles,
};

#[test]
fn group_gender_regression_runs_once_then_replays_without_starting_pymc() {
    let inputs = InputFiles::new(&[("--input", BETA_BINOMIAL_GROUP_GENDER_CSV)]);
    let fit = |seed| {
        format!(
            "beta-binomial-group-gender-regression {BETA_BINOMIAL_GROUP_GENDER} --tune 1500 \
             --draws 2000 --target-accept 0.95 --timeout-seconds 180 --seed {seed}"
        )
    };
    let result = inputs.assert_replays(&fit(20260827));
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_regression"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");

    inputs.assert_needs_backend(&fit(20260828));
    inputs.assert_execution(
        "pymc-beta-binomial-group-gender-regression",
        "marklab.pymc_beta_binomial_group_gender_regression_worker_result",
    );
}
