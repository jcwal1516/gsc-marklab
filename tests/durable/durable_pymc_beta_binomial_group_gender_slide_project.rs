#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{beta_binomial_slides, BETA_BINOMIAL_SLIDES},
    input_files::InputFiles,
};

#[test]
fn slide_hierarchy_runs_once_then_replays_without_starting_pymc() {
    let inputs = InputFiles::new(&[("--input", &beta_binomial_slides())]);
    let fit = |seed| {
        format!(
            "beta-binomial-group-gender-slide-hierarchy {BETA_BINOMIAL_SLIDES} --tune 1500 \
             --draws 2000 --timeout-seconds 300 --seed {seed}"
        )
    };
    let result = inputs.assert_replays(&fit(20260827));
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_slide_hierarchy"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");

    inputs.assert_needs_backend(&fit(20260828));
    inputs.assert_execution(
        "pymc-beta-binomial-group-gender-slide-hierarchy",
        "marklab.pymc_beta_binomial_group_gender_slide_hierarchy_worker_result",
    );
}
