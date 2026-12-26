#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{dirichlet_multinomial, DIRICHLET_MULTINOMIAL},
    input_files::InputFiles,
};

#[test]
fn dirichlet_multinomial_group_runs_once_then_replays_without_starting_pymc() {
    let inputs = InputFiles::new(&[("--input", &dirichlet_multinomial())]);
    let fit = |seed| {
        format!(
            "dirichlet-multinomial-group {DIRICHLET_MULTINOMIAL} --tune 1200 --draws 1600 \
             --target-accept 0.95 --timeout-seconds 180 --seed {seed}"
        )
    };
    let result = inputs.assert_replays(&fit(20260828));
    assert_eq!(
        result["format"],
        "marklab.bayesian_dirichlet_multinomial_group"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["input"]["patient_count"], 16);
    assert_eq!(result["input"]["class_count"], 3);

    inputs.assert_needs_backend(&fit(20260829));
    inputs.assert_execution(
        "pymc-dirichlet-multinomial-group",
        "marklab.pymc_dirichlet_multinomial_group_worker_result",
    );
}
