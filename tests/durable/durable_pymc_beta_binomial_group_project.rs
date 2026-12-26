#![cfg(feature = "cli")]

use crate::support::{bayes_inputs::patient_models::BETA_BINOMIAL_GROUP, input_files::InputFiles};

#[test]
fn beta_binomial_group_regression_runs_once_then_replays_without_starting_pymc() {
    let inputs = InputFiles::new(&[(
        "--input",
        "patient_id,group,successes,trials\n\
mss-1,MSS,16,100\n\
mss-2,MSS,18,100\n\
mss-3,MSS,22,100\n\
mss-4,MSS,26,100\n\
msi-1,MSI,50,100\n\
msi-2,MSI,54,100\n\
msi-3,MSI,58,100\n\
msi-4,MSI,62,100\n",
    )]);
    let fit = |seed| {
        format!(
            "beta-binomial-group-regression {BETA_BINOMIAL_GROUP} --tune 1500 --draws 2000 \
             --target-accept 0.95 --timeout-seconds 180 --seed {seed}"
        )
    };
    let result = inputs.assert_replays(&fit(20260827));
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_regression"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["backend"]["name"], "pymc");
    assert_eq!(
        result["model"]["family"],
        "patient_beta_binomial_group_regression"
    );

    inputs.assert_needs_backend(&fit(20260828));
    inputs.assert_execution(
        "pymc-beta-binomial-group-regression",
        "marklab.pymc_beta_binomial_group_regression_worker_result",
    );
}
