#![cfg(feature = "cli")]

use crate::{
    sbc_diagnostics::{assert_calibrated, ACCEPTANCE},
    support::{bayes_inputs::patient_models::BETA_BINOMIAL_GROUP, command::run},
};

#[test]
fn beta_binomial_group_regression_sbc_has_complete_ranks_coverage_and_disposition() {
    let result = run(
        &format!(
            "bayes beta-binomial-group-regression-sbc {BETA_BINOMIAL_GROUP} {ACCEPTANCE} \
             --tune 1500 --draws 3000 --seed 20260827 --target-accept 0.99 \
             --timeout-seconds 600"
        ),
        "patient_id,group,successes,trials\n\
         mss-1,MSS,0,100\n\
         mss-2,MSS,0,100\n\
         mss-3,MSS,0,100\n\
         mss-4,MSS,0,100\n\
         msi-1,MSI,0,100\n\
         msi-2,MSI,0,100\n\
         msi-3,MSI,0,100\n\
         msi-4,MSI,0,100\n",
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_regression_sbc"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["replicates"].as_array().unwrap().len(), 20);
    assert!(result["failures"].as_array().unwrap().is_empty());
    for parameter in [
        "intercept_log_odds",
        "group_log_odds_effect",
        "concentration",
        "probability_difference",
        "patient_probability_0",
    ] {
        assert_calibrated(&result["diagnostics"][parameter], 0.7);
    }
    assert_eq!(
        result["claim_status"],
        "experimental_simulation_calibration"
    );
}
