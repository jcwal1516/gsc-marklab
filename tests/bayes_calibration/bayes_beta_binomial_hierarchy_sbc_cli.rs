#![cfg(feature = "cli")]

use crate::{
    sbc_diagnostics::{assert_calibrated, ACCEPTANCE},
    support::{bayes_inputs::patient_models::BETA_BINOMIAL, command::run},
};

#[test]
fn beta_binomial_hierarchy_sbc_has_complete_ranks_coverage_and_disposition() {
    let result = run(
        &format!(
            "bayes beta-binomial-hierarchy-sbc {BETA_BINOMIAL} {ACCEPTANCE} --tune 1500 \
             --draws 3000 --seed 20260827 --target-accept 0.99 --timeout-seconds 600"
        ),
        "patient_id,successes,trials\n\
         p-1,0,100\n\
         p-2,0,100\n\
         p-3,0,100\n\
         p-4,0,100\n\
         p-5,0,100\n\
         p-6,0,100\n\
         p-7,0,100\n\
         p-8,0,100\n",
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_hierarchy_sbc"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["replicates"].as_array().unwrap().len(), 20);
    assert!(result["failures"].as_array().unwrap().is_empty());
    for parameter in [
        "population_probability",
        "concentration",
        "patient_probability_0",
    ] {
        assert_calibrated(&result["diagnostics"][parameter], 0.7);
    }
    assert_eq!(
        result["claim_status"],
        "experimental_simulation_calibration"
    );
}
