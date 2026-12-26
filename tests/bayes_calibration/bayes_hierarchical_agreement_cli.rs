#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{HIERARCHICAL_NORMAL, HIERARCHICAL_NORMAL_CSV},
    command::run,
};

#[test]
fn pymc_and_numpyro_agree_on_the_same_typed_patient_hierarchy() {
    let result = run(
        &format!(
            "bayes hierarchical-normal-agreement {HIERARCHICAL_NORMAL} --tune 1000 --draws 8000 \
             --target-accept 0.99 --seed 20260825 --maximum-standardized-difference 4 \
             --minimum-absolute-tolerance 0.05"
        ),
        HIERARCHICAL_NORMAL_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_hierarchical_cross_backend_agreement"
    );
    assert_eq!(result["version"], 1);
    assert_eq!(
        result["fit_state"], "complete",
        "PyMC: {}\nNumPyro: {}",
        result["pymc"]["diagnostics"], result["numpyro"]["diagnostics"]
    );
    assert_eq!(result["agreement_status"], "agree_within_monte_carlo_error");
    assert_eq!(result["pymc"]["backend"]["name"], "pymc");
    assert_eq!(result["numpyro"]["backend"]["name"], "numpyro");
    assert_eq!(result["numpyro"]["backend"]["version"], "0.21.0");
    assert_eq!(result["pymc"]["diagnostics"]["divergences"], 0);
    assert_eq!(result["numpyro"]["diagnostics"]["divergences"], 0);
    assert_eq!(result["comparison"]["global_mean"]["passes"], true);
    assert_eq!(result["comparison"]["between_patient_sd"]["passes"], true);
    assert!(
        result["comparison"]["global_mean"]["absolute_difference"]
            .as_f64()
            .expect("global difference")
            <= 0.05
    );
    assert!(
        result["comparison"]["between_patient_sd"]["absolute_difference"]
            .as_f64()
            .expect("scale difference")
            <= 0.1
    );
    assert_eq!(
        result["claim_status"],
        "experimental_cross_backend_validation"
    );
}
