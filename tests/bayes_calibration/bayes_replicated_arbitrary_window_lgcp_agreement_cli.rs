#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{separated_groups, DESIGN, PRIORS},
    command::run,
};

#[test]
fn pymc_and_numpyro_agree_on_the_same_replicated_patient_lgcp() {
    let result = run(
        &format!(
            "bayes replicated-arbitrary-window-lgcp-agreement {DESIGN} {PRIORS} \
             --field-amplitude 0.1 --field-length-scale-um 1 --chains 2 --tune 1500 \
             --draws 1500 --target-accept 0.95 --seed 16201 --maximum-total-events 1000 \
             --maximum-draw-node-work 192000 --maximum-standardized-difference 5 \
             --minimum-parameter-tolerance 0.12 --minimum-field-tolerance 0.2 \
             --numpyro-maximum-tree-depth 12 --timeout-seconds 300"
        ),
        separated_groups(),
    );
    assert_eq!(
        result["format"],
        "marklab.replicated_arbitrary_window_lgcp_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["agreement_status"], "agree_within_monte_carlo_error");
    assert_eq!(result["pymc"]["backend"]["name"], "pymc");
    assert_eq!(result["numpyro"]["backend"]["name"], "numpyro");
    assert_eq!(result["numpyro"]["maximum_tree_depth"], 12);
    assert_eq!(result["numpyro"]["diagnostics"]["max_tree_depth_hits"], 0);
    for name in [
        "intercept",
        "group_effect",
        "covariate_effect",
        "patient_sd",
        "pattern_sd",
        "patient_effects",
        "pattern_effects",
        "latent_effect",
        "expected_count",
    ] {
        assert_eq!(
            result["comparison"][name]["passes"], true,
            "{name}: {result}"
        );
    }
    assert_eq!(result["comparison"]["patient_count"], 8);
    assert_eq!(result["comparison"]["pattern_count"], 16);
    assert_eq!(result["comparison"]["node_count"], 64);
    assert_eq!(
        result["pymc"]["pattern_posterior_predictive"]
            .as_array()
            .unwrap()
            .len(),
        16
    );
    assert_eq!(
        result["numpyro"]["pattern_posterior_predictive"]
            .as_array()
            .unwrap()
            .len(),
        16
    );
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(
        result["claim_status"],
        "experimental_cross_backend_validation"
    );
}
