#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{separated_groups, DESIGN, PRIORS},
    command::run,
};

#[test]
fn pymc_and_numpyro_agree_on_replicated_lgcp_inferred_kernel() {
    let result = run(
        &format!(
            "bayes replicated-arbitrary-window-lgcp-inferred-kernel-agreement {DESIGN} {PRIORS} \
             --field-amplitude-prior-scale 0.5 --field-length-scale-prior-scale-um 2 --chains 2 \
             --tune 1500 --draws 1500 --target-accept 0.95 --seed 16211 \
             --maximum-total-events 1000 --maximum-draw-node-work 192000 \
             --maximum-kernel-cube-work 1024 --pymc-maximum-tree-depth 13 \
             --numpyro-maximum-tree-depth 13 --maximum-standardized-difference 5 \
             --minimum-parameter-tolerance 0.12 --minimum-field-tolerance 0.2 \
             --timeout-seconds 300"
        ),
        separated_groups(),
    );
    assert_eq!(
        result["format"],
        "marklab.replicated_arbitrary_window_lgcp_inferred_kernel_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["agreement_status"], "agree_within_monte_carlo_error");
    assert_eq!(result["pymc"]["backend"]["name"], "pymc");
    assert_eq!(result["numpyro"]["backend"]["name"], "numpyro");
    for name in [
        "intercept",
        "group_effect",
        "covariate_effect",
        "patient_sd",
        "pattern_sd",
        "field_amplitude",
        "field_length_scale_um",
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
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(
        result["claim_status"],
        "experimental_cross_backend_validation"
    );
}
