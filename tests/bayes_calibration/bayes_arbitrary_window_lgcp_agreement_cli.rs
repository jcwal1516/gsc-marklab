#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::exact_window::{lgcp_events, LGCP, LGCP_QUADRATURE, LGCP_WINDOW},
    input_files::InputFiles,
};

#[test]
fn pymc_and_numpyro_agree_on_the_same_weighted_physical_lgcp() {
    let (events, membership) = lgcp_events([2, 4, 8, 16]);
    let inputs = InputFiles::new(&[
        ("--events", &events),
        ("--event-membership", &membership),
        ("--quadrature", LGCP_QUADRATURE),
        ("--window", LGCP_WINDOW),
    ]);
    let result = inputs.run(&format!(
        "bayes arbitrary-window-lgcp-agreement {LGCP} --maximum-draw-node-work 8000 \
         --maximum-standardized-difference 5 --minimum-parameter-tolerance 0.12 \
         --minimum-field-tolerance 0.2"
    ));
    assert_eq!(
        result["format"],
        "marklab.arbitrary_window_lgcp_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(result["agreement_status"], "agree_within_monte_carlo_error");
    assert_eq!(result["pymc"]["backend"]["name"], "pymc");
    assert_eq!(result["numpyro"]["backend"]["name"], "numpyro");
    assert_eq!(result["numpyro"]["source_backend"]["name"], "numpyro");
    assert_eq!(result["comparison"]["intercept"]["passes"], true);
    assert_eq!(result["comparison"]["coefficient"]["passes"], true);
    assert_eq!(result["comparison"]["latent_effect"]["passes"], true);
    assert_eq!(result["comparison"]["expected_count"]["passes"], true);
    assert_eq!(result["comparison"]["node_count"], 4);
    assert_eq!(
        result["claim_status"],
        "experimental_cross_backend_validation"
    );
}
