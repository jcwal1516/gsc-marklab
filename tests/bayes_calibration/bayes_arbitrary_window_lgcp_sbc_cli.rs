#![cfg(feature = "cli")]

use crate::{
    sbc_diagnostics::assert_every_replicate_is_ranked,
    support::{
        bayes_inputs::exact_window::{lgcp_events, LGCP_QUADRATURE, LGCP_WINDOW},
        input_files::InputFiles,
    },
};

#[test]
fn exact_window_lgcp_sbc_calibrates_global_and_physical_field_quantities() {
    let (events, membership) = lgcp_events([2, 3, 4, 5]);
    let inputs = InputFiles::new(&[
        ("--events", &events),
        ("--event-membership", &membership),
        ("--quadrature", LGCP_QUADRATURE),
        ("--window", LGCP_WINDOW),
    ]);
    let result = inputs.run(
        "bayes arbitrary-window-lgcp-sbc --intercept-prior-mean 1 --intercept-prior-sd 0.5 \
         --coefficient-prior-mean 0 --coefficient-prior-sd 0.5 --field-amplitude 0.25 \
         --field-length-scale-um 1 --jitter 0.000001 --replicates 20 --chains 2 --tune 750 \
         --draws 1000 --target-accept 0.95 --seed 20260827 --maximum-events 14 \
         --maximum-quadrature-nodes 4 --maximum-draw-node-work 8000 --prediction-replicates 8 \
         --prediction-seed 16102 --maximum-predictive-points 10000 --neighbor-radius-um 1.1 \
         --maximum-neighbor-pairs 4 --minimum-rank-uniformity-p-value 0.001 \
         --minimum-coverage-90 0.7 --maximum-coverage-90 1 --timeout-seconds 300",
    );
    assert_eq!(result["format"], "marklab.arbitrary_window_lgcp_sbc");
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["replicates"].as_array().unwrap().len(), 20);
    assert!(result["failures"].as_array().unwrap().is_empty());
    assert_eq!(result["calibration"]["latent_cell_index"], 0);
    assert_eq!(result["physical_latent_node_id"], "q-0");
    assert_eq!(result["backend"]["name"], "numpyro");
    assert_eq!(result["source_backend"]["name"], "numpyro");
    for parameter in ["intercept", "coefficient", "latent_cell"] {
        assert_every_replicate_is_ranked(&result["diagnostics"][parameter]);
    }
    assert_eq!(
        result["claim_status"],
        "experimental_simulation_calibration"
    );
}
