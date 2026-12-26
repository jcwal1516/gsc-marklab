#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::exact_window::{ipp_events, IPP, IPP_QUADRATURE, IPP_WINDOW},
    input_files::InputFiles,
};

#[test]
fn arbitrary_window_pymc_fit_replays_without_second_backend_execution() {
    let inputs = InputFiles::new(&[
        ("--events", &ipp_events()),
        ("--quadrature", IPP_QUADRATURE),
        ("--window", IPP_WINDOW),
    ]);
    let fit = |coefficient_prior_sd| {
        format!(
            "fit-arbitrary-window-ipp {IPP} --coefficient-prior-sd {coefficient_prior_sd} \
             --tune 500 --draws 1000 --maximum-quadrature-nodes 4 --maximum-draw-node-work 8000"
        )
    };
    let result = inputs.assert_replays(&fit(2));
    assert_eq!(
        result["format"],
        "marklab.bayesian_arbitrary_window_ipp_fit"
    );
    assert_eq!(result["backend"]["version"], "6.3.0");
    assert!(result["posterior"]["coefficient"]["mean"].as_f64().unwrap() > 0.5);

    inputs.assert_needs_backend(&fit(3));
}
