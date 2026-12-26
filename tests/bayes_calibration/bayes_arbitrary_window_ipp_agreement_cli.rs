#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::exact_window::{ipp_events, IPP, IPP_QUADRATURE, IPP_WINDOW},
    input_files::InputFiles,
};

#[test]
fn pymc_and_numpyro_agree_on_weighted_exact_window_ipp() {
    let inputs = InputFiles::new(&[
        ("--events", &ipp_events()),
        ("--quadrature", IPP_QUADRATURE),
        ("--window", IPP_WINDOW),
    ]);
    let result = inputs.run(&format!(
        "bayes arbitrary-window-ipp-agreement {IPP} --coefficient-prior-sd 2 --tune 500 \
         --draws 1000 --maximum-quadrature-nodes 4 --maximum-draw-node-work 8000 \
         --parameter-absolute-tolerance 0.15 --total-count-absolute-tolerance 5"
    ));
    assert_eq!(
        result["format"],
        "marklab.arbitrary_window_ipp_backend_agreement"
    );
    assert_eq!(result["pymc"]["backend"]["version"], "6.3.0");
    assert_eq!(result["numpyro"]["backend"]["version"], "0.21.0");
    assert!(
        result["pymc"]["posterior"]["coefficient"]["mean"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    assert!(
        result["numpyro"]["posterior"]["coefficient"]["mean"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    assert_eq!(result["comparison"]["all_within_tolerance"], true);
    assert_eq!(
        result["claim_status"],
        "experimental_cross_backend_agreement"
    );
}
