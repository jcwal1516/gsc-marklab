#![cfg(feature = "cli")]

use serde_json::json;

use crate::support::{
    bayes_inputs::exact_window::{ipp_events, IPP, IPP_QUADRATURE, IPP_WINDOW},
    input_files::InputFiles,
};

#[test]
fn weighted_exact_window_ipp_runs_fixed_prior_scale_grid() {
    let inputs = InputFiles::new(&[
        ("--events", &ipp_events()),
        ("--quadrature", IPP_QUADRATURE),
        ("--window", IPP_WINDOW),
    ]);
    let result = inputs.run(&format!(
        "bayes arbitrary-window-ipp-sensitivity {IPP} --coefficient-prior-sd 2 --tune 500 \
         --draws 1000 --maximum-quadrature-nodes 4 --maximum-draw-node-work 8000 \
         --material-standardized-shift 0.75"
    ));
    assert_eq!(
        result["format"],
        "marklab.arbitrary_window_ipp_prior_sensitivity"
    );
    let scenarios = result["scenarios"].as_array().unwrap().iter();
    let priors = scenarios.map(|row| {
        json!([
            row["name"],
            row["intercept_prior_sd"],
            row["coefficient_prior_sd"]
        ])
    });
    assert_eq!(
        priors.collect::<Vec<_>>(),
        [
            json!(["baseline", 3.0, 2.0]),
            json!(["intercept_sd_lower", 1.5, 2.0]),
            json!(["intercept_sd_upper", 6.0, 2.0]),
            json!(["coefficient_sd_lower", 3.0, 1.0]),
            json!(["coefficient_sd_upper", 3.0, 4.0]),
        ]
    );
    assert_eq!(result["all_fits_complete"], true);
    assert_eq!(result["scenarios"][0]["backend"]["name"], "pymc");
    assert_eq!(result["scenarios"][0]["backend"]["version"], "6.3.0");
    assert_eq!(
        result["scenarios"][0]["request_sha256"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    assert_eq!(
        result["scenarios"][0]["input"]["window_logical_digest"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    assert!(
        result["scenarios"][0]["posterior"]["coefficient"]["mean"]
            .as_f64()
            .unwrap()
            > 0.5
    );
    assert_eq!(
        result["claim_status"],
        "experimental_prior_scale_sensitivity"
    );
}
