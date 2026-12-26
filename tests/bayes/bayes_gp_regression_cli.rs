#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::gaussian_process::{COORDINATES, EXACT_SAMPLER, OBSERVATIONS, PRIORS},
    input_files::InputFiles,
};

#[test]
fn exact_gp_interpolates_smooth_micrometre_field_with_finite_uncertainty() {
    let inputs = InputFiles::new(&[("--input", OBSERVATIONS), ("--predict", COORDINATES)]);
    let result = inputs.run(&format!("bayes gp-regression {PRIORS} {EXACT_SAMPLER}"));
    assert_eq!(result["format"], "marklab.bayesian_gp_fit");
    assert_eq!(result["version"], 1);
    assert_eq!(result["fit_state"], "complete", "{}", result["diagnostics"]);
    assert_eq!(result["claim_status"], "experimental");
    assert_eq!(result["model"]["family"], "exact_matern32_gp_regression");
    assert_eq!(result["model"]["coordinate_unit"], "micrometre");
    assert_eq!(result["input"]["observations"], 8);
    assert_eq!(result["input"]["predictions"], 3);

    for name in ["amplitude", "length_scale_um", "noise_sd"] {
        assert!(
            result["posterior"][name]["mean"]
                .as_f64()
                .expect("hyperparameter")
                > 0.0
        );
    }
    let predictions = result["predictions"].as_array().expect("predictions");
    assert_eq!(predictions.len(), 3);
    for prediction in predictions {
        assert!(prediction["sd"].as_f64().expect("predictive SD") > 0.0);
        assert!(
            prediction["interval_lower"].as_f64().unwrap()
                < prediction["interval_upper"].as_f64().unwrap()
        );
    }
    assert!((predictions[0]["mean"].as_f64().unwrap() - 1.24).abs() <= 0.45);
    assert!((predictions[1]["mean"].as_f64().unwrap() - 1.95).abs() <= 0.45);
    assert!((predictions[2]["mean"].as_f64().unwrap() - 0.90).abs() <= 0.45);
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
}
