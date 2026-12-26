#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::gaussian_process::{COORDINATES, EXACT_SAMPLER, OBSERVATIONS, PRIORS},
    input_files::InputFiles,
};

#[test]
fn variational_inducing_gp_is_explicitly_approximate_and_stable_across_starts() {
    let inputs = InputFiles::new(&[("--input", OBSERVATIONS), ("--predict", COORDINATES)]);
    let result = inputs.run(&format!(
        "bayes variational-gp {PRIORS} --inducing-points 4 --starts 2 --iterations 10000 \
         --learning-rate 0.01 --posterior-draws 2000 --seed 20260829"
    ));
    let exact = inputs.run(&format!("bayes gp-regression {PRIORS} {EXACT_SAMPLER}"));
    assert_eq!(result["format"], "marklab.bayesian_variational_gp_fit");
    assert_eq!(result["version"], 1);
    assert_eq!(result["fit_state"], "approximate_only");
    assert_eq!(result["claim_status"], "experimental_approximate_only");
    assert_eq!(
        result["model"]["approximation"],
        "vfe_inducing_point_mean_field_advi"
    );
    assert_eq!(result["diagnostics"]["starts"].as_array().unwrap().len(), 2);
    assert!(result["diagnostics"]["all_finite"].as_bool().unwrap());
    assert!(
        result["diagnostics"]["cross_start_prediction_rmse"]
            .as_f64()
            .expect("stability")
            < 0.5
    );
    let inducing = result["inducing_locations_um"]
        .as_array()
        .expect("inducing");
    assert_eq!(inducing.len(), 4);
    assert!(inducing
        .windows(2)
        .all(|pair| pair[0].as_f64().unwrap() < pair[1].as_f64().unwrap()));
    let predictions = result["predictions"].as_array().expect("predictions");
    assert_eq!(predictions.len(), 3);
    assert!(predictions
        .iter()
        .all(|prediction| prediction["sd"].as_f64().unwrap() > 0.0));
    assert_eq!(exact["fit_state"], "complete");
    let exact_predictions = exact["predictions"].as_array().expect("exact predictions");
    let squared_error = predictions
        .iter()
        .zip(exact_predictions)
        .map(|(approximate, exact)| {
            let difference =
                approximate["mean"].as_f64().unwrap() - exact["mean"].as_f64().unwrap();
            difference * difference
        })
        .sum::<f64>();
    let rmse = (squared_error / predictions.len() as f64).sqrt();
    assert!(rmse <= 0.35, "variational/exact prediction RMSE {rmse}");
}
