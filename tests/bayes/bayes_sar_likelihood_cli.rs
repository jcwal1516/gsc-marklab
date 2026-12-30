#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn lag_and_error_likelihoods_match_two_region_oracles() {
    let inputs = two_regions("region_id,y,x\na,1,0\nb,2,1\n");
    let lag = inputs.run(&likelihood("lag"));
    let error = inputs.run(&likelihood("error"));
    // W swaps the two regions, so |I - rho W| = 1 - rho^2 = 0.9375. The lag residual
    // (I - rho W)y - X beta is (0, 0.5); the error residual (I - rho W)(y - X beta) is
    // (0.3125, 0.625).
    let gaussian =
        |rss: f64| 0.9375_f64.ln() - (2.0 * std::f64::consts::PI * 1.44).ln() - rss / (2.0 * 1.44);
    assert_eq!(lag["format"], "marklab.sar_likelihood");
    assert_eq!(lag["model_type"], "lag");
    assert!((lag["log_abs_determinant"].as_f64().unwrap() - 0.9375_f64.ln()).abs() <= 1e-12);
    assert!((lag["residual_sum_squares"].as_f64().unwrap() - 0.25).abs() <= 1e-12);
    assert!((lag["log_likelihood"].as_f64().unwrap() - gaussian(0.25)).abs() <= 1e-12);
    assert_eq!(lag["impacts"][0]["predictor"], "x");
    assert!((lag["impacts"][0]["direct"].as_f64().unwrap() - 0.8).abs() <= 1e-12);
    assert!((lag["impacts"][0]["indirect"].as_f64().unwrap() - 0.2).abs() <= 1e-12);
    assert!((lag["impacts"][0]["total"].as_f64().unwrap() - 1.0).abs() <= 1e-12);
    assert_eq!(error["model_type"], "error");
    assert!((error["residual_sum_squares"].as_f64().unwrap() - 0.48828125).abs() <= 1e-12);
    assert!((error["log_likelihood"].as_f64().unwrap() - gaussian(0.48828125)).abs() <= 1e-12);
    assert_eq!(error["impacts"], serde_json::json!([]));
    assert_eq!(
        error["claim_status"],
        "experimental_fixed_parameter_likelihood"
    );
}

#[test]
fn predictor_names_must_be_unique_identifiers_other_than_intercept() {
    for (predictors, message) in [
        (
            "x\u{1}",
            "SAR predictor name must be a nonempty identifier of at most 255 bytes without \
             surrounding whitespace or control characters",
        ),
        (
            "x,x",
            "SAR predictor names must be exact, unique, and not intercept",
        ),
    ] {
        let values = predictors.split(',').map(|_| ",0").collect::<String>();
        let data = format!("region_id,y,{predictors}\na,1{values}\nb,2{values}\n");
        two_regions(&data).assert_rejected(&likelihood("lag"), message);
    }
}

fn two_regions(data: &str) -> InputFiles {
    InputFiles::new(&[
        ("--regions", "region_id\na\nb\n"),
        (
            "--edges",
            "source_region,target_region,weight\na,b,1\nb,a,1\n",
        ),
        (
            "--coefficients",
            "predictor,coefficient\nintercept,0.5\nx,0.75\n",
        ),
        ("--data", data),
    ])
}

fn likelihood(model: &str) -> String {
    format!(
        "bayes sar-likelihood --model {model} --rho 0.25 --sigma 1.2 \
         --interpretation descriptive"
    )
}
