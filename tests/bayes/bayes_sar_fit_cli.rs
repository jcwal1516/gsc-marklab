#![cfg(feature = "cli")]

use crate::support::{bayes_inputs::region_ring::region_ring, input_files::InputFiles};

#[test]
fn fitted_lag_completes_and_error_mode_reports_diagnostics() {
    let (regions, edges) = region_ring(8);
    let inputs = InputFiles::new(&[
        ("--regions", &regions),
        ("--edges", &edges),
        (
            "--data",
            "region_id,y,x\n\
r0,-0.09000877394856459,-1\n\
r1,-0.25599346988090443,-0.7\n\
r2,0.5167189747425349,-0.3\n\
r3,0.9007866348311374,0\n\
r4,1.4885252574650478,0.2\n\
r5,1.7560484149358488,0.5\n\
r6,2.351797508773948,0.8\n\
r7,2.1892683102238073,1\n",
        ),
    ]);
    let options = "--interpretation descriptive --intercept-prior-mean 0 --intercept-prior-sd 3 \
         --coefficient-prior-sd 2 --rho-bound 0.95 --sigma-prior-sd 1 --chains 2 --tune 1500 \
         --draws 1000 --timeout-seconds 180";
    let result = inputs.run(&format!(
        "bayes sar-fit {options} --model lag --target-accept 0.95 --seed 7301"
    ));
    let error_result = inputs.run(&format!(
        "bayes sar-fit {options} --model error --target-accept 0.99 --seed 7302"
    ));
    assert_eq!(result["format"], "marklab.bayesian_sar_fit");
    assert_eq!(result["fit_state"], "complete");
    let slope = &result["posterior"]["coefficients"][0];
    assert_eq!(slope["predictor"], "x");
    assert!((0.5..=1.8).contains(&slope["mean"].as_f64().unwrap()));
    assert!((0.0..=0.75).contains(&result["posterior"]["rho"]["mean"].as_f64().unwrap()));
    assert_eq!(result["impacts"][0]["predictor"], "x");
    assert!(result["impacts"][0]["direct"]["mean"].as_f64().unwrap() > 0.0);
    assert!(result["impacts"][0]["total"]["mean"].as_f64().unwrap() > 0.0);
    assert!(
        (result["posterior_predictive"]["observed_mean"]
            .as_f64()
            .unwrap()
            - 1.107142857142857)
            .abs()
            <= 1e-12
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(result["claim_status"], "experimental");

    assert_eq!(error_result["fit_state"], "nonconverged");
    assert_eq!(error_result["model"]["model_type"], "error");
    assert_eq!(error_result["impacts"], serde_json::json!([]));
    assert_eq!(error_result["diagnostics"]["divergences"], 0);
    assert_eq!(error_result["diagnostics"]["max_tree_depth_hits"], 0);
    assert_eq!(error_result["claim_status"], "diagnostic_only_nonconverged");
}
