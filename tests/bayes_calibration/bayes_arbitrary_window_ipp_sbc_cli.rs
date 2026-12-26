#![cfg(feature = "cli")]

use std::fmt::Write as _;

use crate::support::{
    bayes_inputs::exact_window::{ipp_events, IPP_QUADRATURE, IPP_WINDOW},
    input_files::InputFiles,
};

#[test]
fn weighted_exact_window_ipp_sbc_calibrates_both_parameters_and_total_intensity() {
    let inputs = InputFiles::new(&[
        ("--events", &ipp_events()),
        ("--quadrature", IPP_QUADRATURE),
        ("--window", IPP_WINDOW),
    ]);
    let result = inputs.run(
        "bayes arbitrary-window-ipp-sbc --intercept-prior-mean 3.2 --intercept-prior-sd 0.5 \
         --coefficient-prior-mean 0 --coefficient-prior-sd 0.5 --chains 2 --tune 200 \
         --draws 400 --target-accept 0.9 --seed 20260828 --replicates 20 --maximum-events 50 \
         --maximum-quadrature-nodes 4 --maximum-generated-count 100000 \
         --maximum-total-work 100000 --timeout-seconds 180",
    );
    assert_eq!(result["format"], "marklab.arbitrary_window_ipp_sbc");
    assert_eq!(result["completed_replicates"], 20);
    assert_eq!(result["failed_replicates"], 0);
    assert_eq!(result["calibration"]["intercept"]["accepted"], true);
    assert_eq!(result["calibration"]["coefficient"]["accepted"], true);
    assert_eq!(
        result["calibration"]["total_expected_count"]["accepted"],
        true
    );
    assert_eq!(result["calibration_status"], "accepted");
    assert_eq!(
        result["claim_status"],
        "synthetic_prior_generative_calibration_only"
    );
}

#[test]
fn weighted_exact_window_ipp_sbc_reports_prior_draws_above_the_count_ceiling() {
    let mut event_csv = String::from("event_id,x_um,y_um,covariate,offset\n");
    for index in 0..20 {
        let covariate = if index < 10 { -1 } else { 1 };
        writeln!(event_csv, "e-{index:02},0.5,0.5,{covariate},0").unwrap();
    }

    let inputs = InputFiles::new(&[
        ("--events", &event_csv),
        (
            "--quadrature",
            "node_id,x_um,y_um,weight_um2,covariate,offset\nq1,0.25,0.25,0.25,-1,0\nq2,0.75,0.25,0.25,-1,0\nq3,0.25,0.75,0.25,1,0\nq4,0.75,0.75,0.25,1,0\n",
        ),
        (
            "--window",
            r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[1,0],[1,1],[0,1],[0,0]]]]}"#,
        ),
    ]);
    let result = inputs.run(
        "bayes arbitrary-window-ipp-sbc --intercept-prior-mean 20 --intercept-prior-sd 0.01 \
         --coefficient-prior-mean 0 --coefficient-prior-sd 0.01 --chains 2 --tune 100 \
         --draws 100 --target-accept 0.9 --seed 20260828 --replicates 20 --maximum-events 20 \
         --maximum-quadrature-nodes 4 --maximum-generated-count 1 --maximum-total-work 40000 \
         --timeout-seconds 30",
    );
    assert_eq!(result["completed_replicates"], 0);
    assert_eq!(result["failed_replicates"], 20);
    assert_eq!(result["calibration"]["intercept"]["accepted"], false);
    assert_eq!(result["calibration_status"], "not_accepted");
    assert!(result["failures"]
        .as_array()
        .unwrap()
        .iter()
        .all(|failure| failure["reason"] == "generated_count_resource_ceiling"));
}
