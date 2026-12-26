#![cfg(feature = "cli")]

use std::fmt::Write as _;

use crate::support::{
    bayes_inputs::patient_models::{HIERARCHICAL_NORMAL, HIERARCHICAL_NORMAL_CSV},
    command::run,
    input_files::InputFiles,
};

#[test]
fn hierarchical_normal_recovers_population_and_partially_pools_patients() {
    let result = run(
        &format!(
            "bayes hierarchical-normal {HIERARCHICAL_NORMAL} --tune 1000 --draws 2000 \
             --target-accept 0.95 --seed 20260825"
        ),
        HIERARCHICAL_NORMAL_CSV,
    );
    assert_eq!(result["format"], "marklab.bayesian_hierarchical_fit");
    assert_eq!(result["version"], 1);
    assert_eq!(result["fit_state"], "complete", "{}", result["diagnostics"]);
    assert_eq!(result["claim_status"], "experimental");
    assert_eq!(result["backend"]["name"], "pymc");
    assert_eq!(result["backend"]["version"], "6.3.0");
    assert_eq!(
        result["model"]["family"],
        "gaussian_patient_varying_intercept"
    );
    assert_eq!(result["model"]["hierarchy"], serde_json::json!(["patient"]));
    assert_eq!(result["input"]["patients"], 6);
    assert_eq!(result["input"]["observations"], 24);

    let global_mean = result["posterior"]["global_mean"]["mean"]
        .as_f64()
        .expect("global mean");
    let between_patient_sd = result["posterior"]["between_patient_sd"]["mean"]
        .as_f64()
        .expect("between-patient SD");
    assert!((global_mean - 2.0).abs() <= 0.4, "{global_mean}");
    assert!(
        (between_patient_sd - 1.1).abs() <= 0.6,
        "{between_patient_sd}"
    );

    let patients = result["partial_pooling"].as_array().expect("patients");
    assert_eq!(patients.len(), 6);
    assert_eq!(patients[0]["patient_id"], "p-1");
    assert_eq!(patients[5]["patient_id"], "p-6");
    let low_raw = patients[0]["raw_mean"].as_f64().expect("low raw");
    let low_posterior = patients[0]["posterior_mean"]
        .as_f64()
        .expect("low posterior");
    let high_raw = patients[5]["raw_mean"].as_f64().expect("high raw");
    let high_posterior = patients[5]["posterior_mean"]
        .as_f64()
        .expect("high posterior");
    assert!(low_posterior > low_raw);
    assert!(high_posterior < high_raw);
    assert!(patients
        .iter()
        .all(|patient| patient["warning"] == "shrinkage_is_model_dependent_not_a_quality_score"));

    assert!(result["posterior"]["variance_partition_mean"]
        .as_f64()
        .expect("variance partition")
        .is_finite());
    assert_eq!(result["diagnostics"]["prior_predictive_finite"], true);
    assert_eq!(result["diagnostics"]["posterior_finite"], true);
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(result["diagnostics"]["max_tree_depth_hits"], 0);
    assert!(
        result["posterior_predictive"]["replicated_global_mean_mean"]
            .as_f64()
            .expect("predictive mean")
            .is_finite()
    );
}

#[test]
fn patient_hierarchies_refuse_only_fits_whose_result_could_pass_the_worker_output_limit() {
    const SAMPLING: &str = "--tune 100 --draws 100 --target-accept 0.9 --seed 1";
    const STARTS_THE_BACKEND: &str = "external backend execution is disabled";
    let student_t = |command: &str| {
        format!(
            "bayes {command} --global-prior-mean 0 --global-prior-sd 1 \
             --between-patient-sd-prior 1 --observation-sd-prior 1 \
             --degrees-of-freedom-excess-rate 0.1 --chains 2 --timeout-seconds 60 {SAMPLING}"
        )
    };
    let fits = [
        format!("bayes hierarchical-normal {HIERARCHICAL_NORMAL} {SAMPLING}"),
        student_t("student-t-hierarchy"),
    ];
    let accented = "\u{e9}".repeat(120);
    for (patients, suffix, message) in [
        (
            50_000,
            "",
            "a result for 50000 patients can take 18.2 MiB, more than the 16 MiB a worker may return",
        ),
        (16_000, &accented, "a result for 16000 patients can take 16.8 MiB"),
        (44_000, "", STARTS_THE_BACKEND),
        (15_000, &accented, STARTS_THE_BACKEND),
    ] {
        let mut table = String::from("patient_id,observation\n");
        for patient in 0..patients {
            writeln!(table, "p{patient}{suffix},0\np{patient}{suffix},1").unwrap();
        }
        let inputs = InputFiles::new(&[("--input", &table)]);
        for fit in &fits {
            inputs.assert_rejected(fit, message);
        }
        if patients == 50_000 {
            // Calibration returns no patient rows.
            let calibration = format!(
                "{} --replicates 20 --minimum-rank-uniformity-p-value 0.001 \
                 --minimum-coverage-90 0.7 --maximum-coverage-90 1",
                student_t("student-t-hierarchy-sbc")
            );
            inputs.assert_rejected(&calibration, STARTS_THE_BACKEND);
        }
    }
}
