#![cfg(feature = "cli")]

use crate::{
    sbc_diagnostics::{assert_calibrated, ACCEPTANCE},
    support::{bayes_inputs::patient_models::BETA_BINOMIAL_SLIDES, command::run, worker_sources},
};

#[test]
fn repeated_slide_hierarchy_sbc_has_complete_rank_coverage_and_disposition() {
    let mut csv = String::from("slide_id,patient_id,group,gender,successes,trials\n");
    for (group, gender) in [
        ("MSS", "Male"),
        ("MSS", "Female"),
        ("MSI", "Male"),
        ("MSI", "Female"),
    ] {
        for patient in 0..4_u64 {
            for slide in 0..2_u64 {
                csv.push_str(&format!(
                    "{group}-{gender}-{patient}-s{slide},{group}-{gender}-{patient},{group},{gender},0,100\n"
                ));
            }
        }
    }
    let result = run(
        &format!(
            "bayes beta-binomial-group-gender-slide-hierarchy-sbc {BETA_BINOMIAL_SLIDES} \
             {ACCEPTANCE} --tune 1500 --draws 3000 --seed 20260827 --timeout-seconds 900"
        ),
        csv,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_beta_binomial_group_gender_slide_hierarchy_sbc"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["replicates"].as_array().unwrap().len(), 20);
    assert!(result["failures"].as_array().unwrap().is_empty());
    let repository = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let worker_directory = repository.join("workers/python");
    assert_eq!(
        result["backend"]["worker_sha256"],
        worker_sources::worker_source_sha256(
            &worker_directory
                .join("marklab_numpyro_beta_binomial_group_gender_slide_hierarchy_sbc_worker.py")
        )
    );
    for parameter in [
        "intercept_log_odds",
        "group_log_odds_effect",
        "gender_log_odds_effect",
        "patient_log_odds_sd",
        "slide_concentration",
        "marginal_probability_difference",
        "patient_probability_0",
        "patient_random_effect_0",
    ] {
        assert_calibrated(&result["diagnostics"][parameter], 0.7);
    }
}
