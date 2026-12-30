#![cfg(feature = "cli")]

use crate::support::{bayes_inputs::joint_location_mark, input_files::InputFiles};

#[test]
fn joint_location_mark_fit_uses_prespecified_pattern_holdout_and_patient_ecology() {
    let (location, marks) = joint_location_mark::tables();
    let inputs = InputFiles::new(&[("--location-input", &location), ("--mark-input", &marks)]);
    let result = inputs.run(&format!(
        "bayes fit-joint-replicated-location-mark {}",
        joint_location_mark::FIT
    ));
    assert_eq!(
        result["format"],
        "marklab.joint_replicated_location_mark_fit"
    );
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(result["patient_count"], 4);
    assert_eq!(result["pattern_count"], 8);
    assert_eq!(result["training_pattern_count"], 4);
    assert_eq!(result["heldout_pattern_count"], 4);
    assert_eq!(result["type_ids"], serde_json::json!(["A", "B", "C"]));
    assert!(
        result["joint_posterior"]["patient_ecology_sd"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    let number = |pointer: &str| result.pointer(pointer).unwrap().as_f64().unwrap();
    let score = |name: &str| {
        number(&format!(
            "/heldout_comparison/{name}/mean_log_predictive_density"
        ))
    };
    let difference = number("/heldout_comparison/joint_minus_separate_baselines/mean");
    let separate = score("location_only") + score("conditional_mark_only");
    assert!((difference - (score("joint") - separate)).abs() <= 1e-9);
    // Each patient holds out one of two equal patterns: two of 4 * (2 + 3 + 4) events and two of
    // 4 * (3 + 3 + 4). A third of the held-out marks have the reference type.
    assert_eq!(number("/posterior_predictive/total_count/observed"), 152.0);
    let proportion = number("/posterior_predictive/mark_proportions/observed");
    assert!((proportion - 1.0 / 3.0).abs() <= 1e-12);
}

#[test]
fn joint_location_mark_fit_rejects_a_single_chain_and_timeouts_outside_the_worker_range() {
    let (location, marks) = joint_location_mark::tables();
    let inputs = InputFiles::new(&[("--location-input", &location), ("--mark-input", &marks)]);
    let line = format!(
        "bayes fit-joint-replicated-location-mark {}",
        joint_location_mark::FIT
    );
    for (option, invalid, message) in [
        (
            "--chains 2",
            "--chains 1",
            "NUTS requires between 2 and 8 chains",
        ),
        (
            "--timeout-seconds 600",
            "--timeout-seconds 0",
            "joint location-mark controls or resources differ",
        ),
        (
            "--timeout-seconds 600",
            "--timeout-seconds 3601",
            "joint location-mark controls or resources differ",
        ),
    ] {
        let changed = line.replace(option, invalid);
        assert_ne!(changed, line);
        inputs.assert_rejected(&changed, message);
    }
}
