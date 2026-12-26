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
    for name in ["joint", "location_only", "conditional_mark_only"] {
        assert!(
            result["heldout_comparison"][name]["mean_log_predictive_density"]
                .as_f64()
                .unwrap()
                .is_finite()
        );
    }
    assert!(
        result["heldout_comparison"]["joint_minus_separate_baselines"]["mean"]
            .as_f64()
            .unwrap()
            .is_finite()
    );
    for name in ["total_count", "mark_proportions", "cross_type_enrichment"] {
        assert!(
            result["posterior_predictive"][name]["two_sided_tail_probability"]
                .as_f64()
                .unwrap()
                .is_finite()
        );
    }
    if result["fit_state"] == "complete" {
        assert_eq!(
            result["claim_status"],
            "joint_spatial_association_not_communication_or_causality"
        );
    } else {
        assert_eq!(result["fit_state"], "nonconverged");
        assert_eq!(
            result["claim_status"],
            "diagnostic_only_nonconverged_joint_location_mark"
        );
    }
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
