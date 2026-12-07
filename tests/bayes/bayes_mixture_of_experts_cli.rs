#![cfg(feature = "cli")]

use std::fs;

use assert_cmd::Command;

#[test]
fn mixture_gate_learns_context_and_masks_unavailable_experts() {
    let directory = tempfile::tempdir().expect("tempdir");
    let input = directory.path().join("experts.csv");
    let mut fixture =
        "patient_id,split,expert_prediction_source,label,context_signal,expert_a,expert_b\n"
            .to_owned();
    for index in 0..30 {
        let split = if index < 12 {
            "gate_train"
        } else if index < 22 {
            "calibration"
        } else {
            "test"
        };
        let label = u8::from(!(index as usize).is_multiple_of(2));
        let context = if index % 4 < 2 {
            -1.0 - 0.01 * index as f64
        } else {
            1.0 + 0.01 * index as f64
        };
        let accurate = if label == 1 { 0.85 } else { 0.15 };
        let weak = if label == 1 { 0.55 } else { 0.45 };
        let (mut a, mut b) = if context < 0.0 {
            (accurate.to_string(), weak.to_string())
        } else {
            (weak.to_string(), accurate.to_string())
        };
        if index == 24 {
            a.clear();
        }
        if index == 27 {
            b.clear();
        }
        fixture.push_str(&format!(
            "p{index:02},{split},patient_level_out_of_fold,{label},{context},{a},{b}\n"
        ));
    }
    fs::write(&input, fixture).expect("fixture");
    let output = directory.path().join("result.json");

    Command::cargo_bin("marklab")
        .expect("binary")
        .args([
            "bayes",
            "mixture-of-experts-fusion",
            "--input",
            input.to_str().expect("input path"),
            "--l2-penalty",
            "0.1",
            "--entropy-regularization",
            "0.01",
            "--ood-validation-quantile",
            "0.9",
            "--timeout-seconds",
            "30",
            "--out",
            output.to_str().expect("output path"),
        ])
        .assert()
        .success();

    let result: serde_json::Value =
        serde_json::from_slice(&fs::read(output).expect("result")).expect("JSON");
    assert_eq!(result["format"], "marklab.mixture_of_experts_fusion");
    assert_eq!(
        result["expert_prediction_source"],
        "patient_level_out_of_fold"
    );
    assert_eq!(
        result["gating_features"],
        serde_json::json!(["context_signal", "expert_a_available", "expert_b_available"])
    );
    let predictions = result["predictions"].as_array().unwrap();
    assert_eq!(predictions.len(), 8);
    let negative = predictions
        .iter()
        .find(|row| row["patient_id"] == "p25")
        .unwrap();
    assert!(
        negative["gating_weights"][0].as_f64().unwrap()
            > negative["gating_weights"][1].as_f64().unwrap()
    );
    let positive = predictions
        .iter()
        .find(|row| row["patient_id"] == "p26")
        .unwrap();
    assert!(
        positive["gating_weights"][1].as_f64().unwrap()
            > positive["gating_weights"][0].as_f64().unwrap()
    );
    let missing_a = predictions
        .iter()
        .find(|row| row["patient_id"] == "p24")
        .unwrap();
    assert_eq!(missing_a["gating_weights"], serde_json::json!([0.0, 1.0]));
    let missing_b = predictions
        .iter()
        .find(|row| row["patient_id"] == "p27")
        .unwrap();
    assert_eq!(missing_b["gating_weights"], serde_json::json!([1.0, 0.0]));
    assert!(result["ood_threshold"].as_f64().unwrap().is_finite());
    assert!(result["metrics"]["brier_score"].as_f64().unwrap() < 0.25);
}

/// The existing fixture with an optional `context_extra` column that is 0.5 on every
/// `gate_train` patient and differs elsewhere; `constant_signal` makes `context_signal` 1.0 on
/// every `gate_train` patient.
fn experts_csv(extra: bool, constant_signal: bool) -> String {
    let mut csv = String::from("patient_id,split,expert_prediction_source,label,context_signal,");
    if extra {
        csv.push_str("context_extra,");
    }
    csv.push_str("expert_a,expert_b\n");
    for index in 0..30 {
        let split = if index < 12 {
            "gate_train"
        } else if index < 22 {
            "calibration"
        } else {
            "test"
        };
        let label = u8::from(!(index as usize).is_multiple_of(2));
        let mut context = if index % 4 < 2 {
            -1.0 - 0.01 * index as f64
        } else {
            1.0 + 0.01 * index as f64
        };
        if constant_signal && split == "gate_train" {
            context = 1.0;
        }
        let accurate = if label == 1 { 0.85 } else { 0.15 };
        let weak = if label == 1 { 0.55 } else { 0.45 };
        let (a, b) = if context < 0.0 {
            (accurate, weak)
        } else {
            (weak, accurate)
        };
        let extra = match (extra, split) {
            (false, _) => String::new(),
            (true, "gate_train") => "0.5,".to_owned(),
            (true, _) => format!("{},", index as f64 - 20.0),
        };
        csv.push_str(&format!(
            "p{index:02},{split},patient_level_out_of_fold,{label},{context},{extra}{a},{b}\n"
        ));
    }
    csv
}

fn run_experts(directory: &std::path::Path, csv: &str) -> assert_cmd::assert::Assert {
    let input = directory.join("experts.csv");
    fs::write(&input, csv).expect("fixture");
    Command::cargo_bin("marklab")
        .expect("binary")
        .args([
            "bayes",
            "mixture-of-experts-fusion",
            "--input",
            input.to_str().expect("input path"),
            "--l2-penalty",
            "0.1",
            "--entropy-regularization",
            "0.01",
            "--ood-validation-quantile",
            "0.9",
            "--timeout-seconds",
            "30",
            "--out",
            directory.join("result.json").to_str().expect("output path"),
        ])
        .assert()
}

fn experts_result(csv: &str) -> serde_json::Value {
    let directory = tempfile::tempdir().expect("tempdir");
    run_experts(directory.path(), csv).success();
    serde_json::from_slice(&fs::read(directory.path().join("result.json")).expect("result"))
        .expect("JSON")
}

#[test]
fn a_context_feature_constant_on_gate_train_is_left_out_of_the_gate() {
    let mut with_extra = experts_result(&experts_csv(true, false));
    let without = experts_result(&experts_csv(false, false));
    let model = &with_extra["model"];
    assert_eq!(
        model["inactive_features"],
        serde_json::json!(["context_extra"])
    );
    assert!(without["model"].get("inactive_features").is_none());
    // Coefficient rows are [intercept, context_signal, context_extra, availability...].
    let coefficients = model["coefficients_row_major"].as_array().unwrap();
    let reference = without["model"]["coefficients_row_major"]
        .as_array()
        .unwrap();
    for (row, expected) in coefficients.chunks(5).zip(reference.chunks(4)) {
        assert_eq!(row[2], 0.0);
        assert_eq!([&row[..2], &row[3..]].concat(), expected);
    }
    // The gate is fitted on the same values in the same order, so every number is identical.
    for key in ["predictions", "calibrator", "ood_threshold", "metrics"] {
        assert_eq!(with_extra[key], without[key], "{key}");
    }
    with_extra["model"]["context_training_mean"]
        .as_array_mut()
        .unwrap()
        .remove(1);
    assert_eq!(
        with_extra["model"]["context_training_mean"],
        without["model"]["context_training_mean"]
    );
}

#[test]
fn a_gate_without_an_active_context_feature_is_rejected() {
    let directory = tempfile::tempdir().expect("tempdir");
    run_experts(directory.path(), &experts_csv(false, true))
        .failure()
        .stderr(predicates::str::contains(
            "every gating context feature must vary on gate_train",
        ));
}
