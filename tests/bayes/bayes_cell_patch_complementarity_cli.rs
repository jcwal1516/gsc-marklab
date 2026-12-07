#![cfg(feature = "cli")]

use assert_cmd::Command;
use std::{fmt::Write as _, fs};

#[test]
fn complementarity_is_nested_patient_held_out_and_detects_patch_increment() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("patients.csv");
    let output = directory.path().join("output.json");
    let mut csv = String::from(
        "patient_id,outer_fold,inner_fold,target,technical_0,clinical_0,compartment_0,acquisition_0,cell_0,patch_0,neighbor_0,measured_0\n",
    );
    for index in 0..24 {
        let target = index as f64 * 0.75 - 4.0;
        writeln!(
            csv,
            "p{index},{},{},{target},{},{},{},{},{},{target},{},{}",
            index % 4,
            (index / 4) % 3,
            index % 2,
            index % 3,
            index % 4,
            index % 5,
            (index as f64 * 0.37).sin(),
            (index as f64 * 0.23).cos(),
            (index as f64 * 0.19).sin(),
        )
        .unwrap();
    }
    fs::write(&input, csv).unwrap();

    Command::cargo_bin("marklab")
        .unwrap()
        .args([
            "bayes",
            "test-cell-patch-complementarity",
            "--input",
            input.to_str().unwrap(),
            "--outer-folds",
            "4",
            "--inner-folds",
            "3",
            "--ridge-alphas",
            "0,0.01,0.1,1,10",
            "--permutations",
            "99",
            "--seed",
            "1409",
            "--timeout-seconds",
            "120",
            "--out",
            output.to_str().unwrap(),
        ])
        .assert()
        .success();

    let result: serde_json::Value = serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
    assert_eq!(result["format"], "marklab.cell_patch_complementarity");
    assert_eq!(result["version"], 1);
    assert_eq!(result["backend"]["name"], "scipy");
    assert_eq!(result["backend"]["version"], "1.18.1");
    assert_eq!(result["patient_count"], 24);
    assert_eq!(result["outer_folds"], 4);
    assert_eq!(result["inner_folds"], 3);
    assert_eq!(result["models"].as_array().unwrap().len(), 6);
    assert_eq!(result["comparisons"].as_array().unwrap().len(), 6);
    assert_eq!(
        result["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["model_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        [
            "baseline",
            "baseline_plus_cell",
            "baseline_plus_patch",
            "baseline_plus_cell_patch",
            "baseline_plus_cell_patch_neighbor",
            "baseline_plus_cell_patch_neighbor_measured",
        ]
    );
    let baseline = result["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["model_id"] == "baseline")
        .unwrap();
    let patch = result["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["model_id"] == "baseline_plus_patch")
        .unwrap();
    assert!(patch["rmse"].as_f64().unwrap() < 0.1);
    assert!(patch["rmse"].as_f64().unwrap() < baseline["rmse"].as_f64().unwrap() * 0.25);
    assert_eq!(patch["predictions"].as_array().unwrap().len(), 24);
    let increment = result["comparisons"]
        .as_array()
        .unwrap()
        .iter()
        .find(|comparison| comparison["comparison_id"] == "baseline_plus_patch_minus_baseline")
        .unwrap();
    assert!(
        increment["mean_absolute_error_effect_expanded_minus_base"]
            .as_f64()
            .unwrap()
            < 0.0
    );
    assert_eq!(increment["pair_count"], 24);
    assert_eq!(increment["permutations"], 99);
}

/// Patients of the existing fixture. `technical_1`, when requested, is 0.5 outside outer fold 0
/// and varies inside it; `constant_baseline` makes every baseline feature 1.0 outside fold 0.
fn complementarity_csv(technical_1: bool, constant_baseline: bool) -> String {
    let mut csv = String::from("patient_id,outer_fold,inner_fold,target,technical_0,");
    if technical_1 {
        csv.push_str("technical_1,");
    }
    csv.push_str("clinical_0,compartment_0,acquisition_0,cell_0,patch_0,neighbor_0,measured_0\n");
    for index in 0..24 {
        let target = index as f64 * 0.75 - 4.0;
        let fold = index % 4;
        let mut baseline = [index % 2, index % 3, index % 4, index % 5].map(|value| value as f64);
        if constant_baseline && fold != 0 {
            baseline = [1.0; 4];
        }
        let extra = if !technical_1 {
            String::new()
        } else if fold == 0 {
            format!("{},", index as f64 * 1.5)
        } else {
            "0.5,".to_owned()
        };
        writeln!(
            csv,
            "p{index},{fold},{},{target},{},{extra}{},{},{},{},{target},{},{}",
            (index / 4) % 3,
            baseline[0],
            baseline[1],
            baseline[2],
            baseline[3],
            (index as f64 * 0.37).sin(),
            (index as f64 * 0.23).cos(),
            (index as f64 * 0.19).sin(),
        )
        .unwrap();
    }
    csv
}

/// Run the command on `csv` in `directory`; returns the command assertion and output path.
fn run_complementarity(
    directory: &std::path::Path,
    csv: &str,
) -> (assert_cmd::assert::Assert, std::path::PathBuf) {
    let input = directory.join("patients.csv");
    let output = directory.join("output.json");
    fs::write(&input, csv).unwrap();
    let assert = Command::cargo_bin("marklab")
        .unwrap()
        .args([
            "bayes",
            "test-cell-patch-complementarity",
            "--input",
            input.to_str().unwrap(),
            "--outer-folds",
            "4",
            "--inner-folds",
            "3",
            "--ridge-alphas",
            "0,0.01,0.1,1,10",
            "--permutations",
            "99",
            "--seed",
            "1409",
            "--timeout-seconds",
            "120",
            "--out",
            output.to_str().unwrap(),
        ])
        .assert();
    (assert, output)
}

fn complementarity_result(csv: &str) -> serde_json::Value {
    let directory = tempfile::tempdir().unwrap();
    let (assert, output) = run_complementarity(directory.path(), csv);
    assert.success();
    serde_json::from_slice(&fs::read(output).unwrap()).unwrap()
}

/// Within 1e-9 relative, with a 1e-12 absolute floor: models that include `patch_0` fit the
/// target exactly, so their inner RMSE is rounding error.
fn close(left: &serde_json::Value, right: &serde_json::Value) -> bool {
    let (left, right) = (left.as_f64().unwrap(), right.as_f64().unwrap());
    (left - right).abs() <= 1e-9 * right.abs() + 1e-12
}

#[test]
fn a_feature_constant_on_fold_training_patients_is_left_out_of_that_fold() {
    let with_extra = complementarity_result(&complementarity_csv(true, false));
    let without = complementarity_result(&complementarity_csv(false, false));
    let models = with_extra["models"].as_array().unwrap();
    for (model, reference) in models.iter().zip(without["models"].as_array().unwrap()) {
        assert_eq!(model["model_id"], reference["model_id"]);
        let fold = &model["fold_selections"][0];
        let expected = &reference["fold_selections"][0];
        assert_eq!(
            fold["inactive_features"],
            serde_json::json!(["technical_1"])
        );
        assert!(expected.get("inactive_features").is_none());
        assert_eq!(fold["ridge_alpha"], expected["ridge_alpha"]);
        // Ridge solves on bit-identical active columns; BLAS may still round differently.
        assert!(close(&fold["inner_rmse"], &expected["inner_rmse"]));
        for later in &model["fold_selections"].as_array().unwrap()[1..] {
            assert!(later.get("inactive_features").is_none());
        }
        for (row, other) in model["predictions"]
            .as_array()
            .unwrap()
            .iter()
            .zip(reference["predictions"].as_array().unwrap())
            .filter(|(row, _)| row["outer_fold"] == 0)
        {
            assert_eq!(row["patient_id"], other["patient_id"]);
            assert!(close(&row["predicted"], &other["predicted"]));
        }
    }
}

#[test]
fn a_comparison_of_two_exact_fits_is_an_exact_tie_whatever_the_rounding() {
    // Every model with `patch_0` predicts the target exactly, so their per-patient losses
    // differ by rounding error alone: each such difference is a tie, the statistic is 0 and the
    // p-value is 1, also after one feature value moves by 1e-15 relative.
    let csv = complementarity_csv(false, false);
    let cell = (5.0_f64 * 0.37).sin();
    let original = format!(",{cell},");
    assert_eq!(csv.matches(&original).count(), 1);
    let nudged = csv.replace(&original, &format!(",{},", cell * (1.0 + 1e-15)));
    assert_ne!(nudged, csv);
    for input in [csv, nudged] {
        let result = complementarity_result(&input);
        let comparisons = result["comparisons"].as_array().unwrap();
        for comparison in &comparisons[3..] {
            assert_eq!(comparison["p_value_two_sided"], 1.0, "{comparison}");
            assert_eq!(comparison["studentized_statistic"], 0.0, "{comparison}");
            assert_eq!(
                comparison["mean_absolute_error_effect_expanded_minus_base"], 0.0,
                "{comparison}"
            );
            assert_eq!(comparison["pair_count"], 24);
        }
        // Adding the exact feature to a model without it is no tie.
        for comparison in &comparisons[1..3] {
            assert!(comparison["p_value_two_sided"].as_f64().unwrap() < 0.05);
        }
    }
}

#[test]
fn a_fold_without_an_active_feature_fits_the_intercept_only_model() {
    // Outside outer fold 0 every baseline feature is 1.0, so fold 0's baseline model has no
    // active feature: it lists all four and predicts the training mean of the target, as it
    // did before the inactive-feature rule.
    let result = complementarity_result(&complementarity_csv(false, true));
    let models = result["models"].as_array().unwrap();
    let baseline = models
        .iter()
        .find(|model| model["model_id"] == "baseline")
        .unwrap();
    assert_eq!(
        baseline["fold_selections"][0]["inactive_features"],
        serde_json::json!([
            "technical_0",
            "clinical_0",
            "compartment_0",
            "acquisition_0"
        ])
    );
    let targets = (0..24)
        .filter(|index| index % 4 != 0)
        .map(|index| index as f64 * 0.75 - 4.0)
        .collect::<Vec<_>>();
    let training_mean = targets.iter().sum::<f64>() / targets.len() as f64;
    for row in baseline["predictions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["outer_fold"] == 0)
    {
        assert!((row["predicted"].as_f64().unwrap() - training_mean).abs() < 1e-12);
    }
}
