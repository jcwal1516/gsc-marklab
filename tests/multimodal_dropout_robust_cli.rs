#![cfg(feature = "cli")]

use std::fs;

use assert_cmd::Command;

/// A dropout request of `row_count` patients; the last six are held out.
fn dropout_request(row_count: usize) -> serde_json::Value {
    let rows = (0..row_count)
        .map(|index| {
            let z = (index as f64 - 11.5) / 5.0;
            serde_json::json!({
                "entity_id":format!("p{index:02}"),
                "split":if index < row_count - 6 {"train"} else {"test"},
                "views":[
                    {"values":[z,0.5*z]},
                    {"values":[1.5*z,-z]}
                ]
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "design":{
            "entity_level":"patient",
            "modalities":[
                {"id":"morphology","measurement_status":"measured","likelihood":"gaussian","feature_names":["m1","m2"]},
                {"id":"ihc","measurement_status":"measured","likelihood":"gaussian","feature_names":["i1","i2"]}
            ],
            "missingness_assumption":"structurally_absent_or_mar",
            "coordinate_frame":null
        },
        "rows":rows,
        "latent_dimensions":1,
        "dropout_patterns":[
            {"pattern_id":"morphology_only","retained_modalities":["morphology"],"probability":0.5},
            {"pattern_id":"ihc_only","retained_modalities":["ihc"],"probability":0.5}
        ],
        "required_anchor_modalities":["morphology","ihc"],
        "consistency_weight":0.5,
        "parameter_precision":0.1,
        "maximum_iterations":500,
        "seed":43,
        "timeout_seconds":60
    })
}

/// Run `dropout-robust` on `fixture`, writing the result to `output`.
fn train(
    directory: &std::path::Path,
    fixture: &serde_json::Value,
    output: &std::path::Path,
) -> assert_cmd::assert::Assert {
    let input = directory.join("dropout.json");
    fs::write(&input, serde_json::to_vec(fixture).unwrap()).expect("fixture");
    Command::cargo_bin("marklab")
        .expect("binary")
        .args([
            "multimodal",
            "dropout-robust",
            "--input",
            input.to_str().unwrap(),
            "--out",
            output.to_str().unwrap(),
        ])
        .assert()
}

#[test]
fn modality_dropout_rejects_more_patient_rows_than_the_sibling_factor_models_accept() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output = directory.path().join("result.json");
    train(directory.path(), &dropout_request(10_001), &output)
        .code(1)
        .stderr(predicates::str::contains(
            "modality dropout requires measured patient Gaussian views",
        ));
    assert!(!output.exists());
}

#[test]
fn modality_dropout_training_recovers_each_missing_view_on_heldout_patients() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output = directory.path().join("result.json");
    train(directory.path(), &dropout_request(24), &output).success();

    let result: serde_json::Value =
        serde_json::from_slice(&fs::read(output).unwrap()).expect("JSON");
    assert_eq!(result["format"], "marklab.modality_robust_inference_model");
    assert_eq!(result["pattern_validation"].as_array().unwrap().len(), 2);
    assert!(result["pattern_validation"]
        .as_array()
        .unwrap()
        .iter()
        .all(|pattern| {
            pattern["heldout_missing_view_rmse"].as_f64().unwrap() < 0.3
                && pattern["heldout_patient_count"].as_u64().unwrap() == 6
        }));
    assert!(
        result["diagnostics"]["objective_final"].as_f64().unwrap()
            < result["diagnostics"]["objective_initial"].as_f64().unwrap()
    );
    assert_eq!(result["fit_state"], "approximate_only");
}
