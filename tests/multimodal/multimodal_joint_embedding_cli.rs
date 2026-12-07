#![cfg(feature = "cli")]

use std::{fs, path::Path};

use assert_cmd::Command;
use serde_json::Value;

fn invoke(action: &str, input: &Path, output: &Path) -> Command {
    let mut command = Command::cargo_bin("marklab").unwrap();
    command
        .args(["multimodal", "joint-embedding", action, "--input"])
        .arg(input)
        .arg("--out")
        .arg(output);
    command
}

#[test]
fn arbitrary_paired_views_fit_transform_and_evaluate_through_the_pinned_worker() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("input.json");
    let model = directory.path().join("model.json");
    let transformed = directory.path().join("transformed.json");
    let evaluation = directory.path().join("evaluation.json");
    let mut spec: Value =
        serde_json::from_str(include_str!("../../examples/joint-embedding.json")).unwrap();
    fs::write(&input, serde_json::to_vec(&spec).unwrap()).unwrap();
    invoke("evaluate", &input, &evaluation).assert().success();
    let result: Value = serde_json::from_slice(&fs::read(&evaluation).unwrap()).unwrap();
    assert_eq!(result["format"], "marklab.joint_embedding_evaluate");
    assert_eq!(result["claim_status"], "research_only");
    assert_eq!(result["models"].as_array().unwrap().len(), 7);
    let shared = result["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["name"] == "joint")
        .unwrap();
    assert_eq!(shared["predictions"].as_array().unwrap().len(), 24);
    assert!(shared["rmse"].as_f64().unwrap() < 0.1);

    spec.as_object_mut().unwrap().remove("evaluation");
    fs::write(&input, serde_json::to_vec(&spec).unwrap()).unwrap();
    invoke("fit", &input, &model).assert().success();
    let saved_model = fs::read(&model).unwrap();
    invoke("fit", &input, &model).assert().failure();
    assert_eq!(fs::read(&model).unwrap(), saved_model);
    spec.as_object_mut().unwrap().remove("settings");
    fs::write(&input, serde_json::to_vec(&spec).unwrap()).unwrap();
    invoke("transform", &input, &transformed)
        .arg("--model")
        .arg(&model)
        .assert()
        .success();
    let output: Value = serde_json::from_slice(&fs::read(&transformed).unwrap()).unwrap();
    assert_eq!(
        output["rows"].as_array().unwrap().len(),
        spec["rows"].as_array().unwrap().len()
    );
    assert_eq!(output["groups"].as_array().unwrap().len(), 24);
    assert!(output["rows"]
        .as_array()
        .unwrap()
        .iter()
        .all(|row| row["joint"]
            .as_array()
            .unwrap()
            .iter()
            .all(|x| x.as_f64().unwrap().is_finite())));

    spec["views"]["first"]["feature_names"][0] = "incompatible".into();
    fs::write(&input, serde_json::to_vec(&spec).unwrap()).unwrap();
    let rejected = directory.path().join("rejected.json");
    invoke("transform", &input, &rejected)
        .arg("--model")
        .arg(&model)
        .assert()
        .failure();
    assert!(!rejected.exists());

    // No partial artifact may be published when admission or optimizer support fails.
    let mut bad: Value =
        serde_json::from_str(include_str!("../../examples/joint-embedding.json")).unwrap();
    bad["limits"]["maximum_work_units"] = 1.into();
    fs::write(&input, serde_json::to_vec(&bad).unwrap()).unwrap();
    invoke("evaluate", &input, &rejected).assert().failure();
    assert!(!rejected.exists());
}
