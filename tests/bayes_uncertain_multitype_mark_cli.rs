#![cfg(feature = "cli")]

use std::fs;

use assert_cmd::Command;
use serde_json::Value;

#[test]
fn coherent_probability_fields_reach_spatial_interactions_and_preserve_outputs() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("probabilities.json");
    let output = directory.path().join("result.json");
    let mut spec: Value =
        serde_json::from_str(include_str!("../examples/uncertain-marks.json")).unwrap();
    fs::write(&input, serde_json::to_vec(&spec).unwrap()).unwrap();
    let invoke = || {
        let mut command = Command::cargo_bin("marklab").unwrap();
        command
            .args(["bayes", "fit-uncertain-multitype-mark", "--input"])
            .arg(&input)
            .arg("--out")
            .arg(&output);
        command
    };
    invoke().assert().success();
    let bytes = fs::read(&output).unwrap();
    let result: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(result["format"], "marklab.uncertain_mark_interactions");
    assert_eq!(result["fit_state"], "approximate_only");
    let workers = marklab::backend::python_backend_assets_root()
        .unwrap()
        .join("workers/python");
    let source_digests = [
        "marklab_scipy_uncertain_multitype_mark_worker.py",
        "marklab_worker_support/uncertain_marks.py",
        "marklab_worker_support/conditional_mark.py",
    ]
    .map(|name| marklab_bayes::sha256_hex(&fs::read(workers.join(name)).unwrap()));
    assert_eq!(
        result["backend"]["worker_sha256"],
        marklab_bayes::sha256_hex(source_digests.concat().as_bytes())
    );
    assert_eq!(result["point_count"], 12);
    assert_eq!(result["label_realizations"], 32);
    assert_eq!(result["undirected_edges"], 18);
    assert_eq!(result["classifier"]["calibration_status"], "unverified");
    for effect in result["pair_affinities"].as_array().unwrap() {
        let within = effect["within_spatial_variance"].as_f64().unwrap();
        let between = effect["between_label_variance"].as_f64().unwrap();
        assert!(within > 0.0 && between > 0.0);
        assert!((effect["total_variance"].as_f64().unwrap() - within - between).abs() < 1e-12);
        assert!(
            effect["interval_lower"].as_f64().unwrap() < effect["interval_upper"].as_f64().unwrap()
        );
    }
    invoke().assert().failure();
    assert_eq!(fs::read(&output).unwrap(), bytes);

    // An incomplete classifier field must not silently fall back to hard labels.
    spec["probability_draws"][0]["rows"]
        .as_array_mut()
        .unwrap()
        .pop();
    fs::write(&input, serde_json::to_vec(&spec).unwrap()).unwrap();
    let rejected = directory.path().join("rejected.json");
    Command::cargo_bin("marklab")
        .unwrap()
        .args(["bayes", "fit-uncertain-multitype-mark", "--input"])
        .arg(&input)
        .arg("--out")
        .arg(&rejected)
        .assert()
        .failure();
    assert!(!rejected.exists());
}
