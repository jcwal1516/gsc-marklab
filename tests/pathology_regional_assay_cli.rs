#![cfg(feature = "cli")]

use std::fs;

use assert_cmd::Command;
use serde_json::Value;

#[test]
fn regional_fingerprint_example_runs_through_the_pathology_command() {
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("result.json");
    Command::cargo_bin("marklab")
        .unwrap()
        .args([
            "pathology",
            "regional-assay",
            "--recipe",
            "examples/regional-assay.json",
            "--out",
        ])
        .arg(&output)
        .assert()
        .success();
    let result: Value = serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
    assert_eq!(result["format"], "marklab.regional_assay");
    assert_eq!(result["n_evaluated_patients"], 5);
    assert_eq!(result["n_evaluated_regions"], 20);
    assert_eq!(result["within"]["full_concordance"]["estimate"], 1.0);
    assert_eq!(result["within"]["baseline_concordance"]["estimate"], 0.5);
    assert_eq!(result["predictions"][0]["observed"]["denominator"], 10);
}
