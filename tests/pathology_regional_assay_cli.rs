#![cfg(feature = "cli")]

use std::fs;

use assert_cmd::Command;
use serde_json::Value;

fn regional_assay_command(output: &std::path::Path) -> Command {
    let mut command = Command::cargo_bin("marklab").unwrap();
    command
        .args([
            "pathology",
            "regional-assay",
            "--recipe",
            "examples/regional-assay.json",
            "--out",
        ])
        .arg(output);
    command
}

fn is_sha256(value: &Value) -> bool {
    value.as_str().is_some_and(|digest| {
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    })
}

#[test]
fn regional_fingerprint_example_runs_through_the_pathology_command() {
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("result.json");
    regional_assay_command(&output).assert().success();
    let result: Value = serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
    assert_eq!(result["format"], "marklab.regional_assay");
    assert_eq!(result["n_evaluated_patients"], 5);
    assert_eq!(result["n_evaluated_regions"], 20);
    assert_eq!(result["within"]["full_concordance"]["estimate"], 1.0);
    assert_eq!(result["within"]["baseline_concordance"]["estimate"], 0.5);
    assert_eq!(result["predictions"][0]["observed"]["denominator"], 10);

    // The strict worker accepted this backend block only after recomputing both digests.
    let backend = &result["backend"];
    assert_eq!(backend["name"], "scipy");
    assert_eq!(backend["version"], result["runtime"]["scipy"]);
    assert_eq!(backend["python_version"], "3.12");
    let lock =
        fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("workers/python/uv.lock"))
            .unwrap();
    assert_eq!(
        backend["environment_lock_sha256"],
        marklab_bayes::sha256_hex(&lock)
    );
    assert!(is_sha256(&backend["worker_sha256"]), "{backend}");
    assert!(is_sha256(&result["request_sha256"]), "{result}");
}

#[cfg(unix)]
#[test]
fn worker_failure_names_the_backend_the_command_runs() {
    use predicates::prelude::*;
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().unwrap();
    let interpreter = directory.path().join("python");
    fs::write(
        &interpreter,
        "#!/bin/sh\necho 'fake interpreter failure' >&2\nexit 3\n",
    )
    .unwrap();
    fs::set_permissions(&interpreter, fs::Permissions::from_mode(0o755)).unwrap();
    let output = directory.path().join("result.json");
    regional_assay_command(&output)
        .env("MARKLAB_PYTHON", &interpreter)
        .assert()
        .failure()
        .stderr(predicate::str::contains("SciPy/Shapely worker exited with"))
        .stderr(predicate::str::contains("fake interpreter failure"))
        .stderr(predicate::str::contains("GUDHI").not());
    assert!(!output.exists());
}
