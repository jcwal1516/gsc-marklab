use std::{
    fs,
    path::{Path, PathBuf},
};

use assert_cmd::Command;
use marklab_project::ContentDigest;
use marklab_workflow::{NodeId, NodeSpec};
use predicates::str::contains;
use serde_json::Value;

use super::command::{command, MARKLAB};

/// Copy the binary so that a concurrent rebuild cannot change the digest a project records.
pub fn stable_binary(directory: &Path) -> PathBuf {
    let binary = directory.join("marklab");
    fs::copy(MARKLAB, &binary).expect("stable executable");
    binary
}

/// Run a project command in two processes, given the output path of each. The first must miss the
/// cache. The second must hit it with backends disabled, write the same bytes and record no second
/// execution. Returns those bytes.
#[track_caller]
pub fn assert_replays(
    directory: &Path,
    project: &Path,
    command: impl Fn(&Path) -> Command,
) -> Vec<u8> {
    let first = directory.join("first.json");
    let replay = directory.join("replay.json");
    command(&first)
        .assert()
        .success()
        .stderr(contains("cache_status=miss"));
    command(&replay)
        .env("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION", "1")
        .assert()
        .success()
        .stderr(contains("cache_status=hit"));
    let bytes = fs::read(first).expect("project result");
    assert_eq!(bytes, fs::read(replay).expect("replayed result"));
    assert_eq!(executions(project).len(), 1, "a replay must not execute");
    bytes
}

/// `assert_replays` for `marklab project <line>` on one cell table and one mask.
#[track_caller]
pub fn assert_cells_replay(line: &str, cells: &str, mask: &str) -> Vec<u8> {
    let directory = tempfile::tempdir().expect("tempdir");
    let project = directory.path().join("project");
    let cells_path = directory.path().join("cells.csv");
    let mask_path = directory.path().join("window.geojson");
    fs::write(&cells_path, cells).expect("cells");
    fs::write(&mask_path, mask).expect("mask");
    assert_replays(directory.path(), &project, |output| {
        command(
            MARKLAB,
            &format!("project {line}"),
            &[
                ("--project", &project),
                ("--cells", &cells_path),
                ("--mask", &mask_path),
                ("--out", output),
            ],
        )
    })
}

/// A project command, given its project and output paths, must fail with `message` before it creates
/// either.
#[track_caller]
pub fn assert_rejected(
    directory: &Path,
    command: impl FnOnce(&Path, &Path) -> Command,
    message: &str,
) {
    let project = directory.join("rejected-project");
    let output = directory.join("rejected.json");
    command(&project, &output)
        .assert()
        .failure()
        .stderr(contains(message));
    assert!(!project.exists(), "project created despite: {message}");
    assert!(!output.exists(), "result published despite: {message}");
}

/// The direct command, given its output path, must fail with `message`, and the project command must
/// report exactly the same error before it creates its project or its result.
#[track_caller]
pub fn assert_same_rejection(
    directory: &Path,
    direct: impl FnOnce(&Path) -> Command,
    project_command: impl FnOnce(&Path, &Path) -> Command,
    message: &str,
) {
    let direct_error = direct(&directory.join("rejected-direct.json"))
        .assert()
        .failure()
        .stderr(contains(message))
        .get_output()
        .stderr
        .clone();
    let project = directory.join("rejected-project");
    let output = directory.join("rejected.json");
    let project_error = project_command(&project, &output)
        .assert()
        .failure()
        .get_output()
        .stderr
        .clone();
    assert_eq!(
        String::from_utf8_lossy(&project_error),
        String::from_utf8_lossy(&direct_error)
    );
    assert!(!project.exists(), "project created despite: {message}");
    assert!(!output.exists(), "result published despite: {message}");
}

/// The records in the project's execution ledger.
pub fn executions(project: &Path) -> Vec<Value> {
    fs::read_to_string(project.join("executions.jsonl"))
        .expect("ledger")
        .lines()
        .map(|record| serde_json::from_str(record).expect("ledger JSON"))
        .collect()
}

/// Check the project's only execution against the native node that must have run, and return its
/// identity. The result schema is `marklab.<algorithm>` version 1.
#[track_caller]
pub fn assert_native_execution(
    project: &Path,
    binary: &Path,
    node: &str,
    algorithm: &str,
    inputs: &[&Path],
    configuration: ContentDigest,
) -> Value {
    let mut records = executions(project);
    assert_eq!(records.len(), 1, "a replay must not append an execution");
    let identity = records[0]["identity"].take();
    let spec = NodeSpec::new(
        NodeId::new(node).expect("node ID"),
        algorithm,
        1,
        Vec::new(),
    )
    .expect("node spec");
    assert_eq!(identity["node"]["id"], node);
    assert_eq!(identity["node"]["spec_digest"], spec.digest().to_string());
    let schema = &identity["result_schema"];
    assert_eq!(schema["id"], format!("marklab.{algorithm}"));
    assert_eq!(schema["version"], 1);
    let recorded = identity["inputs"].as_array().expect("inputs");
    assert_eq!(recorded.len(), inputs.len());
    for (recorded, path) in recorded.iter().zip(inputs) {
        assert_file(recorded, path);
    }
    assert_eq!(identity["configuration_digest"], configuration.to_string());
    assert_eq!(identity["runtime"]["backend"], "native");
    assert_file(&identity["runtime"]["executable"], binary);
    identity
}

#[track_caller]
fn assert_file(recorded: &Value, path: &Path) {
    let bytes = fs::read(path).expect("recorded file");
    assert_eq!(
        recorded["digest"],
        ContentDigest::from_bytes(&bytes).to_string(),
        "{}",
        path.display()
    );
    assert_eq!(recorded["byte_len"], bytes.len() as u64);
}
