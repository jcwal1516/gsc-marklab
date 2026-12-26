#![cfg(feature = "cli")]

use std::{fmt::Write as _, fs, path::Path};

use assert_cmd::Command;
use marklab_project::ContentDigest;
use marklab_workflow::{NodeId, NodeSpec};

use crate::support::{
    command::command,
    project_cli::{assert_rejected, assert_replays, executions, stable_binary},
};

fn fixture(path: &Path) {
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
        .expect("fixture row");
    }
    fs::write(path, csv).expect("fixture");
}

const REQUEST: &str = "--outer-folds 4 --inner-folds 3 --ridge-alphas 0,0.01,0.1,1,10 \
    --seed 1409 --timeout-seconds 120";

fn worker_command(binary: &Path, line: &str, files: &[(&str, &Path)]) -> Command {
    let mut command = command(binary, line, files);
    command.env("MARKLAB_RUNTIME_ROOT", env!("CARGO_MANIFEST_DIR"));
    command
}

#[test]
fn complementarity_is_admitted_then_replays_without_a_second_scipy_process() {
    let directory = tempfile::tempdir().expect("tempdir");
    let binary = stable_binary(directory.path());
    let input = directory.path().join("patients.csv");
    fixture(&input);
    let project_command = |permutations: &str, project: &Path, input: &Path, output: &Path| {
        worker_command(
            &binary,
            &format!(
                "project test-cell-patch-complementarity {REQUEST} \
                 --permutations {permutations} --memory-budget-mib 8"
            ),
            &[
                ("--project", project),
                ("--input", input),
                ("--out", output),
            ],
        )
    };

    assert_rejected(
        directory.path(),
        |project, output| project_command("0", project, &input, output),
        "complementarity permutations exceed the paired-patient resource bound",
    );

    let invalid_project = directory.path().join("invalid-project");
    let invalid_output = directory.path().join("invalid.json");
    let short = directory.path().join("short.csv");
    let rows = fs::read_to_string(&input).expect("fixture rows");
    fs::write(
        &short,
        rows.lines().take(24).collect::<Vec<_>>().join("\n") + "\n",
    )
    .expect("23-patient fixture");
    let rejected = project_command("99", &invalid_project, &short, &invalid_output)
        .assert()
        .failure()
        .get_output()
        .stderr
        .clone();
    let rejected = String::from_utf8_lossy(&rejected);
    assert!(
        rejected.contains("complementarity dimensions, folds, alpha grid, or timeout are invalid")
            && !rejected.contains("invalid Bayesian specification"),
        "{rejected}"
    );
    assert!(
        !invalid_project.exists(),
        "request validation precedes project creation"
    );

    let direct = directory.path().join("direct.json");
    worker_command(
        &binary,
        &format!("bayes test-cell-patch-complementarity {REQUEST} --permutations 99"),
        &[("--input", &input), ("--out", &direct)],
    )
    .assert()
    .success();

    let project = directory.path().join("project");
    let direct_bytes = assert_replays(directory.path(), &project, |output| {
        project_command("99", &project, &input, output)
    });
    assert_eq!(direct_bytes, fs::read(&direct).expect("direct result"));
    let result: serde_json::Value = serde_json::from_slice(&direct_bytes).expect("result JSON");
    assert_eq!(result["backend"]["name"], "scipy");
    assert_eq!(result["backend"]["version"], "1.18.1");
    assert_eq!(result["backend"]["python_version"], "3.12");
    assert_eq!(result["patient_count"], 24);
    assert_eq!(result["models"].as_array().expect("models").len(), 6);

    let records = executions(&project);
    assert_eq!(records.len(), 1, "a replay must not append an execution");
    let identity = &records[0]["identity"];
    assert_eq!(identity["node"]["id"], "scipy-cell-patch-complementarity");
    let node = NodeSpec::new(
        NodeId::new("scipy-cell-patch-complementarity").expect("node ID"),
        "scipy_cell_patch_complementarity",
        1,
        Vec::new(),
    )
    .expect("node spec");
    assert_eq!(identity["node"]["spec_digest"], node.digest().to_string());
    assert_eq!(
        identity["result_schema"]["id"],
        "marklab.cell_patch_complementarity"
    );
    assert_eq!(identity["result_schema"]["version"], 1);
    assert_eq!(identity["inputs"].as_array().expect("inputs").len(), 4);
    assert_eq!(
        identity["inputs"][3]["kind"],
        "application/vnd.marklab.python-worker-support+source;version=1"
    );
    let repository = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lock = repository.join("workers/python/uv.lock");
    let worker =
        repository.join("workers/python/marklab_scipy_cell_patch_complementarity_worker.py");
    for (index, path) in [input.as_path(), lock.as_path(), worker.as_path()]
        .into_iter()
        .enumerate()
    {
        let bytes = fs::read(path).expect("source");
        assert_eq!(
            identity["inputs"][index]["digest"],
            ContentDigest::from_bytes(&bytes).to_string()
        );
        assert_eq!(identity["inputs"][index]["byte_len"], bytes.len() as u64);
    }
    let request_sha256 = result["request_sha256"].as_str().expect("request digest");
    let configuration_digest = ContentDigest::from_framed([
        b"marklab-cell-patch-complementarity-configuration-v1".as_slice(),
        request_sha256.as_bytes(),
        b"99".as_slice(),
        b"1409".as_slice(),
        b"8".as_slice(),
    ]);
    assert_eq!(
        identity["configuration_digest"],
        configuration_digest.to_string()
    );
    assert_eq!(identity["runtime"]["backend"], "native");
    let executable = fs::read(&binary).expect("executable");
    assert_eq!(
        identity["runtime"]["executable"]["digest"],
        ContentDigest::from_bytes(&executable).to_string()
    );
}
