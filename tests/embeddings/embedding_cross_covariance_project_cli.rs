#![cfg(feature = "cli")]

use std::{fs, path::Path};

use marklab_project::ContentDigest;

use crate::support::{
    command::command,
    project_cli::{assert_rejected, assert_replays, executions, stable_binary},
    runtime_features,
};

const POINTS: &str = "object_id,x_um,y_um,embedding_0,embedding_1,embedding_2\n\
a,0,0,0,0,1\n\
b,1,0,2,0,1\n\
c,3,0,2,2,4\n";
const BINS: &str = "bin_id,lower_um,upper_um\nnear,0,2\nfar,2,4\n";

const LIMITS: &str = "--maximum-points 3 --maximum-dimension 3 --maximum-pair-visits 3 \
    --maximum-matrix-elements 27 --memory-budget-mib 16";

#[test]
fn embedding_cross_covariance_is_bounded_then_replays_the_direct_typed_result() {
    let directory = tempfile::tempdir().expect("tempdir");
    let binary = stable_binary(directory.path());
    let points = directory.path().join("points.csv");
    let bins = directory.path().join("bins.csv");
    fs::write(&points, POINTS).expect("points");
    fs::write(&bins, BINS).expect("bins");
    let project_command = |limits: &str, project: &Path, output: &Path| {
        command(
            &binary,
            &format!("project embedding-cross-covariance-by-distance {limits}"),
            &[
                ("--project", project),
                ("--input", &points),
                ("--bins", &bins),
                ("--out", output),
            ],
        )
    };

    for (limit, exceeded, message) in [
        (
            "points 3",
            "points 2",
            "point count exceeds maximum_points 2",
        ),
        (
            "dimension 3",
            "dimension 2",
            "embedding dimension exceeds maximum_dimension 2",
        ),
        (
            "elements 27",
            "elements 26",
            "27 pair-matrix element operations exceed maximum_matrix_elements 26",
        ),
    ] {
        assert_rejected(
            directory.path(),
            |project, output| project_command(&LIMITS.replace(limit, exceeded), project, output),
            message,
        );
    }

    let direct = directory.path().join("direct.json");
    command(
        &binary,
        "bayes embedding-cross-covariance-by-distance --maximum-pair-visits 3 \
         --maximum-matrix-elements 27",
        &[("--input", &points), ("--bins", &bins), ("--out", &direct)],
    )
    .assert()
    .success();

    let project = directory.path().join("project");
    let bytes = assert_replays(directory.path(), &project, |output| {
        project_command(LIMITS, &project, output)
    });
    assert_eq!(bytes, fs::read(&direct).expect("direct result"));

    let configuration = ContentDigest::from_framed([
        b"marklab-embedding-cross-covariance-configuration-v1".as_slice(),
        b"3".as_slice(),
        b"3".as_slice(),
        b"3".as_slice(),
        b"27".as_slice(),
        b"16".as_slice(),
    ]);
    let records = executions(&project);
    assert_eq!(records.len(), 1, "a replay must not append an execution");
    let identity = &records[0]["identity"];
    assert_eq!(identity["node"]["id"], "embedding-cross-covariance");
    assert_eq!(
        identity["result_schema"]["id"],
        "marklab.embedding_cross_covariance"
    );
    assert_eq!(identity["result_schema"]["version"], 1);
    assert_eq!(identity["inputs"].as_array().unwrap().len(), 2);
    for (index, path) in [&points, &bins].into_iter().enumerate() {
        let bytes = fs::read(path).expect("source");
        assert_eq!(
            identity["inputs"][index]["digest"],
            ContentDigest::from_bytes(&bytes).to_string()
        );
        assert_eq!(identity["inputs"][index]["byte_len"], bytes.len() as u64);
    }
    assert_eq!(identity["configuration_digest"], configuration.to_string());
    assert_eq!(identity["scheduler_output_limit_bytes"], 128 * 1024 * 1024);
    let execution_policy = b"serial;complete-vector-cross-covariance;physical-distance-bins;undirected-symmetrization;compensated-sums;maximum_points=3;maximum_dimension=3;maximum_pair_visits=3;maximum_matrix_elements=27;memory_budget_mib=16";
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy).to_string()
    );
    assert_eq!(
        identity["runtime"]["features"],
        runtime_features::expected_runtime_features()
    );
    assert_eq!(identity["runtime"]["backend"], "native");
    let executable = fs::read(&binary).expect("stable executable");
    assert_eq!(
        identity["runtime"]["executable"]["digest"],
        ContentDigest::from_bytes(&executable).to_string()
    );
    assert_eq!(
        identity["runtime"]["executable"]["byte_len"],
        executable.len() as u64
    );
}
