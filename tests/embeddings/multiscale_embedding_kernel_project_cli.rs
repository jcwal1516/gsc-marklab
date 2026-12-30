#![cfg(feature = "cli")]

use std::{
    fs,
    path::{Path, PathBuf},
};

use marklab_project::ContentDigest;

use crate::support::{
    command::command,
    project_cli::{assert_native_execution, assert_rejected, assert_replays, stable_binary},
    runtime_features,
};

fn fixture(directory: &Path) -> (PathBuf, PathBuf) {
    let input = directory.join("summaries.csv");
    let weights = directory.join("weights.csv");
    fs::write(
        &input,
        "sample_id,scale_um,embedding_0,embedding_1\na,10,1,0\na,20,0,2\nb,10,3,0\nb,20,0,1\n",
    )
    .expect("summary fixture");
    // The library accepts this positive sum within its 1e-12 tolerance.
    fs::write(&weights, "scale_um,weight\n10,1\n20,1e-13\n").expect("weight fixture");
    (input, weights)
}

const LIMITS: &str = "--maximum-summaries 4 --maximum-dimension 2 \
    --maximum-component-scale-visits 4 --memory-budget-mib 8";

#[test]
fn multiscale_kernel_is_bounded_then_replays_exact_direct_bytes() {
    let directory = tempfile::tempdir().expect("tempdir");
    let binary = stable_binary(directory.path());
    let (input, weights) = fixture(directory.path());
    let project_command = |limits: &str, project: &Path, weights: &Path, output: &Path| {
        command(
            &binary,
            &format!(
                "project multiscale-embedding-kernel --sample-a a --sample-b b \
                 --base-kernel linear {limits}"
            ),
            &[
                ("--project", project),
                ("--input", &input),
                ("--weights", weights),
                ("--out", output),
            ],
        )
    };

    for (limit, exceeded, message) in [
        (
            "summaries 4",
            "summaries 3",
            "multiscale summary count exceeds maximum_summaries 3",
        ),
        (
            "dimension 2",
            "dimension 1",
            "multiscale embedding dimension exceeds maximum_dimension 1",
        ),
        (
            "visits 4",
            "visits 3",
            "component-scale work exceeds its bound",
        ),
    ] {
        assert_rejected(
            directory.path(),
            |project, output| {
                project_command(&LIMITS.replace(limit, exceeded), project, &weights, output)
            },
            message,
        );
    }

    let invalid_weights = directory.path().join("invalid-weights.csv");
    fs::write(&invalid_weights, "scale_um,weight\n10,0.25\n20,0.50\n").expect("invalid weights");
    assert_rejected(
        directory.path(),
        |project, output| project_command(LIMITS, project, &invalid_weights, output),
        "scale weights must sum to one",
    );

    let direct = directory.path().join("direct.json");
    command(
        &binary,
        "bayes multiscale-embedding-kernel --sample-a a --sample-b b --base-kernel linear \
         --maximum-component-scale-visits 4",
        &[
            ("--input", &input),
            ("--weights", &weights),
            ("--out", &direct),
        ],
    )
    .assert()
    .success();

    let project = directory.path().join("project");
    let bytes = assert_replays(directory.path(), &project, |output| {
        project_command(LIMITS, &project, &weights, output)
    });
    assert_eq!(bytes, fs::read(&direct).expect("direct result"));

    let configuration = ContentDigest::from_framed([
        b"marklab-multiscale-embedding-kernel-configuration-v1".as_slice(),
        b"a".as_slice(),
        b"b".as_slice(),
        b"linear".as_slice(),
        b"none".as_slice(),
        b"4".as_slice(),
        b"2".as_slice(),
        b"4".as_slice(),
        b"8".as_slice(),
    ]);
    let identity = assert_native_execution(
        &project,
        &binary,
        "multiscale-embedding-kernel",
        "multiscale_embedding_kernel",
        &[&input, &weights],
        configuration,
    );
    assert_eq!(identity["scheduler_output_limit_bytes"], 128 * 1024 * 1024);
    let execution_policy = b"serial;caller-prespecified-positive-sum-one-scales;drop-one-scale-sensitivity;base_kernel=linear;kernel_scale_bits=none;sample_a=a;sample_b=b;maximum_summaries=4;maximum_dimension=2;maximum_component_scale_visits=4;memory_budget_mib=8";
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy).to_string()
    );
    assert_eq!(
        identity["runtime"]["features"],
        runtime_features::expected_runtime_features()
    );
}
