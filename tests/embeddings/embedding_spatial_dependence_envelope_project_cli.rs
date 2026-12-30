#![cfg(feature = "cli")]

use std::{
    fmt::Write as _,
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
    let input = directory.join("embeddings.csv");
    let bins = directory.join("bins.csv");
    fs::write(
        &input,
        "object_id,permutation_stratum,x_um,y_um,embedding_0,embedding_1\n\
a0,s1,0,0,0,0\n\
a1,s1,1,0,0.1,0.1\n\
a2,s1,3,0,3,3\n\
a3,s1,6,0,3.1,3.1\n\
b0,s2,10,0,0,0\n\
b1,s2,11,0,0.1,0.1\n\
b2,s2,13,0,3,3\n\
b3,s2,16,0,3.1,3.1\n",
    )
    .expect("embedding fixture");
    fs::write(
        &bins,
        "bin_id,lower_um,upper_um\nnear,0,2\nmid,2,5\nfar,5,17\n",
    )
    .expect("bin fixture");
    (input, bins)
}

const LIMITS: &str = "--permutations 20 --maximum-points 8 --maximum-dimension 2 \
    --maximum-pair-visits 252 --memory-budget-mib 8";

#[test]
fn embedding_spatial_envelope_is_bounded_then_replays_exact_direct_bytes() {
    let directory = tempfile::tempdir().expect("tempdir");
    let binary = stable_binary(directory.path());
    let (input, bins) = fixture(directory.path());
    let project_command =
        |limits: &str, project: &Path, input: &Path, bins: &Path, output: &Path| {
            command(
                &binary,
                &format!(
                    "project embedding-spatial-dependence-envelope --curve vector_semivariogram \
                     --alpha 0.05 --seed 991 {limits}"
                ),
                &[
                    ("--project", project),
                    ("--input", input),
                    ("--bins", bins),
                    ("--out", output),
                ],
            )
        };

    for (limit, exceeded, message) in [
        (
            "points 8",
            "points 7",
            "point count exceeds maximum_points 7",
        ),
        (
            "dimension 2",
            "dimension 1",
            "embedding dimension exceeds maximum_dimension 1",
        ),
        (
            "visits 252",
            "visits 251",
            "252 observed/permuted pair visits exceed maximum_pair_visits 251",
        ),
    ] {
        assert_rejected(
            directory.path(),
            |project, output| {
                project_command(
                    &LIMITS.replace(limit, exceeded),
                    project,
                    &input,
                    &bins,
                    output,
                )
            },
            message,
        );
    }

    let memory_bins = directory.path().join("many-bins.csv");
    let mut bin_csv = String::from("bin_id,lower_um,upper_um\n");
    for index in 0..256 {
        writeln!(bin_csv, "bin-{index},{index},{}", index + 1).expect("memory bin");
    }
    fs::write(&memory_bins, bin_csv).expect("memory bins");
    assert_rejected(
        directory.path(),
        |project, output| {
            project_command(
                "--permutations 10000 --maximum-points 8 --maximum-dimension 2 \
                 --maximum-pair-visits 120012 --memory-budget-mib 1",
                project,
                &input,
                &memory_bins,
                output,
            )
        },
        "embedding envelope retained-memory estimate",
    );

    let invalid_input = directory.path().join("invalid-stratum.csv");
    fs::write(
        &invalid_input,
        fs::read_to_string(&input)
            .expect("fixture source")
            .replace("b0,s2", "b0, s2"),
    )
    .expect("invalid source");
    assert_rejected(
        directory.path(),
        |project, output| project_command(LIMITS, project, &invalid_input, &bins, output),
        "envelope permutation_stratum must be a nonempty identifier of at most 255 bytes \
         without surrounding whitespace or control characters",
    );

    let invalid_bins = directory.path().join("invalid-bins.csv");
    fs::write(
        &invalid_bins,
        "bin_id,lower_um,upper_um\nnear,0,2\nmid,3,5\nfar,5,17\n",
    )
    .expect("invalid bins");
    assert_rejected(
        directory.path(),
        |project, output| project_command(LIMITS, project, &input, &invalid_bins, output),
        "distance bins must be unique, contiguous, and increasing",
    );

    let direct = directory.path().join("direct.json");
    command(
        &binary,
        "bayes embedding-spatial-dependence-envelope --curve vector_semivariogram \
         --permutations 20 --alpha 0.05 --seed 991 --maximum-pair-visits 252",
        &[("--input", &input), ("--bins", &bins), ("--out", &direct)],
    )
    .assert()
    .success();

    let project = directory.path().join("project");
    let bytes = assert_replays(directory.path(), &project, |output| {
        project_command(LIMITS, &project, &input, &bins, output)
    });
    assert_eq!(bytes, fs::read(&direct).expect("direct result"));

    let configuration = ContentDigest::from_framed([
        b"marklab-embedding-spatial-envelope-configuration-v1".as_slice(),
        b"vector_semivariogram".as_slice(),
        0.05_f64.to_bits().to_string().as_bytes(),
        b"20".as_slice(),
        b"991".as_slice(),
        b"8".as_slice(),
        b"2".as_slice(),
        b"252".as_slice(),
        b"8".as_slice(),
    ]);
    let identity = assert_native_execution(
        &project,
        &binary,
        "embedding-spatial-dependence-envelope",
        "embedding_spatial_dependence_envelope",
        &[&input, &bins],
        configuration,
    );
    assert_eq!(identity["scheduler_output_limit_bytes"], 128 * 1024 * 1024);
    let execution_policy = b"serial;complete-vector-within-stratum-random-labeling;physical-distance-bins;canonical-erl;curve=vector_semivariogram;permutations=20;alpha_bits=4587366580439587226;seed=991;maximum_points=8;maximum_dimension=2;maximum_pair_visits=252;memory_budget_mib=8";
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy).to_string()
    );
    assert_eq!(
        identity["runtime"]["features"],
        runtime_features::expected_runtime_features()
    );
}
