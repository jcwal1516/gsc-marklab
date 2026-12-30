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
    runtime_features::expected_runtime_features,
};

fn fixture(directory: &Path) -> (PathBuf, PathBuf) {
    let input = directory.join("embeddings.csv");
    let bins = directory.join("bins.csv");
    let mut csv =
        String::from("object_id,biological_unit,split,x_um,y_um,embedding_0,embedding_1\n");
    for (unit, split, second) in [
        ("training-unit", "train", [0.0, 0.0, 0.0, 0.0]),
        ("held-out-unit", "test", [0.0, 1000.0, -1000.0, 500.0]),
    ] {
        for index in 0..4 {
            writeln!(
                csv,
                "{unit}-{index},{unit},{split},{},0,{index},{}",
                [0, 1, 3, 6][index],
                second[index]
            )
            .expect("fixture row");
        }
    }
    fs::write(&input, csv).expect("embedding fixture");
    fs::write(
        &bins,
        "bin_id,lower_um,upper_um\nnear,0,2\nmid,2,4\nfar,4,7\n",
    )
    .expect("bin fixture");
    (input, bins)
}

const LIMITS: &str = "--maximum-points 8 --maximum-dimension 2 --maximum-pair-visits 18 \
    --memory-budget-mib 8";

#[test]
fn kernel_mark_correlation_is_bounded_then_replays_exact_direct_bytes() {
    let directory = tempfile::tempdir().expect("tempdir");
    let binary = stable_binary(directory.path());
    let (input, bins) = fixture(directory.path());
    let project_command =
        |limits: &str, project: &Path, input: &Path, bins: &Path, output: &Path| {
            command(
                &binary,
                &format!(
                    "project kernel-mark-correlation --kernel rbf \
                 --global-reference-tolerance 0.000000000001 {limits}"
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
            "visits 18",
            "visits 17",
            "18 kernel pair visits exceed maximum_pair_visits 17",
        ),
    ] {
        assert_rejected(
            directory.path(),
            |project, output| {
                let limits = LIMITS.replace(limit, exceeded);
                project_command(&limits, project, &input, &bins, output)
            },
            message,
        );
    }

    let large_input = directory.path().join("large-identities.csv");
    let mut large_csv =
        String::from("object_id,biological_unit,split,x_um,y_um,embedding_0,embedding_1\n");
    for index in 0..8 {
        let split = if index < 4 { "train" } else { "test" };
        writeln!(
            large_csv,
            "{}-{index},unit-{split},{split},{index},0,{index},0",
            "x".repeat(140_000)
        )
        .expect("large identity row");
    }
    assert!(large_csv.len() > 1024 * 1024);
    fs::write(&large_input, large_csv).expect("large source");
    assert_rejected(
        directory.path(),
        |project, output| {
            project_command(
                &LIMITS.replace("mib 8", "mib 1"),
                project,
                &large_input,
                &bins,
                output,
            )
        },
        "kernel source must be a regular file within 1048576 bytes",
    );

    let radial_input = directory.path().join("radial-memory.csv");
    let mut radial_csv =
        String::from("object_id,biological_unit,split,x_um,y_um,embedding_0,embedding_1\n");
    for index in 0..302 {
        let (unit, split) = if index < 300 {
            ("training-unit", "train")
        } else {
            ("held-out-unit", "test")
        };
        writeln!(
            radial_csv,
            "radial-{index},{unit},{split},{index},0,{index},{}",
            index % 17
        )
        .expect("radial memory row");
    }
    fs::write(&radial_input, radial_csv).expect("radial memory source");
    let radial_limits = "--maximum-points 302 --maximum-dimension 2 --maximum-pair-visits 89701 \
                         --memory-budget-mib 1";
    assert_rejected(
        directory.path(),
        |project, output| project_command(radial_limits, project, &radial_input, &bins, output),
        "kernel mark-correlation retained-memory estimate",
    );

    let invalid_input = directory.path().join("invalid-split.csv");
    let invalid_csv = fs::read_to_string(&input)
        .expect("fixture source")
        .replace("held-out-unit,test", "held-out-unit,holdout");
    fs::write(&invalid_input, invalid_csv).expect("invalid split source");
    assert_rejected(
        directory.path(),
        |project, output| project_command(LIMITS, project, &invalid_input, &bins, output),
        "kernel rows require unique exact identities, closed splits",
    );

    let invalid_bins = directory.path().join("invalid-bins.csv");
    fs::write(
        &invalid_bins,
        "bin_id,lower_um,upper_um\nnear,0,2\nmid,3,4\nfar,4,7\n",
    )
    .expect("invalid bins source");
    assert_rejected(
        directory.path(),
        |project, output| project_command(LIMITS, project, &input, &invalid_bins, output),
        "distance bins must be unique, contiguous, and increasing",
    );

    let direct = directory.path().join("direct.json");
    command(
        &binary,
        "bayes kernel-mark-correlation --kernel rbf \
         --global-reference-tolerance 0.000000000001 --maximum-pair-visits 18",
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
        b"marklab-kernel-mark-correlation-configuration-v1".as_slice(),
        b"rbf".as_slice(),
        0.000000000001_f64.to_bits().to_string().as_bytes(),
        b"8".as_slice(),
        b"2".as_slice(),
        b"18".as_slice(),
        b"8".as_slice(),
    ]);
    let identity = assert_native_execution(
        &project,
        &binary,
        "kernel-mark-correlation",
        "kernel_mark_correlation",
        &[&input, &bins],
        configuration,
    );
    assert_eq!(identity["scheduler_output_limit_bytes"], 128 * 1024 * 1024);
    let execution_policy = b"serial;training-only-kernel-fit;split-and-biological-unit-isolated-curves;physical-distance-bins;kernel=rbf;global_reference_tolerance_bits=4427486594234968593;maximum_points=8;maximum_dimension=2;maximum_pair_visits=18;memory_budget_mib=8";
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy).to_string()
    );
    assert_eq!(identity["runtime"]["features"], expected_runtime_features());
}
