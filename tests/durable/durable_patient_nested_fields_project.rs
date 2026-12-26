#![cfg(feature = "cli")]

use std::{fs, path::Path};

use crate::support::{
    command::command,
    nested_field_rows::nested_field_rows,
    project_cli::{assert_rejected, assert_replays, stable_binary},
};

#[test]
fn patient_nested_fields_replay_without_a_second_inference_execution() {
    let root = tempfile::tempdir().expect("root");
    let binary = stable_binary(root.path());
    let input = root.path().join("fields.csv");
    fs::write(&input, nested_field_rows()).expect("input");
    let in_project = |evaluations: u32, project: &Path, output: &Path| {
        command(
            &binary,
            &format!("project {FIELDS} --maximum-permutation-endpoint-evaluations {evaluations}"),
            &[
                ("--project", project),
                ("--input", &input),
                ("--out", output),
            ],
        )
    };
    assert_rejected(
        root.path(),
        |project, output| in_project(255, project, output),
        "permutation endpoint evaluations 256 exceed maximum_permutation_endpoint_evaluations 255",
    );

    let direct = root.path().join("direct.json");
    command(
        &binary,
        &format!("cohort {FIELDS} --maximum-permutation-endpoint-evaluations 256"),
        &[("--input", &input), ("--out", &direct)],
    )
    .assert()
    .success();
    let project = root.path().join("project");
    let replayed = assert_replays(root.path(), &project, |output| {
        in_project(256, &project, output)
    });
    assert_eq!(fs::read(direct).expect("direct"), replayed);
}

const FIELDS: &str =
    "patient-nested-fields --group-a A --group-b B --permutations 31 --seed 73 --alpha 0.05 \
     --maximum-patients 4 --maximum-specimens 8 --maximum-endpoints 2 --memory-budget-mib 8";
