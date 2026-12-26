#![cfg(feature = "cli")]

use std::path::Path;

use assert_cmd::Command;

use crate::support::{joint_location_embedding_fixture as fixture, project_cli::assert_replays};

#[test]
fn joint_location_embedding_fit_replays_without_two_more_backend_fits() {
    let directory = tempfile::tempdir().expect("tempdir");
    let location = directory.path().join("location.csv");
    let embedding = directory.path().join("embedding.csv");
    let project = directory.path().join("project");
    fixture::write_inputs(&location, &embedding);

    assert_replays(directory.path(), &project, |output| {
        project_command(&project, &location, &embedding, output)
    });
}

fn project_command(project: &Path, location: &Path, embedding: &Path, output: &Path) -> Command {
    let arguments = fixture::arguments(location, embedding, output);
    let mut project_command = Command::cargo_bin("marklab").expect("binary");
    project_command
        .arg("project")
        .arg("joint-replicated-location-embedding")
        .arg("--project")
        .arg(project)
        .args(arguments.into_iter().skip(2));
    project_command
}
