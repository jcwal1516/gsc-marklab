#![cfg(feature = "cli")]

use crate::support::{
    adaptive_window_spde_fixture as fixture,
    command::{command, MARKLAB},
    project_cli::{assert_replays, assert_same_rejection},
};

#[test]
fn adaptive_window_spde_replays_without_a_second_backend_execution() {
    let root = tempfile::tempdir().expect("root");
    fixture::write_input(root.path());
    let project = root.path().join("project");
    assert_replays(root.path(), &project, |output| {
        fixture::project_command(root.path(), &project, output)
    });
}

#[test]
fn project_errors_match_the_direct_commands() {
    let root = tempfile::tempdir().expect("root");
    let input = root.path().join("incomplete.json");
    std::fs::write(&input, r#"{"timeout_seconds": 60}"#).expect("input");
    for name in ["adaptive-window-spde", "nonstationary-adaptive-window-spde"] {
        assert_same_rejection(
            root.path(),
            |out| {
                command(
                    MARKLAB,
                    &format!("bayes {name}"),
                    &[("--input", &input), ("--out", out)],
                )
            },
            |project, out| {
                command(
                    MARKLAB,
                    &format!("project {name}"),
                    &[("--project", project), ("--input", &input), ("--out", out)],
                )
            },
            "advanced Bayesian input schema mismatch",
        );
    }
}
