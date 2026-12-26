#![cfg(feature = "cli")]

use crate::support::{adaptive_window_spde_fixture as fixture, project_cli::assert_replays};

#[test]
fn adaptive_window_spde_replays_without_a_second_backend_execution() {
    let root = tempfile::tempdir().expect("root");
    fixture::write_input(root.path());
    let project = root.path().join("project");
    assert_replays(root.path(), &project, |output| {
        fixture::project_command(root.path(), &project, output)
    });
}
