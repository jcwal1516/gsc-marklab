use std::{
    fs,
    path::{Path, PathBuf},
};

use assert_cmd::Command;
use predicates::str::contains;
use serde_json::Value;
use tempfile::TempDir;

use super::{
    command::{command, MARKLAB},
    project_cli,
};

pub struct InputFiles {
    directory: TempDir,
    files: Vec<(&'static str, PathBuf)>,
}

impl InputFiles {
    pub fn new(inputs: &[(&'static str, &str)]) -> Self {
        let mut files = Self {
            directory: tempfile::tempdir().expect("tempdir"),
            files: Vec::new(),
        };
        for (flag, contents) in inputs {
            files.write(flag, contents);
        }
        files
    }

    pub fn write(&mut self, flag: &'static str, contents: impl AsRef<[u8]>) {
        let path = self.directory.path().join(flag.trim_start_matches('-'));
        fs::write(&path, contents).expect("input");
        if self.files.iter().all(|(known, _)| *known != flag) {
            self.files.push((flag, path));
        }
    }

    #[track_caller]
    pub fn run(&self, line: &str) -> Value {
        serde_json::from_slice(&self.run_bytes(line)).expect("JSON result")
    }

    #[track_caller]
    pub fn run_bytes(&self, line: &str) -> Vec<u8> {
        let directory = tempfile::tempdir_in(&self.directory).expect("tempdir");
        let output = directory.path().join("output.json");
        self.command(line, None, &output).assert().success();
        fs::read(output).expect("result")
    }

    #[track_caller]
    pub fn assert_rejected(&self, line: &str, message: &str) {
        let output = self.directory.path().join("rejected.json");
        self.command(line, None, &output)
            .env("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION", "1")
            .assert()
            .failure()
            .stderr(contains(message));
        assert!(!output.exists(), "result published despite: {message}");
    }

    pub fn project_command(&self, line: &str, output: &Path) -> Command {
        self.command(&format!("project {line}"), Some(&self.project()), output)
    }

    #[track_caller]
    pub fn assert_project_rejected(&self, line: &str) {
        let output = self.directory.path().join("rejected.json");
        self.project_command(line, &output).assert().failure();
        assert!(!self.project().exists());
        assert!(!output.exists());
    }

    pub fn project(&self) -> PathBuf {
        self.directory.path().join("project")
    }

    #[track_caller]
    pub fn assert_replays(&self, line: &str) -> Value {
        serde_json::from_slice(&self.replay_bytes(line)).expect("JSON result")
    }

    #[track_caller]
    pub fn replay_bytes(&self, line: &str) -> Vec<u8> {
        project_cli::assert_replays(self.directory.path(), &self.project(), |output| {
            self.project_command(line, output)
        })
    }

    /// Call after `assert_replays`, with a request that differs from the replayed one.
    #[track_caller]
    pub fn assert_needs_backend(&self, line: &str) {
        self.project_command(line, &self.directory.path().join("changed.json"))
            .env("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION", "1")
            .assert()
            .failure()
            .stderr(contains("external backend execution is disabled"));
        assert_eq!(project_cli::executions(&self.project()).len(), 1);
    }

    /// Call after `assert_replays`, with a request that differs from the replayed one. Only for native
    /// workflows: backends are disabled.
    #[track_caller]
    pub fn assert_executes_again(&self, line: &str) {
        self.project_command(line, &self.directory.path().join("changed.json"))
            .env("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION", "1")
            .assert()
            .success()
            .stderr(contains("cache_status=miss"));
        assert_eq!(project_cli::executions(&self.project()).len(), 2);
    }

    #[track_caller]
    pub fn assert_execution(&self, node: &str, result_schema: &str) -> Value {
        let mut records = project_cli::executions(&self.project());
        assert_eq!(records.len(), 1);
        let identity = records[0]["identity"].take();
        assert_eq!(identity["node"]["id"], node);
        assert_eq!(identity["result_schema"]["id"], result_schema);
        identity
    }

    fn command(&self, line: &str, project: Option<&Path>, output: &Path) -> Command {
        let mut files: Vec<(&str, &Path)> = Vec::new();
        files.extend(project.map(|project| ("--project", project)));
        files.extend(
            self.files
                .iter()
                .map(|(flag, path)| (*flag, path.as_path())),
        );
        files.push(("--out", output));
        command(MARKLAB, line, &files)
    }
}
