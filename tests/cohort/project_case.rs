use std::{
    fs,
    path::{Path, PathBuf},
};

use assert_cmd::Command;
use marklab_project::ContentDigest;
use serde_json::Value;
use tempfile::TempDir;

use crate::support::{command::command, project_cli};

/// One cohort analysis, run on a table by `marklab cohort <name>` and by the bounded
/// `marklab project cohort-<name>`, which must give the same results and errors.
pub(crate) struct ProjectCase {
    directory: TempDir,
    binary: PathBuf,
    input: PathBuf,
    name: &'static str,
    analysis: &'static str,
    limits: &'static str,
}

impl ProjectCase {
    /// `limits` must be exactly what `table` needs.
    pub(crate) fn new(
        name: &'static str,
        analysis: &'static str,
        limits: &'static str,
        table: &str,
    ) -> Self {
        let directory = tempfile::tempdir().expect("tempdir");
        let input = directory.path().join("input.csv");
        fs::write(&input, table).expect("input");
        Self {
            binary: project_cli::stable_binary(directory.path()),
            directory,
            input,
            name,
            analysis,
            limits,
        }
    }

    fn direct_command(&self, input: &Path, output: &Path) -> Command {
        command(
            &self.binary,
            &format!("cohort {} {}", self.name, self.analysis),
            &[("--input", input), ("--out", output)],
        )
    }

    fn project_command(
        &self,
        limits: &str,
        project: &Path,
        input: &Path,
        output: &Path,
    ) -> Command {
        command(
            &self.binary,
            &format!("project cohort-{} {} {limits}", self.name, self.analysis),
            &[
                ("--project", project),
                ("--input", input),
                ("--out", output),
            ],
        )
    }

    fn write_faulty(&self, table: &[u8]) -> PathBuf {
        let path = self.directory.path().join("faulty.csv");
        fs::write(&path, table).expect("faulty input");
        path
    }

    #[track_caller]
    pub(crate) fn assert_limited(&self, limit: &str, short: &str, message: &str) {
        assert!(self.limits.contains(limit), "no limit {limit}");
        project_cli::assert_rejected(
            self.directory.path(),
            |project, output| {
                let limits = self.limits.replace(limit, short);
                self.project_command(&limits, project, &self.input, output)
            },
            message,
        );
    }

    #[track_caller]
    pub(crate) fn assert_project_rejects(&self, table: &str, message: &str) {
        let faulty = self.write_faulty(table.as_bytes());
        project_cli::assert_rejected(
            self.directory.path(),
            |project, output| self.project_command(self.limits, project, &faulty, output),
            message,
        );
    }

    #[track_caller]
    pub(crate) fn assert_both_reject(&self, table: impl AsRef<[u8]>, message: &str) {
        let faulty = self.write_faulty(table.as_ref());
        project_cli::assert_same_rejection(
            self.directory.path(),
            |output| self.direct_command(&faulty, output),
            |project, output| self.project_command(self.limits, project, &faulty, output),
            message,
        );
    }

    fn project(&self) -> PathBuf {
        self.directory.path().join("project")
    }

    #[track_caller]
    pub(crate) fn assert_replays_direct(&self) -> Value {
        let direct = self.directory.path().join("direct.json");
        self.direct_command(&self.input, &direct).assert().success();
        let project = self.project();
        let bytes = project_cli::assert_replays(self.directory.path(), &project, |output| {
            self.project_command(self.limits, &project, &self.input, output)
        });
        assert_eq!(bytes, fs::read(&direct).expect("direct result"));
        serde_json::from_slice(&bytes).expect("JSON result")
    }

    /// After `assert_replays_direct`, check the recorded execution and return its identity. Its
    /// configuration digest frames `domain`, the input path as JSON and then `configuration`.
    #[track_caller]
    pub(crate) fn assert_execution(
        &self,
        node: &str,
        algorithm: &str,
        domain: &str,
        configuration: &[&str],
    ) -> Value {
        let path = serde_json::to_vec(&self.input).expect("path JSON");
        let fields = [domain.as_bytes(), path.as_slice()]
            .into_iter()
            .chain(configuration.iter().map(|field| field.as_bytes()));
        project_cli::assert_native_execution(
            &self.project(),
            &self.binary,
            node,
            algorithm,
            &[&self.input],
            ContentDigest::from_framed(fields),
        )
    }
}
