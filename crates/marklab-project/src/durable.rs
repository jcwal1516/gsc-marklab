use std::{fs, path::Path};

use cap_std::{ambient_authority, fs::Dir};

use crate::{LocalArtifactStore, MarklabProject, StoreId};

mod api;
mod error;
mod execution;
mod layout;
mod recovery;
mod state;
mod wire;

pub use api::{
    DurableCommitDisposition, DurableExecutionRequest, DurableOpenReport, DurableProjectLimits,
    DurableRecoveryAction, DurableReplay, NativeRuntimeProvenance,
};
pub use error::DurableProjectError;

#[cfg(test)]
use execution::CommitFault;
use layout::{ensure_directory, ensure_lock_file, ensure_project_root, open_and_lock};
use recovery::recover_pending;
use state::{ledger_byte_len, open_or_initialize_state, validate_head_against_ledger};
use wire::{ExecutionWire, ProjectHeadWire, STORE_DIRECTORY, STORE_ID};
#[cfg(test)]
use wire::{LEDGER_PATH, PENDING_PATH};

/// Exclusive capability-confined owner of one durable local Marklab project.
pub struct DurableProject {
    root: Dir,
    _lock: fs::File,
    store: LocalArtifactStore,
    limits: DurableProjectLimits,
    head: ProjectHeadWire,
    ledger: Vec<ExecutionWire>,
    report: DurableOpenReport,
    #[cfg(test)]
    commit_fault: CommitFault,
}

impl DurableProject {
    /// Create or open, recover, and fully validate one local project.
    pub fn open_or_create(
        root_path: &Path,
        limits: DurableProjectLimits,
    ) -> Result<Self, DurableProjectError> {
        limits.validate()?;
        ensure_project_root(root_path)?;
        let root = Dir::open_ambient_dir(root_path, ambient_authority()).map_err(|source| {
            DurableProjectError::Root {
                operation: "open",
                source,
            }
        })?;
        ensure_lock_file(&root)?;
        let lock = open_and_lock(&root)?;
        ensure_directory(&root, STORE_DIRECTORY)?;
        let store = LocalArtifactStore::open(
            &root_path.join(STORE_DIRECTORY),
            StoreId::new(STORE_ID).map_err(DurableProjectError::ArtifactRecord)?,
        )?;
        let store_report = store.recover_staging()?;
        let (mut head, mut ledger) = open_or_initialize_state(&root, root_path, limits)?;
        let action = recover_pending(&root, &store, limits, &mut head, &mut ledger)?;
        validate_head_against_ledger(&head, &ledger, ledger_byte_len(&ledger)?)?;
        Ok(Self {
            root,
            _lock: lock,
            store,
            limits,
            head,
            ledger,
            report: DurableOpenReport {
                action,
                artifact_store: store_report,
            },
            #[cfg(test)]
            commit_fault: CommitFault::None,
        })
    }

    pub fn open_report(&self) -> &DurableOpenReport {
        &self.report
    }

    pub fn project_id(&self) -> &str {
        &self.head.project_id
    }

    pub fn execution_count(&self) -> usize {
        self.ledger.len()
    }

    /// Restore an exact verified durable success into the existing in-memory project cache.
    pub fn restore_success(
        &self,
        request: &DurableExecutionRequest,
        project: &mut MarklabProject,
    ) -> Result<Option<DurableReplay>, DurableProjectError> {
        execution::restore_success(self, request, project)
    }

    /// Publish and append one scheduler-committed canonical success.
    pub fn commit_success(
        &mut self,
        request: &DurableExecutionRequest,
        output_kind: &str,
        encoded_output: &[u8],
    ) -> Result<DurableCommitDisposition, DurableProjectError> {
        execution::commit_success(self, request, output_kind, encoded_output)
    }

    #[cfg(test)]
    fn commit_success_with_fault(
        &mut self,
        request: &DurableExecutionRequest,
        output_kind: &str,
        encoded_output: &[u8],
        fault: CommitFault,
    ) -> Result<DurableCommitDisposition, DurableProjectError> {
        self.commit_fault = fault;
        let result = self.commit_success(request, output_kind, encoded_output);
        self.commit_fault = CommitFault::None;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArtifactRef, ArtifactSchema, ContentDigest};

    fn limits() -> DurableProjectLimits {
        DurableProjectLimits::new(64 * 1024, 1024 * 1024, 32, 64 * 1024, 1024).expect("limits")
    }

    fn request() -> DurableExecutionRequest {
        let executable =
            ArtifactRef::from_bytes("application/vnd.marklab.executable", b"executable")
                .expect("executable");
        let runtime = NativeRuntimeProvenance::new(
            "0.1.0",
            Some("0123456789abcdef0123456789abcdef01234567".to_owned()),
            Some(false),
            "rustc 1.96.0",
            vec!["cli".to_owned(), "csv".to_owned()],
            executable,
        )
        .expect("runtime");
        DurableExecutionRequest::new(
            "node",
            ContentDigest::from_bytes(b"spec"),
            vec![ArtifactRef::from_bytes("application/input", b"input").expect("input")],
            ContentDigest::from_bytes(b"config"),
            ContentDigest::from_bytes(b"policy"),
            1024,
            ContentDigest::from_bytes(b"cache"),
            ArtifactSchema::new("marklab.test_result", 1).expect("schema"),
            runtime,
        )
        .expect("request")
    }

    #[test]
    fn every_postpublication_crash_phase_has_one_deterministic_recovery_outcome() {
        let cases = [
            (
                CommitFault::AfterObjectPublication,
                DurableRecoveryAction::None,
                0,
            ),
            (
                CommitFault::AfterPendingIntent,
                DurableRecoveryAction::CompletedPendingExecution,
                1,
            ),
            (
                CommitFault::AfterLedgerAppend,
                DurableRecoveryAction::AdvancedProjectHead,
                1,
            ),
            (
                CommitFault::AfterHeadReplacement,
                DurableRecoveryAction::ClearedCommittedIntent,
                1,
            ),
        ];
        for (fault, expected_action, expected_count) in cases {
            let directory = tempfile::tempdir().expect("tempdir");
            let mut project =
                DurableProject::open_or_create(directory.path(), limits()).expect("project");
            let error = project
                .commit_success_with_fault(&request(), "application/result", b"result", fault)
                .expect_err("injected failure");
            assert!(matches!(error, DurableProjectError::InjectedFailure { .. }));
            drop(project);

            let recovered =
                DurableProject::open_or_create(directory.path(), limits()).expect("recovered");
            assert_eq!(recovered.open_report().action(), expected_action);
            assert_eq!(recovered.execution_count(), expected_count);
            let mut in_memory =
                MarklabProject::with_inline_artifact_limit(1024).expect("in-memory project");
            let replay = recovered
                .restore_success(&request(), &mut in_memory)
                .expect("durable replay decision");
            assert_eq!(replay.is_some(), expected_count == 1);
            assert!(!directory.path().join(PENDING_PATH).exists());
        }
    }

    #[test]
    fn a_torn_ledger_append_recovers_from_the_pending_record() {
        for prior_commits in [0, 1] {
            let directory = tempfile::tempdir().expect("tempdir");
            let ledger_path = directory.path().join(LEDGER_PATH);
            let mut project =
                DurableProject::open_or_create(directory.path(), limits()).expect("project");
            if prior_commits == 1 {
                let mut first = request();
                first.cache_key = ContentDigest::from_bytes(b"first cache key");
                project
                    .commit_success(&first, "application/result", b"first")
                    .expect("first commit");
            }
            let complete = fs::read(&ledger_path).expect("prior ledger").len();
            project
                .commit_success_with_fault(
                    &request(),
                    "application/result",
                    b"result",
                    CommitFault::AfterLedgerAppend,
                )
                .expect_err("injected failure");
            drop(project);
            let ledger = fs::read(&ledger_path).expect("appended ledger");
            let pending_path = directory.path().join(PENDING_PATH);
            let pending = fs::read(&pending_path).expect("pending record");

            let mut foreign = ledger[..complete + 20].to_vec();
            foreign[complete + 10] ^= 1;
            fs::write(&ledger_path, &foreign).expect("foreign tail");
            assert!(matches!(
                DurableProject::open_or_create(directory.path(), limits()),
                Err(DurableProjectError::TruncatedLedger)
            ));
            assert_eq!(fs::read(&ledger_path).expect("kept ledger"), foreign);

            let head_path = directory.path().join(wire::HEAD_PATH);
            let head = fs::read(&head_path).expect("prior head");
            let record = ledger.len() - complete;
            for torn in [1, record / 2, record - 1] {
                fs::write(&ledger_path, &ledger[..complete + torn]).expect("torn ledger");
                fs::write(&pending_path, &pending).expect("pending record");
                fs::write(&head_path, &head).expect("prior head");
                let recovered = DurableProject::open_or_create(directory.path(), limits())
                    .unwrap_or_else(|error| panic!("{torn} of {record} bytes: {error}"));
                assert_eq!(
                    recovered.open_report().action(),
                    DurableRecoveryAction::CompletedPendingExecution
                );
                assert_eq!(recovered.execution_count(), prior_commits + 1);
                assert_eq!(fs::read(&ledger_path).expect("recovered ledger"), ledger);
                assert!(!pending_path.exists());
            }

            fs::write(&ledger_path, &ledger[..ledger.len() - 1]).expect("torn ledger");
            assert!(matches!(
                DurableProject::open_or_create(directory.path(), limits()),
                Err(DurableProjectError::TruncatedLedger)
            ));
        }
    }

    #[test]
    fn a_crash_between_the_empty_ledger_and_the_first_head_starts_a_new_project() {
        let directory = tempfile::tempdir().expect("tempdir");
        let head_path = directory.path().join(wire::HEAD_PATH);
        drop(DurableProject::open_or_create(directory.path(), limits()).expect("project"));
        fs::remove_file(&head_path).expect("crash before the first head");
        let mut project =
            DurableProject::open_or_create(directory.path(), limits()).expect("restarted");
        let project_id = project.project_id().to_owned();
        project
            .commit_success(&request(), "application/result", b"result")
            .expect("commit");
        drop(project);
        let reopened =
            DurableProject::open_or_create(directory.path(), limits()).expect("reopened");
        assert_eq!(reopened.project_id(), project_id);
        assert_eq!(reopened.execution_count(), 1);
        drop(reopened);

        fs::remove_file(&head_path).expect("lost head");
        assert!(matches!(
            DurableProject::open_or_create(directory.path(), limits()),
            Err(DurableProjectError::IncompleteProjectState)
        ));
    }

    #[test]
    fn object_limit_rejects_before_publication_or_control_state_mutation() {
        let directory = tempfile::tempdir().expect("tempdir");
        let small_limits =
            DurableProjectLimits::new(64 * 1024, 1024 * 1024, 32, 64 * 1024, 4).expect("limits");
        let mut project =
            DurableProject::open_or_create(directory.path(), small_limits).expect("project");
        assert!(matches!(
            project.commit_success(&request(), "application/result", b"12345"),
            Err(DurableProjectError::ObjectTooLarge {
                observed: 5,
                maximum: 4
            })
        ));
        assert_eq!(project.execution_count(), 0);
        assert!(!directory.path().join(PENDING_PATH).exists());
    }

    #[test]
    fn results_above_the_openers_object_limit_do_not_block_the_project() {
        let small_limits =
            DurableProjectLimits::new(64 * 1024, 1024 * 1024, 32, 64 * 1024, 4).expect("limits");
        for fault in [None, Some(CommitFault::AfterPendingIntent)] {
            let directory = tempfile::tempdir().expect("tempdir");
            let mut project =
                DurableProject::open_or_create(directory.path(), limits()).expect("project");
            match fault {
                None => {
                    project
                        .commit_success(&request(), "application/result", b"result")
                        .expect("large commit");
                }
                Some(fault) => {
                    project
                        .commit_success_with_fault(
                            &request(),
                            "application/result",
                            b"result",
                            fault,
                        )
                        .expect_err("injected failure");
                }
            }
            drop(project);

            let mut project =
                DurableProject::open_or_create(directory.path(), small_limits).expect("reopened");
            assert_eq!(project.execution_count(), 1);
            let mut second = request();
            second.cache_key = ContentDigest::from_bytes(b"second cache key");
            project
                .commit_success(&second, "application/result", b"ok")
                .expect("small commit");
            let mut in_memory =
                MarklabProject::with_inline_artifact_limit(1024).expect("in-memory project");
            assert!(matches!(
                project.restore_success(&request(), &mut in_memory),
                Err(DurableProjectError::ObjectTooLarge {
                    observed: 6,
                    maximum: 4
                })
            ));
        }
    }

    #[test]
    fn ledger_record_limit_rejects_before_control_state_mutation() {
        let directory = tempfile::tempdir().expect("tempdir");
        let one_record_limits =
            DurableProjectLimits::new(64 * 1024, 1024 * 1024, 1, 64 * 1024, 1024).expect("limits");
        let mut project =
            DurableProject::open_or_create(directory.path(), one_record_limits).expect("project");
        project
            .commit_success(&request(), "application/result", b"first")
            .expect("first commit");

        let mut second = request();
        second.cache_key = ContentDigest::from_bytes(b"second cache key");
        assert!(matches!(
            project.commit_success(&second, "application/result", b"second"),
            Err(DurableProjectError::TooManyLedgerRecords {
                observed: 2,
                maximum: 1
            })
        ));
        assert_eq!(project.execution_count(), 1);
        assert!(!directory.path().join(PENDING_PATH).exists());
        assert_eq!(
            fs::read_to_string(directory.path().join(LEDGER_PATH))
                .expect("ledger")
                .lines()
                .count(),
            1
        );
    }

    #[test]
    fn ledger_byte_limit_rejects_before_pending_intent_publication() {
        let directory = tempfile::tempdir().expect("tempdir");
        let mut project =
            DurableProject::open_or_create(directory.path(), limits()).expect("project");
        project
            .commit_success(&request(), "application/result", b"first")
            .expect("first commit");
        let first_ledger_len = fs::metadata(directory.path().join(LEDGER_PATH))
            .expect("ledger metadata")
            .len() as usize;
        project.limits.maximum_record_bytes = first_ledger_len;
        project.limits.maximum_ledger_bytes = first_ledger_len + 1;

        let mut second = request();
        second.cache_key = ContentDigest::from_bytes(b"second cache key");
        assert!(matches!(
            project.commit_success(&second, "application/result", b"other"),
            Err(DurableProjectError::StateTooLarge { ref path, .. }) if path == LEDGER_PATH
        ));
        assert_eq!(project.execution_count(), 1);
        assert!(!directory.path().join(PENDING_PATH).exists());
        assert_eq!(
            fs::read_to_string(directory.path().join(LEDGER_PATH))
                .expect("ledger")
                .lines()
                .count(),
            1
        );
    }

    #[test]
    fn pending_recovery_respects_the_openers_record_limit_before_append() {
        let directory = tempfile::tempdir().expect("tempdir");
        let two_record_limits =
            DurableProjectLimits::new(64 * 1024, 1024 * 1024, 2, 64 * 1024, 1024).expect("limits");
        let mut project =
            DurableProject::open_or_create(directory.path(), two_record_limits).expect("project");
        project
            .commit_success(&request(), "application/result", b"first")
            .expect("first commit");
        let mut second = request();
        second.cache_key = ContentDigest::from_bytes(b"second cache key");
        assert!(matches!(
            project.commit_success_with_fault(
                &second,
                "application/result",
                b"other",
                CommitFault::AfterPendingIntent,
            ),
            Err(DurableProjectError::InjectedFailure { .. })
        ));
        drop(project);

        let one_record_limits =
            DurableProjectLimits::new(64 * 1024, 1024 * 1024, 1, 64 * 1024, 1024).expect("limits");
        assert!(matches!(
            DurableProject::open_or_create(directory.path(), one_record_limits),
            Err(DurableProjectError::TooManyLedgerRecords {
                observed: 2,
                maximum: 1
            })
        ));
        assert_eq!(
            fs::read_to_string(directory.path().join(LEDGER_PATH))
                .expect("ledger")
                .lines()
                .count(),
            1
        );
        assert!(directory.path().join(PENDING_PATH).exists());
    }

    #[test]
    fn pending_intent_rejects_unknown_fields_versions_and_noncanonical_bytes() {
        for case in ["unknown-field", "unsupported-version", "noncanonical"] {
            let directory = tempfile::tempdir().expect("tempdir");
            let mut project =
                DurableProject::open_or_create(directory.path(), limits()).expect("project");
            assert!(matches!(
                project.commit_success_with_fault(
                    &request(),
                    "application/result",
                    b"result",
                    CommitFault::AfterPendingIntent,
                ),
                Err(DurableProjectError::InjectedFailure { .. })
            ));
            drop(project);

            let path = directory.path().join(PENDING_PATH);
            let canonical = fs::read(&path).expect("pending intent");
            let mutated = match case {
                "unknown-field" => {
                    let mut bytes = canonical.clone();
                    let closing = bytes
                        .windows(3)
                        .rposition(|window| window == b"\n}\n")
                        .expect("pending closing brace");
                    bytes.splice(
                        closing..closing + 1,
                        b",\n  \"unknown\": true\n".iter().copied(),
                    );
                    bytes
                }
                "unsupported-version" => {
                    let mut bytes = canonical.clone();
                    let version = b"\"version\": 1";
                    let offset = bytes
                        .windows(version.len())
                        .position(|window| window == version)
                        .expect("pending version");
                    bytes[offset + version.len() - 1] = b'2';
                    bytes
                }
                "noncanonical" => {
                    let mut bytes = vec![b' '];
                    bytes.extend_from_slice(&canonical);
                    bytes
                }
                _ => unreachable!(),
            };
            fs::write(&path, mutated).expect("mutated pending intent");

            let error = match DurableProject::open_or_create(directory.path(), limits()) {
                Ok(_) => panic!("{case} pending intent must be rejected"),
                Err(error) => error,
            };
            match case {
                "unknown-field" => assert!(matches!(
                    error,
                    DurableProjectError::Json { ref path, ref reason }
                        if path == PENDING_PATH && reason.contains("unknown field")
                )),
                "unsupported-version" => assert!(matches!(
                    error,
                    DurableProjectError::UnsupportedVersion { ref path, observed: 2 }
                        if path == PENDING_PATH
                )),
                "noncanonical" => assert!(matches!(
                    error,
                    DurableProjectError::NonCanonicalState { ref path } if path == PENDING_PATH
                )),
                _ => unreachable!(),
            }
        }
    }
}
