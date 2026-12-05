//! Native project provenance and bounded source-file helpers shared by spatial commands.

use std::{
    fs::File,
    io::{Read, Write},
};

use crate::{
    bounded_file::{self, BoundedFileError},
    workflow::{
        execute_algorithm, execute_algorithm_with_store, ArtifactRef, ArtifactSchema,
        ContentDigest, DurableProject, DurableRecoveryAction, LocalArtifactStore, LocalScheduler,
        MarklabProject, NativeRuntimeProvenance, NodeRun, SchedulerLimits, WorkflowGraph,
        WorkflowNode,
    },
    MarklabError, Result,
};

const MAXIMUM_EXECUTABLE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Run `node` as the single durable step of a project command, then pass the run to `publish`.
///
/// The durable project replays the completed run recorded under the node's identity, or
/// executes the node and records its result; only then does `publish` write the command's own
/// output. The scheduler keeps at most `memory_bytes` of inline output, the result is recorded
/// under `schema` (identifier and version) and `runtime`, and with a `store` every semantic
/// input is verified in it before a replay or an execution is accepted.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_cached<N: WorkflowNode>(
    durable: &mut DurableProject,
    project: &mut MarklabProject,
    node: &N,
    memory_bytes: usize,
    (schema, schema_version): (&str, u32),
    runtime: NativeRuntimeProvenance,
    store: Option<&LocalArtifactStore>,
    publish: impl FnOnce(NodeRun<N::Output>) -> Result<()>,
) -> Result<()> {
    let graph = WorkflowGraph::new([node.spec().clone()])
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let scheduler = LocalScheduler::new(SchedulerLimits {
        max_inline_output_bytes: memory_bytes,
    })
    .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let schema = ArtifactSchema::new(schema, schema_version)
        .map_err(|error| MarklabError::Validation(error.to_string()))?;
    let run = match store {
        Some(store) => execute_algorithm_with_store(
            durable, project, &graph, node, &scheduler, schema, runtime, store,
        ),
        None => execute_algorithm(durable, project, &graph, node, &scheduler, schema, runtime),
    }
    .map_err(|error| MarklabError::Compute(error.to_string()))?;
    publish(run)
}

pub(super) fn source_artifact(path: &std::path::Path, kind: &str) -> Result<ArtifactRef> {
    // The whole source is hashed, so only its kind is checked; opening a FIFO would block.
    let mut file = bounded_file::open(path, u64::MAX).map_err(|error| match error {
        BoundedFileError::Io(source) => MarklabError::io(path, source),
        BoundedFileError::NotRegular | BoundedFileError::TooLarge { .. } => {
            MarklabError::Validation(format!("source {} must be a regular file", path.display()))
        }
    })?;
    let mut digest = ContentDigest::builder();
    let copied =
        std::io::copy(&mut file, &mut digest).map_err(|source| MarklabError::io(path, source))?;
    let (digest, byte_len) = digest.finish();
    if copied != byte_len {
        return Err(MarklabError::Validation(
            "source hashing byte count mismatch".to_owned(),
        ));
    }
    ArtifactRef::new(kind, digest, byte_len)
        .map_err(|error| MarklabError::Validation(error.to_string()))
}

/// Identify the running marklab build for durable project provenance: crate version, build
/// commit and dirty flag, compiler, compiled features and the content of the executable.
///
/// Every call hashes the whole executable (at most 4 GiB), so a command calls it once.
pub fn native_runtime_provenance() -> Result<NativeRuntimeProvenance> {
    let executable = executable_artifact()?;
    let git_sha = match env!("MARKLAB_BUILD_GIT_SHA") {
        "" => None,
        value => Some(value.to_owned()),
    };
    let git_dirty = match env!("MARKLAB_BUILD_GIT_DIRTY") {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    };
    NativeRuntimeProvenance::new(
        env!("CARGO_PKG_VERSION"),
        git_sha,
        git_dirty,
        env!("MARKLAB_BUILD_RUSTC"),
        compiled_features(),
        executable,
    )
    .map_err(|error| MarklabError::Validation(error.to_string()))
}

fn executable_artifact() -> Result<ArtifactRef> {
    let path = std::env::current_exe().map_err(MarklabError::CommandIo)?;
    let mut file = File::open(&path).map_err(|source| MarklabError::io(&path, source))?;
    let mut digest = ContentDigest::builder();
    let copied = io_copy_bounded(&mut file, &mut digest, MAXIMUM_EXECUTABLE_BYTES)
        .map_err(|source| MarklabError::io(&path, source))?;
    let (digest, byte_len) = digest.finish();
    if copied != byte_len {
        return Err(MarklabError::Validation(
            "executable hashing byte count mismatch".to_owned(),
        ));
    }
    ArtifactRef::new("application/vnd.marklab.executable", digest, byte_len)
        .map_err(|error| MarklabError::Validation(error.to_string()))
}

fn io_copy_bounded(
    reader: &mut dyn Read,
    writer: &mut dyn Write,
    maximum: u64,
) -> std::io::Result<u64> {
    let mut limited = reader.take(maximum.saturating_add(1));
    let copied = std::io::copy(&mut limited, writer)?;
    if copied > maximum {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Marklab executable exceeds the four-GiB provenance hashing limit",
        ));
    }
    Ok(copied)
}

fn compiled_features() -> Vec<String> {
    let candidates = [
        (cfg!(feature = "allocator-mimalloc"), "allocator-mimalloc"),
        (cfg!(feature = "cli"), "cli"),
        (cfg!(feature = "csv"), "csv"),
        (cfg!(feature = "dhat-heap"), "dhat-heap"),
        (cfg!(feature = "parallel"), "parallel"),
        (cfg!(feature = "parquet"), "parquet"),
        (cfg!(feature = "wsi"), "wsi"),
    ];
    candidates
        .into_iter()
        .filter_map(|(enabled, name)| enabled.then_some(name.to_owned()))
        .collect()
}

/// Print one line on stderr if opening the durable `project` recovered it, quarantined store
/// objects or retained store issues; print nothing for a clean open.
pub fn report_recovery(project: &DurableProject) {
    let report = project.open_report();
    if report.action() != DurableRecoveryAction::None
        || !report.artifact_store().quarantined().is_empty()
        || !report.artifact_store().issues().is_empty()
    {
        eprintln!(
            "project recovery: action={:?}, quarantined_objects={}, retained_issues={}",
            report.action(),
            report.artifact_store().quarantined().len(),
            report.artifact_store().issues().len()
        );
    }
}

pub(super) fn read_bounded_utf8(path: &std::path::Path, maximum_bytes: usize) -> Result<String> {
    let limit = u64::try_from(maximum_bytes)
        .ok()
        .filter(|value| value.checked_add(1).is_some())
        .ok_or_else(|| MarklabError::Validation("window byte limit is too large".into()))?;
    let bytes = bounded_file::read(path, limit).map_err(|error| match error {
        BoundedFileError::NotRegular => MarklabError::Validation(format!(
            "window GeoJSON {} must be a regular file",
            path.display()
        )),
        BoundedFileError::TooLarge { .. } => MarklabError::Geometry(format!(
            "window GeoJSON has more than {maximum_bytes} bytes"
        )),
        BoundedFileError::Io(source) => MarklabError::io(path, source),
    })?;
    String::from_utf8(bytes).map_err(|_| {
        MarklabError::io(
            path,
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "stream did not contain valid UTF-8",
            ),
        )
    })
}
