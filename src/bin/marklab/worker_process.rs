//! Python worker identity and the bounded process runner shared by every worker command.

use std::{
    ffi::OsString,
    fmt::Display,
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use crate::cli_error::CliError;

const MAXIMUM_WORKER_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
const WORKER_DIRECTORY: &str = "workers/python";
const SUPPORT_PACKAGE: &str = "marklab_worker_support";
const SOURCE_MANIFEST_HEADER: &[u8] = b"marklab-worker-source-v1\n";
const MAXIMUM_ASSET_BYTES: u64 = 16 * 1024 * 1024;
const MAXIMUM_SOURCE_FILES: usize = 4096;
const PROJECTED_VARIOGRAM_WORKER: &str = "marklab_scipy_projected_variograms_worker.py";

/// The files of one Python worker and the digests every request binds for them.
pub(crate) struct WorkerAssets {
    pub(crate) repository: PathBuf,
    pub(crate) worker_path: PathBuf,
    /// SHA-256 of `workers/python/uv.lock`.
    pub(crate) environment_lock_sha256: String,
    /// SHA-256 of the worker source manifest: the entry script, the other worker scripts it
    /// may import and the support package (see `worker_source_sha256`).
    pub(crate) worker_sha256: String,
}

/// Resolve `worker_file_name` under `repository` and digest the environment lock and the
/// worker sources. Strict workers recompute both digests with `protocol.worker_digests` and
/// refuse a request that binds different values.
pub(crate) fn worker_assets(
    repository: &Path,
    worker_file_name: &str,
) -> Result<WorkerAssets, CliError> {
    let directory = repository.join(WORKER_DIRECTORY);
    let lock = read_asset(&directory.join("uv.lock"))?;
    if lock.is_empty() {
        return Err(asset_error(&directory.join("uv.lock"), "is empty"));
    }
    Ok(WorkerAssets {
        environment_lock_sha256: marklab_bayes::sha256_hex(&lock),
        worker_sha256: worker_source_sha256(&directory, worker_file_name)?,
        repository: repository.to_owned(),
        worker_path: directory.join(worker_file_name),
    })
}

/// The worker source digest, identical to `protocol.worker_digests` in Python.
///
/// The manifest is `marklab-worker-source-v1\n` followed by one `relpath\0sha256hex\n` line
/// for the entry script and then, sorted by path bytes, for every other regular `.py` file
/// directly in `directory` (except `test_*` files) or anywhere under the support package.
/// Paths use `/` and are relative to `directory`; any path component that is `__pycache__`
/// or starts with `.` is skipped, and symbolic links are never followed or included.
fn worker_source_sha256(directory: &Path, entry: &str) -> Result<String, CliError> {
    let entry_bytes = read_asset(&directory.join(entry))?;
    if entry_bytes.is_empty() {
        return Err(asset_error(&directory.join(entry), "is empty"));
    }
    let mut sources = Vec::new();
    for (name, path, file_type) in source_entries(directory)? {
        let name_bytes = name.as_encoded_bytes();
        if file_type.is_file() && name != entry && !name_bytes.starts_with(b"test_") {
            push_source(&mut sources, name, path)?;
        }
    }
    let support = directory.join(SUPPORT_PACKAGE);
    if fs::symlink_metadata(&support).is_ok_and(|metadata| metadata.is_dir()) {
        collect_support_sources(&support, SUPPORT_PACKAGE.into(), &mut sources)?;
    }
    sources.sort_by(|left, right| left.0.cmp(&right.0));
    let mut manifest = SOURCE_MANIFEST_HEADER.to_vec();
    let mut append = |relative: &str, bytes: &[u8]| {
        manifest.extend_from_slice(relative.as_bytes());
        manifest.push(0);
        manifest.extend_from_slice(marklab_bayes::sha256_hex(bytes).as_bytes());
        manifest.push(b'\n');
    };
    append(entry, &entry_bytes);
    for (relative, path) in &sources {
        append(relative, &read_asset(path)?);
    }
    Ok(marklab_bayes::sha256_hex(&manifest))
}

/// The `.py` files and real subdirectories of `directory`, skipping names that start with `.`
/// and `__pycache__`. File types are those of the entries themselves, so links are neither
/// files nor directories here.
fn source_entries(directory: &Path) -> Result<Vec<(OsString, PathBuf, fs::FileType)>, CliError> {
    let entries = fs::read_dir(directory).map_err(|error| unreadable(directory, error))?;
    let mut admitted = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| unreadable(directory, error))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|error| unreadable(&path, error))?;
        let name = entry.file_name();
        let bytes = name.as_encoded_bytes();
        let is_source = file_type.is_file() && bytes.ends_with(b".py");
        if bytes.starts_with(b".") || name == "__pycache__" || !(is_source || file_type.is_dir()) {
            continue;
        }
        if admitted.len() == MAXIMUM_SOURCE_FILES {
            return Err(too_many_sources(directory));
        }
        admitted.push((name, path, file_type));
    }
    Ok(admitted)
}

fn collect_support_sources(
    directory: &Path,
    relative: OsString,
    sources: &mut Vec<(String, PathBuf)>,
) -> Result<(), CliError> {
    for (name, path, file_type) in source_entries(directory)? {
        let mut child = relative.clone();
        child.push("/");
        child.push(&name);
        if file_type.is_dir() {
            collect_support_sources(&path, child, sources)?;
        } else {
            push_source(sources, child, path)?;
        }
    }
    Ok(())
}

/// Admit one manifest entry; only included sources need UTF-8 paths.
fn push_source(
    sources: &mut Vec<(String, PathBuf)>,
    relative: OsString,
    path: PathBuf,
) -> Result<(), CliError> {
    if sources.len() == MAXIMUM_SOURCE_FILES {
        return Err(too_many_sources(path.parent().unwrap_or(&path)));
    }
    let Ok(relative) = relative.into_string() else {
        return Err(asset_error(&path, "has a path that is not UTF-8"));
    };
    sources.push((relative, path));
    Ok(())
}

fn too_many_sources(directory: &Path) -> CliError {
    asset_error(
        directory,
        format_args!("holds more than {MAXIMUM_SOURCE_FILES} worker sources"),
    )
}

/// Read a worker asset of at most [`MAXIMUM_ASSET_BYTES`].
fn read_asset(path: &Path) -> Result<Vec<u8>, CliError> {
    let file = fs::File::open(path).map_err(|error| unreadable(path, error))?;
    let metadata = file.metadata().map_err(|error| unreadable(path, error))?;
    if !metadata.is_file() {
        return Err(asset_error(path, "is not a regular file"));
    }
    let mut bytes = Vec::new();
    file.take(MAXIMUM_ASSET_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| unreadable(path, error))?;
    if bytes.len() as u64 > MAXIMUM_ASSET_BYTES {
        return Err(asset_error(path, "exceeds 16 MiB"));
    }
    Ok(bytes)
}

fn unreadable(path: &Path, error: io::Error) -> CliError {
    asset_error(path, format_args!("is missing or unreadable: {error}"))
}

/// The one error every missing, unreadable or unusable worker asset reports.
fn asset_error(path: &Path, problem: impl Display) -> CliError {
    CliError::Backend(format!(
        "required backend artifact {} {problem}",
        path.display()
    ))
}

/// Process environment a worker receives on top of the curated base environment.
#[derive(Clone, Copy)]
pub(crate) enum WorkerEnvironment {
    /// `JAX_PLATFORMS=cpu` and single-threaded XLA Eigen; inert for workers without JAX.
    JaxCpu,
    /// `PYTENSOR_FLAGS` naming the backend compilation cache, which is created first; the
    /// projected-variogram worker also receives this executable's path.
    PyTensorCache,
}

/// The backend a worker command runs: its name in errors and its process environment.
#[derive(Clone, Copy)]
pub(crate) struct WorkerBackend {
    /// Names the backend in timeout, exit and output-limit errors, e.g. `SimpleITK worker`.
    pub(crate) label: &'static str,
    pub(crate) environment: WorkerEnvironment,
}

impl WorkerBackend {
    /// A worker that receives the JAX CPU environment.
    pub(crate) const fn jax_cpu(label: &'static str) -> Self {
        Self {
            label,
            environment: WorkerEnvironment::JaxCpu,
        }
    }
}

/// Run the Python `worker` under the pinned interpreter with `request` on stdin and return
/// its stdout, naming `backend` in every failure.
pub(crate) fn run_python_worker(
    repository: &Path,
    worker: &Path,
    request: &[u8],
    timeout_seconds: u64,
    backend: WorkerBackend,
) -> Result<Vec<u8>, CliError> {
    if std::env::var_os("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION").is_some() {
        return Err(CliError::Backend(
            "external backend execution is disabled by MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION"
                .into(),
        ));
    }
    let interpreter = marklab::backend::python_backend_interpreter(repository)?;
    if !worker.is_file() {
        return Err(CliError::Backend(format!(
            "static worker is missing at {}",
            worker.display()
        )));
    }
    let environment = worker_environment(repository, worker, backend.environment)?;
    let mut command = marklab::backend::python_backend_command(&interpreter, worker)?;
    command.envs(environment);
    run_worker(&mut command, request, timeout_seconds, backend.label).map_err(|error| match error {
        WorkerProcessError::Io { path, source } => CliError::Io { path, source },
        WorkerProcessError::Backend(message) => CliError::Backend(message),
    })
}

/// Send the JSON `request` to the worker in `assets` and return its JSON result. The result
/// must echo the request's `backend`, bind the SHA-256 of the exact request bytes and satisfy
/// `accept`; any other result is the backend failure `mismatch`.
pub(crate) fn round_trip(
    assets: &WorkerAssets,
    request: &serde_json::Value,
    timeout_seconds: u64,
    backend: WorkerBackend,
    mismatch: &str,
    accept: impl FnOnce(&serde_json::Value) -> bool,
) -> Result<serde_json::Value, CliError> {
    let request_bytes = serde_json::to_vec(request)?;
    let response = run_python_worker(
        &assets.repository,
        &assets.worker_path,
        &request_bytes,
        timeout_seconds,
        backend,
    )?;
    let result: serde_json::Value = serde_json::from_slice(&response)?;
    if result["backend"] != request["backend"]
        || result["request_sha256"] != marklab_bayes::sha256_hex(&request_bytes)
        || !accept(&result)
    {
        return Err(CliError::Backend(mismatch.into()));
    }
    Ok(result)
}

fn worker_environment(
    repository: &Path,
    worker: &Path,
    environment: WorkerEnvironment,
) -> Result<Vec<(&'static str, OsString)>, CliError> {
    match environment {
        WorkerEnvironment::JaxCpu => Ok(vec![
            ("JAX_PLATFORMS", "cpu".into()),
            ("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false".into()),
        ]),
        WorkerEnvironment::PyTensorCache => {
            let cache = marklab::backend::python_backend_cache(repository)?;
            fs::create_dir_all(&cache).map_err(|source| CliError::Io {
                path: cache.clone(),
                source,
            })?;
            let mut variables = Vec::with_capacity(2);
            if worker
                .file_name()
                .is_some_and(|name| name == PROJECTED_VARIOGRAM_WORKER)
            {
                let executable = std::env::current_exe().map_err(|source| CliError::Io {
                    path: "current executable".into(),
                    source,
                })?;
                variables.push(("MARKLAB_PROJECTED_VARIOGRAM_EXECUTABLE", executable.into()));
            }
            variables.push((
                "PYTENSOR_FLAGS",
                format!("base_compiledir={}", cache.display()).into(),
            ));
            Ok(variables)
        }
    }
}

#[derive(Debug)]
enum WorkerProcessError {
    Io { path: PathBuf, source: io::Error },
    Backend(String),
}

fn run_worker(
    command: &mut Command,
    request: &[u8],
    timeout_seconds: u64,
    label: &str,
) -> Result<Vec<u8>, WorkerProcessError> {
    let started = Instant::now();
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|source| WorkerProcessError::Io {
            path: PathBuf::from(command.get_program()),
            source,
        })?;
    let mut stdin = child.stdin.take().expect("stdin piped by this runner");
    let stdout = child.stdout.take().expect("stdout piped by this runner");
    let stderr = child.stderr.take().expect("stderr piped by this runner");

    thread::scope(|scope| {
        // A worker may stop reading stdin. Monitor its lifetime while sending the request.
        let writer = scope.spawn(move || stdin.write_all(request));
        let stdout_reader = scope.spawn(move || read_bounded(stdout));
        let stderr_reader = scope.spawn(move || read_bounded(stderr));
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Err(source) => {
                    break Err(WorkerProcessError::Io {
                        path: PathBuf::from(label),
                        source,
                    });
                }
                Ok(None) => {}
            }
            if started.elapsed() >= Duration::from_secs(timeout_seconds) {
                break Err(WorkerProcessError::Backend(format!(
                    "{label} exceeded the {timeout_seconds}-second limit"
                )));
            }
            thread::sleep(Duration::from_millis(25));
        };
        if status.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        // Reap the child and join every pipe on both the success and failure paths.
        let written = writer.join();
        let stdout = stdout_reader.join();
        let stderr = stderr_reader.join();
        let status = status?;
        let (stdout, stdout_exceeded) = stream_result(stdout, label, "stdout")?;
        let (stderr, stderr_exceeded) = stream_result(stderr, label, "stderr")?;
        if stdout_exceeded || stderr_exceeded {
            return Err(WorkerProcessError::Backend(format!(
                "{label} exceeded the 16 MiB output limit"
            )));
        }
        if !status.success() {
            return Err(WorkerProcessError::Backend(format!(
                "{label} exited with {status}: {}",
                String::from_utf8_lossy(&stderr).trim()
            )));
        }
        stream_result(written, label, "stdin")?;
        if stdout.is_empty() {
            return Err(WorkerProcessError::Backend(format!(
                "{label} succeeded without a JSON result"
            )));
        }
        Ok(stdout)
    })
}

fn read_bounded(mut reader: impl Read) -> io::Result<(Vec<u8>, bool)> {
    let mut retained = Vec::new();
    let mut exceeded = false;
    let mut chunk = [0_u8; 8_192];
    loop {
        let count = reader.read(&mut chunk)?;
        if count == 0 {
            break;
        }
        let available = MAXIMUM_WORKER_OUTPUT_BYTES.saturating_sub(retained.len());
        retained.extend_from_slice(&chunk[..count.min(available)]);
        exceeded |= count > available;
    }
    Ok((retained, exceeded))
}

fn stream_result<T>(
    result: thread::Result<io::Result<T>>,
    label: &str,
    stream: &str,
) -> Result<T, WorkerProcessError> {
    result
        .map_err(|_| WorkerProcessError::Backend(format!("{label} {stream} thread panicked")))?
        .map_err(|source| WorkerProcessError::Io {
            path: PathBuf::from(format!("{label} {stream}")),
            source,
        })
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use super::*;

    const ENTRY: &str = "marklab_entry_worker.py";
    /// Computed independently of both implementations (shell `printf` and `shasum`); the
    /// Python test of `protocol.worker_digests` asserts the same value for the same tree.
    const FIXTURE_SOURCE_SHA256: &str =
        "5fddf61cb287ff759377bef9b6a4157f527bcd6b8ed3e5f31fb6b3dccc30b6a1";

    /// The fixture tree shared with `test_marklab_worker_support.py`.
    fn source_fixture(repository: &Path) -> PathBuf {
        let workers = repository.join(WORKER_DIRECTORY);
        for (relative, contents) in [
            (ENTRY, "print('entry')\n"),
            ("marklab_sibling_worker.py", "import marklab_entry_worker\n"),
            ("test_marklab_entry.py", "assert True\n"),
            ("notes.txt", "not a source\n"),
            ("uv.lock", "lock\n"),
            ("marklab_worker_support/__init__.py", ""),
            ("marklab_worker_support/protocol.py", "VERSION = 1\n"),
            ("marklab_worker_support/nested/deep.py", "DEPTH = 2\n"),
            ("marklab_worker_support/__pycache__/x.py", "cached\n"),
        ] {
            let path = workers.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents).unwrap();
        }
        workers
    }

    #[test]
    fn worker_source_digest_matches_the_known_answer() {
        let repository = tempfile::tempdir().unwrap();
        let workers = source_fixture(repository.path());
        let assets = worker_assets(repository.path(), ENTRY).unwrap();
        assert_eq!(assets.worker_sha256, FIXTURE_SOURCE_SHA256);
        assert_eq!(
            assets.environment_lock_sha256,
            "d8c9f2728aa278ebcd33ccedf3ad309a866870ad5fb93a03526b4b7655c9e911"
        );
        assert_eq!(assets.worker_path, workers.join(ENTRY));
        assert_eq!(assets.repository, repository.path());
    }

    #[test]
    fn worker_source_digest_follows_imported_sources_but_not_tests_or_caches() {
        let repository = tempfile::tempdir().unwrap();
        let workers = source_fixture(repository.path());
        let digest = || {
            worker_assets(repository.path(), ENTRY)
                .unwrap()
                .worker_sha256
        };
        for (relative, binds) in [
            ("marklab_worker_support/protocol.py", true),
            ("marklab_worker_support/nested/deep.py", true),
            ("marklab_sibling_worker.py", true),
            ("test_marklab_entry.py", false),
            ("marklab_worker_support/__pycache__/x.py", false),
        ] {
            let path = workers.join(relative);
            let original = fs::read(&path).unwrap();
            let mut changed = original.clone();
            changed[0] ^= 1;
            fs::write(&path, changed).unwrap();
            assert_eq!(digest() != FIXTURE_SOURCE_SHA256, binds, "{relative}");
            fs::write(&path, original).unwrap();
        }
        assert_eq!(digest(), FIXTURE_SOURCE_SHA256);
        fs::remove_file(workers.join(ENTRY)).unwrap();
        let error = worker_assets(repository.path(), ENTRY).err().unwrap();
        assert!(matches!(error, CliError::Backend(message)
            if message.starts_with("required backend artifact") && message.contains(ENTRY)));
    }

    #[test]
    fn worker_timeout_includes_sending_the_request() {
        let directory = tempfile::tempdir().unwrap();
        let worker = directory.path().join("slow_reader.py");
        fs::write(
            &worker,
            "import sys, time\ntime.sleep(3)\nsys.stdin.buffer.read()\nprint('{}')\n",
        )
        .unwrap();
        let interpreter =
            marklab::backend::python_backend_interpreter(Path::new(env!("CARGO_MANIFEST_DIR")))
                .unwrap();
        let mut command = marklab::backend::python_backend_command(&interpreter, &worker).unwrap();
        let request = vec![b' '; 1024 * 1024];
        let started = Instant::now();
        let error = run_worker(&mut command, &request, 1, "test worker").unwrap_err();
        assert!(matches!(error, WorkerProcessError::Backend(message)
            if message.contains("exceeded the 1-second limit")));
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn worker_transport_preserves_bytes_and_reports_output_and_exit_failures() {
        let directory = tempfile::tempdir().unwrap();
        let worker = directory.path().join("worker.py");
        let interpreter =
            marklab::backend::python_backend_interpreter(Path::new(env!("CARGO_MANIFEST_DIR")))
                .unwrap();
        let request = vec![b'x'; 1024 * 1024];
        for (script, expected_error) in [
            ("sys.stdout.buffer.write(sys.stdin.buffer.read())", None),
            (
                "sys.stdin.buffer.read(); sys.stdout.write('x' * (16 * 1024 * 1024 + 1))",
                Some("16 MiB output limit"),
            ),
            (
                "sys.stderr.write('worker failure'); sys.exit(2)",
                Some("worker failure"),
            ),
        ] {
            fs::write(&worker, format!("import sys\n{script}\n")).unwrap();
            let mut command =
                marklab::backend::python_backend_command(&interpreter, &worker).unwrap();
            let result = run_worker(&mut command, &request, 10, "test worker");
            if let Some(expected) = expected_error {
                assert!(matches!(result, Err(WorkerProcessError::Backend(message))
                    if message.contains(expected)));
            } else {
                assert_eq!(result.unwrap(), request);
            }
        }
    }
}
