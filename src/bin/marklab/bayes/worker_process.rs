use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::worker_process::{self, WorkerProcessError};

use marklab_bayes::{backend_versions::PYTHON_VERSION, BackendContract, BayesError};
use serde::{de::DeserializeOwned, Serialize};

use super::{
    super::exclusive_json_output::{publish_pretty_json, ExclusiveJsonOutputError},
    CliError,
};

/// SHA-256 digests of the worker environment lock and of one worker script, which every
/// request binds so a result can be traced to the exact backend that produced it.
pub(crate) struct WorkerIdentity {
    pub(crate) environment_lock_sha256: String,
    pub(crate) worker_sha256: String,
}

/// A validated worker request with the exact bytes, and their digest, sent to the worker.
pub(crate) struct Prepared<Request, InputIdentity> {
    pub(crate) request: Request,
    pub(crate) request_bytes: Vec<u8>,
    pub(crate) request_sha256: String,
    pub(crate) input_identity: InputIdentity,
    pub(crate) timeout_seconds: u64,
}

impl<Request: Serialize, InputIdentity> Prepared<Request, InputIdentity> {
    /// Serialize `request` once, so the bytes that are hashed are the bytes that are sent.
    pub(crate) fn new(
        request: Request,
        input_identity: InputIdentity,
        timeout_seconds: u64,
    ) -> Result<Self, CliError> {
        let request_bytes = serde_json::to_vec(&request)?;
        let request_sha256 = marklab_bayes::sha256_hex(&request_bytes);
        Ok(Self {
            request,
            request_bytes,
            request_sha256,
            input_identity,
            timeout_seconds,
        })
    }

    /// Run the static worker on the prepared bytes and return its result once `validate`
    /// accepts it for this request and digest.
    pub(crate) fn execute_worker<Response: DeserializeOwned>(
        &self,
        worker_file_name: &str,
        validate: impl FnOnce(&Response, &Request, &str) -> Result<(), BayesError>,
    ) -> Result<Response, CliError> {
        let repository = &marklab::backend::python_backend_assets_root()?;
        let result_bytes = run_worker(
            repository,
            worker_file_name,
            &self.request_bytes,
            self.timeout_seconds,
        )?;
        let result: Response = serde_json::from_slice(&result_bytes)?;
        validate(&result, &self.request, &self.request_sha256)?;
        Ok(result)
    }
}

impl WorkerIdentity {
    /// The backend contract a request binds for the `name` backend at `version`.
    pub(crate) fn contract(self, name: &'static str, version: &'static str) -> BackendContract {
        BackendContract {
            name,
            version,
            python_version: PYTHON_VERSION,
            environment_lock_sha256: self.environment_lock_sha256,
            worker_sha256: self.worker_sha256,
        }
    }
}

/// As [`worker_identity`], but refuse a lock or worker source that is not a regular file of
/// at most `maximum_bytes`, reporting `invalid_message`.
pub(crate) fn bounded_worker_identity(
    repository: &Path,
    worker_file_name: &str,
    maximum_bytes: u64,
    invalid_message: &str,
) -> Result<WorkerIdentity, CliError> {
    let directory = repository.join("workers/python");
    let digest = |file_name: &str| {
        crate::input_file::read_regular_file(
            &directory.join(file_name),
            maximum_bytes,
            invalid_message,
        )
        .map(|bytes| marklab_bayes::sha256_hex(&bytes))
    };
    Ok(WorkerIdentity {
        environment_lock_sha256: digest("uv.lock")?,
        worker_sha256: digest(worker_file_name)?,
    })
}

pub(crate) fn worker_identity(
    repository: &Path,
    worker_file_name: &str,
) -> Result<WorkerIdentity, CliError> {
    let directory = repository.join("workers/python");
    let digest = |path: PathBuf| {
        fs::read(&path)
            .map(|bytes| marklab_bayes::sha256_hex(&bytes))
            .map_err(|source| CliError::Io { path, source })
    };
    Ok(WorkerIdentity {
        environment_lock_sha256: digest(directory.join("uv.lock"))?,
        worker_sha256: digest(directory.join(worker_file_name))?,
    })
}

pub(crate) fn run_worker(
    repository: &Path,
    worker_file_name: &str,
    request: &[u8],
    timeout_seconds: u64,
) -> Result<Vec<u8>, CliError> {
    if std::env::var_os("MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION").is_some() {
        return Err(CliError::Backend(
            "external backend execution is disabled by MARKLAB_DISABLE_EXTERNAL_BACKEND_EXECUTION"
                .into(),
        ));
    }
    let interpreter = marklab::backend::python_backend_interpreter(repository)?;
    let worker = repository.join("workers/python").join(worker_file_name);
    if !worker.is_file() {
        return Err(CliError::Backend(format!(
            "static worker is missing at {}",
            worker.display()
        )));
    }
    let cache = marklab::backend::python_backend_cache(repository)?;
    fs::create_dir_all(&cache).map_err(|source| CliError::Io {
        path: cache.clone(),
        source,
    })?;
    let mut command = marklab::backend::python_backend_command(&interpreter, &worker)?;
    if worker_file_name == "marklab_scipy_projected_variograms_worker.py" {
        let executable = std::env::current_exe().map_err(|source| CliError::Io {
            path: "current executable".into(),
            source,
        })?;
        command.env("MARKLAB_PROJECTED_VARIOGRAM_EXECUTABLE", executable);
    }
    command.env(
        "PYTENSOR_FLAGS",
        format!("base_compiledir={}", cache.display()),
    );
    worker_process::run_worker(
        &mut command,
        request,
        timeout_seconds,
        "external backend worker",
    )
    .map_err(|error| match error {
        WorkerProcessError::Io { path, source } => CliError::Io { path, source },
        WorkerProcessError::Backend(message) => CliError::Backend(message),
    })
}

pub(crate) fn publish_json(path: &Path, result: &impl Serialize) -> Result<(), CliError> {
    publish_pretty_json(path, result, "bayes").map_err(|error| match error {
        ExclusiveJsonOutputError::OutputExists => {
            CliError::Input(format!("output already exists: {}", path.display()))
        }
        ExclusiveJsonOutputError::OutputMustNameFile => {
            CliError::Input("output must name a file".into())
        }
        ExclusiveJsonOutputError::Io { path, source } => CliError::Io { path, source },
        ExclusiveJsonOutputError::Json(error) => CliError::Json(error),
    })
}
