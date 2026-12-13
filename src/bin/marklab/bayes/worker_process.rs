use std::path::Path;

use crate::worker_process::{self, WorkerBackend, WorkerEnvironment};

use marklab_bayes::{BackendContract, BayesError};
use serde::{de::DeserializeOwned, Serialize};

use super::{
    super::exclusive_json_output::{publish_pretty_json, ExclusiveJsonOutputError},
    CliError,
};

/// The environment-lock and worker-source digests every request binds, so a result can be
/// traced to the exact backend that produced it.
pub(crate) use worker_process::{worker_assets as worker_identity, WorkerAssets as WorkerIdentity};

/// The Bayesian workers' runner: PyMC/PyTensor share the compilation cache.
const EXTERNAL_BACKEND: WorkerBackend = WorkerBackend {
    label: "external backend worker",
    environment: WorkerEnvironment::PyTensorCache,
};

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
        self.execute_at(repository, worker_file_name, validate)
    }

    /// A direct fit keeps the same repository used to identify the worker for its request.
    pub(super) fn publish_fit<Response: DeserializeOwned, Fit: Serialize>(
        self,
        repository: &Path,
        worker_file_name: &str,
        out: &Path,
        validate: impl FnOnce(&Response, &Request, &str) -> Result<(), BayesError>,
        into_fit: impl FnOnce(Response, Request, InputIdentity) -> Fit,
    ) -> Result<(), CliError> {
        let response = self.execute_at(repository, worker_file_name, validate)?;
        publish_json(out, &into_fit(response, self.request, self.input_identity))
    }

    fn execute_at<Response: DeserializeOwned>(
        &self,
        repository: &Path,
        worker_file_name: &str,
        validate: impl FnOnce(&Response, &Request, &str) -> Result<(), BayesError>,
    ) -> Result<Response, CliError> {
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
    pub(crate) fn contract(&self, name: &'static str, version: &'static str) -> BackendContract {
        BackendContract::new(
            name,
            version,
            self.environment_lock_sha256.clone(),
            self.worker_sha256.clone(),
        )
    }
}

pub(crate) fn run_worker(
    repository: &Path,
    worker_file_name: &str,
    request: &[u8],
    timeout_seconds: u64,
) -> Result<Vec<u8>, CliError> {
    let worker = repository.join("workers/python").join(worker_file_name);
    worker_process::run_python_worker(
        repository,
        &worker,
        request,
        timeout_seconds,
        EXTERNAL_BACKEND,
    )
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
