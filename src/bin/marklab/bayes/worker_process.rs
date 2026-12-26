use std::path::Path;

use crate::{
    exclusive_json_output,
    worker_process::{self, WorkerBackend, WorkerEnvironment},
};

use marklab_bayes::{BackendContract, BayesError};
use serde::{de::DeserializeOwned, Serialize};

use super::CliError;

pub(crate) use worker_process::{worker_assets as worker_identity, WorkerAssets as WorkerIdentity};

const EXTERNAL_BACKEND: WorkerBackend = WorkerBackend {
    label: "external backend worker",
    environment: WorkerEnvironment::PyTensorCache,
};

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

    pub(crate) fn execute_worker<Response: DeserializeOwned>(
        &self,
        worker_file_name: &str,
        validate: impl FnOnce(&Response, &Request, &str) -> Result<(), BayesError>,
    ) -> Result<Response, CliError> {
        let repository = &marklab::backend::python_backend_assets_root()?;
        self.execute_at(repository, worker_file_name, validate)
    }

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
        let result = call_worker_at(
            repository,
            worker_file_name,
            &self.request_bytes,
            self.timeout_seconds,
        )?;
        validate(&result, &self.request, &self.request_sha256)?;
        Ok(result)
    }
}

impl WorkerIdentity {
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

pub(super) fn call_worker<Response: DeserializeOwned>(
    worker_file_name: &str,
    request_bytes: &[u8],
    timeout_seconds: u64,
) -> Result<Response, CliError> {
    let repository = marklab::backend::python_backend_assets_root()?;
    call_worker_at(
        &repository,
        worker_file_name,
        request_bytes,
        timeout_seconds,
    )
}

pub(super) fn call_worker_at<Response: DeserializeOwned>(
    repository: &Path,
    worker_file_name: &str,
    request_bytes: &[u8],
    timeout_seconds: u64,
) -> Result<Response, CliError> {
    let response = run_worker(repository, worker_file_name, request_bytes, timeout_seconds)?;
    Ok(serde_json::from_slice(&response)?)
}

pub(super) fn exchange<Response: DeserializeOwned>(
    repository: &Path,
    worker_file_name: &str,
    request: &impl Serialize,
    timeout_seconds: u64,
) -> Result<(Response, String), CliError> {
    let request_bytes = serde_json::to_vec(request)?;
    let response = call_worker_at(
        repository,
        worker_file_name,
        &request_bytes,
        timeout_seconds,
    )?;
    Ok((response, marklab_bayes::sha256_hex(&request_bytes)))
}

pub(crate) fn publish_json(path: &Path, result: &impl Serialize) -> Result<(), CliError> {
    exclusive_json_output::publish_json(path, result, "bayes")
}
