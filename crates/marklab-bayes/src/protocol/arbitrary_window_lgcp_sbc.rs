//! Calibration of the gridded LGCP that approximates an exact-window LGCP. The worker runs the
//! gridded calibration and adds the identity of the exact window.

use super::arbitrary_window_lgcp_fit::{InputIdentity, WorkerRequest as FitRequest};
use crate::backend_versions::JAX_VERSION;
use crate::model::numpyro_contract;
use crate::{
    BackendContract, BayesError, ClaimStatus, FitState, GriddedLgcpSbcCalibrationPolicy,
    GriddedLgcpSbcDiagnostics, GriddedLgcpSbcReplicate, GriddedLgcpSbcResourceLimits,
    NumpyroGriddedLgcpSbcWorkerRequest, NumpyroGriddedLgcpSbcWorkerResult, NutsSamplingSpec,
    SbcControls, SbcFailure, WorkerBackend,
};
use marklab_core::vocabulary::StatisticalUnit;
use serde::{Deserialize, Serialize};

#[derive(Serialize)]
pub struct WorkerRequest<'a> {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub source_backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: &'a str,
    pub source_request: &'a FitRequest,
    pub source_sbc_request_sha256: String,
    pub source_sbc_request: NumpyroGriddedLgcpSbcWorkerRequest,
}

impl<'a> WorkerRequest<'a> {
    /// `source_worker_sha256` is the digest of the gridded calibration worker.
    pub fn new(
        fit: &'a FitRequest,
        fit_request_sha256: &'a str,
        controls: SbcControls,
        environment_lock_sha256: String,
        worker_sha256: String,
        source_worker_sha256: String,
        timeout_seconds: u64,
    ) -> Result<Self, BayesError> {
        let source_sbc_request = NumpyroGriddedLgcpSbcWorkerRequest::new(
            fit.source_request.clone(),
            controls,
            environment_lock_sha256.clone(),
            source_worker_sha256,
            timeout_seconds,
        )?;
        Ok(Self {
            format: "marklab.numpyro_arbitrary_window_lgcp_sbc_request",
            version: 1,
            backend: numpyro_contract(environment_lock_sha256, worker_sha256),
            source_backend: source_sbc_request.backend.clone(),
            jax_version: JAX_VERSION,
            source_request_sha256: fit_request_sha256,
            source_request: fit,
            source_sbc_request_sha256: crate::json_sha256(&source_sbc_request)?,
            source_sbc_request,
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResult {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub input: InputIdentity,
    pub covariance_sha256: String,
    pub physical_latent_node_id: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub source_sbc_request_sha256: String,
    pub source_result: NumpyroGriddedLgcpSbcWorkerResult,
}

#[derive(Debug, Serialize)]
pub struct SbcResult {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub source_backend: WorkerBackend,
    pub jax_version: String,
    pub input: InputIdentity,
    pub covariance_sha256: String,
    pub physical_latent_node_id: String,
    pub sampling: NutsSamplingSpec,
    pub calibration: GriddedLgcpSbcCalibrationPolicy,
    pub resources: GriddedLgcpSbcResourceLimits,
    pub fit_state: FitState,
    pub replicates: Vec<GriddedLgcpSbcReplicate>,
    pub failures: Vec<SbcFailure>,
    pub diagnostics: GriddedLgcpSbcDiagnostics,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub source_sbc_request_sha256: String,
    pub statistical_unit: StatisticalUnit,
    pub claim_status: ClaimStatus,
}

impl WorkerResult {
    pub fn validate(
        &self,
        request: &WorkerRequest<'_>,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let gridded = &request.source_sbc_request;
        let latent_index = gridded.calibration.latent_cell_index as usize;
        if self.format != "marklab.numpyro_arbitrary_window_lgcp_sbc_result"
            || self.version != 1
            || !self.backend.matches(&request.backend)
            || self.jax_version != JAX_VERSION
            || self.input != request.source_request.input
            || self.covariance_sha256 != request.source_request.covariance_sha256
            || self.physical_latent_node_id != request.source_request.nodes[latent_index].node_id
            || self.request_sha256 != request_sha256
            || self.source_request_sha256 != request.source_request_sha256
            || self.source_sbc_request_sha256 != request.source_sbc_request_sha256
        {
            return Err(BayesError::WorkerContract(
                "NumPyro arbitrary-window LGCP SBC outer identity differs".into(),
            ));
        }
        self.source_result
            .validate(gridded, &request.source_sbc_request_sha256)
    }

    pub fn into_result(self, request: WorkerRequest<'_>) -> SbcResult {
        let source = self.source_result.into_result(request.source_sbc_request);
        SbcResult {
            format: "marklab.arbitrary_window_lgcp_sbc",
            version: 1,
            backend: self.backend,
            source_backend: source.backend,
            jax_version: self.jax_version,
            input: self.input,
            covariance_sha256: self.covariance_sha256,
            physical_latent_node_id: self.physical_latent_node_id,
            sampling: source.sampling,
            calibration: source.calibration,
            resources: source.resources,
            fit_state: source.fit_state,
            replicates: source.replicates,
            failures: source.failures,
            diagnostics: source.diagnostics,
            request_sha256: self.request_sha256,
            source_request_sha256: self.source_request_sha256,
            source_sbc_request_sha256: self.source_sbc_request_sha256,
            statistical_unit: StatisticalUnit::PriorGenerativePointPattern,
            claim_status: source.claim_status,
        }
    }
}
