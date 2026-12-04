use serde::{Deserialize, Serialize};

use crate::sbc::{
    numpyro_sbc_reply, nuts_sampler_row, sbc_claim_status, NumpyroSbc, SbcCalibrationPolicy,
    SbcControls, SbcReplicateRow,
};
use crate::{
    hierarchical_agreement::JAX_VERSION, BackendContract, BayesError, ClaimStatus, FitState,
    HierarchicalSbcFailure, NutsSamplingSpec, SbcParameterDiagnostics, StudentTHierarchyModelIr,
    StudentTHierarchyWorkerRequest, WorkerBackend,
};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "Student-t",
    request_format: "marklab.numpyro_student_t_hierarchy_sbc_worker_request",
    result_format: "marklab.numpyro_student_t_hierarchy_sbc_worker_result",
    maximum_simulated: 10_000_000,
    work_overflow: "Student-t SBC work overflow",
    iterations_overflow: "Student-t SBC iterations overflow",
    over_limit: "Student-t SBC exceeds observation or iteration limits",
};

#[derive(Clone, Debug, Serialize)]
pub struct StudentTSbcResourceLimits {
    pub maximum_replicates: u32,
    pub maximum_simulated_observations: u64,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: u64,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct NumpyroStudentTSbcWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: String,
    pub source_request: StudentTHierarchyWorkerRequest,
    pub calibration: SbcCalibrationPolicy,
    pub resources: StudentTSbcResourceLimits,
}

impl NumpyroStudentTSbcWorkerRequest {
    pub fn new(
        source_request: StudentTHierarchyWorkerRequest,
        controls: SbcControls,
        environment_lock_sha256: String,
        worker_sha256: String,
        timeout_seconds: u64,
    ) -> Result<Self, BayesError> {
        let parts = SBC.request(
            &source_request,
            &source_request.sampling,
            controls,
            environment_lock_sha256,
            worker_sha256,
            timeout_seconds,
            || Ok(source_request.observation_count() as u64),
        )?;
        Ok(Self {
            format: SBC.request_format,
            version: 1,
            backend: parts.backend,
            jax_version: JAX_VERSION,
            source_request_sha256: parts.source_request_sha256,
            source_request,
            calibration: parts.calibration,
            resources: StudentTSbcResourceLimits {
                maximum_replicates: 100,
                maximum_simulated_observations: SBC.maximum_simulated,
                maximum_total_iterations: parts.maximum_total_iterations,
                maximum_output_bytes: 2 * 1_048_576,
                timeout_seconds,
            },
        })
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StudentTSbcReplicate {
    pub replicate: u32,
    pub true_global_mean: f64,
    pub true_between_patient_sd: f64,
    pub true_observation_sd: f64,
    pub true_degrees_of_freedom: f64,
    pub global_mean_rank: u32,
    pub between_patient_sd_rank: u32,
    pub observation_sd_rank: u32,
    pub degrees_of_freedom_rank: u32,
    pub global_mean_covered: bool,
    pub between_patient_sd_covered: bool,
    pub observation_sd_covered: bool,
    pub degrees_of_freedom_covered: bool,
    pub r_hat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
    pub minimum_ebfmi: f64,
    pub divergences: u64,
    pub max_tree_depth_hits: u64,
}

impl SbcReplicateRow for StudentTSbcReplicate {
    fn replicate(&self) -> u32 {
        self.replicate
    }

    fn ranks(&self) -> Vec<(u32, bool)> {
        vec![
            (self.global_mean_rank, self.global_mean_covered),
            (
                self.between_patient_sd_rank,
                self.between_patient_sd_covered,
            ),
            (self.observation_sd_rank, self.observation_sd_covered),
            (
                self.degrees_of_freedom_rank,
                self.degrees_of_freedom_covered,
            ),
        ]
    }

    fn truths_valid(&self) -> bool {
        [
            self.true_global_mean,
            self.true_between_patient_sd,
            self.true_observation_sd,
            self.true_degrees_of_freedom,
        ]
        .iter()
        .all(|value| value.is_finite())
            && self.true_between_patient_sd > 0.0
            && self.true_observation_sd > 0.0
            && self.true_degrees_of_freedom > 2.0
    }

    nuts_sampler_row!();
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StudentTSbcDiagnostics {
    pub global_mean: SbcParameterDiagnostics,
    pub between_patient_sd: SbcParameterDiagnostics,
    pub observation_sd: SbcParameterDiagnostics,
    pub degrees_of_freedom: SbcParameterDiagnostics,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroStudentTSbcWorkerResult {
    format: String,
    version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub replicates: Vec<StudentTSbcReplicate>,
    pub failures: Vec<HierarchicalSbcFailure>,
    pub diagnostics: StudentTSbcDiagnostics,
}

impl NumpyroStudentTSbcWorkerResult {
    pub fn validate(
        &self,
        request: &NumpyroStudentTSbcWorkerRequest,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let reply = numpyro_sbc_reply!(self);
        SBC.check_identity(
            &reply,
            &request.backend,
            request_sha256,
            request.calibration.replicates,
        )?;
        SBC.check_rows(
            &reply,
            &[
                &self.diagnostics.global_mean,
                &self.diagnostics.between_patient_sd,
                &self.diagnostics.observation_sd,
                &self.diagnostics.degrees_of_freedom,
            ],
            &request.calibration,
            &request.source_request.sampling,
            &request.source_request.diagnostic_policy,
        )
    }

    pub fn into_result(self, request: NumpyroStudentTSbcWorkerRequest) -> StudentTSbcResult {
        StudentTSbcResult {
            format: "marklab.bayesian_student_t_hierarchy_sbc",
            version: 1,
            backend: self.backend,
            jax_version: self.jax_version,
            model: request.source_request.model,
            sampling: request.source_request.sampling,
            calibration: request.calibration,
            resources: request.resources,
            fit_state: self.fit_state,
            replicates: self.replicates,
            failures: self.failures,
            diagnostics: self.diagnostics,
            claim_status: sbc_claim_status(self.fit_state),
            request_sha256: self.request_sha256,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct StudentTSbcResult {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub model: StudentTHierarchyModelIr,
    pub sampling: NutsSamplingSpec,
    pub calibration: SbcCalibrationPolicy,
    pub resources: StudentTSbcResourceLimits,
    pub fit_state: FitState,
    pub replicates: Vec<StudentTSbcReplicate>,
    pub failures: Vec<HierarchicalSbcFailure>,
    pub diagnostics: StudentTSbcDiagnostics,
    pub claim_status: ClaimStatus,
    pub request_sha256: String,
}
