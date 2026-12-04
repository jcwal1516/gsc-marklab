use serde::{Deserialize, Serialize};

use crate::sbc::{
    numpyro_sbc_reply, nuts_sampler_row, sbc_claim_status, NumpyroSbc, SbcCalibrationPolicy,
    SbcControls, SbcReplicateRow,
};
use crate::{
    hierarchical_agreement::JAX_VERSION, BackendContract, BayesError, BetaBinomialHierarchyModelIr,
    BetaBinomialHierarchyWorkerRequest, ClaimStatus, FitState, HierarchicalSbcFailure,
    NutsSamplingSpec, SbcParameterDiagnostics, WorkerBackend,
};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "beta-binomial",
    request_format: "marklab.numpyro_beta_binomial_hierarchy_sbc_worker_request",
    result_format: "marklab.numpyro_beta_binomial_hierarchy_sbc_worker_result",
    maximum_simulated: 200_000_000,
    work_overflow: "beta-binomial SBC work overflow",
    iterations_overflow: "beta-binomial SBC iterations overflow",
    over_limit: "beta-binomial SBC exceeds trial or iteration limits",
};

#[derive(Clone, Debug, Serialize)]
pub struct BetaBinomialSbcResourceLimits {
    pub maximum_replicates: u32,
    pub maximum_simulated_trials: u64,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: u64,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct NumpyroBetaBinomialSbcWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: String,
    pub source_request: BetaBinomialHierarchyWorkerRequest,
    pub calibration: SbcCalibrationPolicy,
    pub resources: BetaBinomialSbcResourceLimits,
}

impl NumpyroBetaBinomialSbcWorkerRequest {
    pub fn new(
        source_request: BetaBinomialHierarchyWorkerRequest,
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
            || Ok(source_request.patients.iter().map(|row| row.trials).sum()),
        )?;
        Ok(Self {
            format: SBC.request_format,
            version: 1,
            backend: parts.backend,
            jax_version: JAX_VERSION,
            source_request_sha256: parts.source_request_sha256,
            source_request,
            calibration: parts.calibration,
            resources: BetaBinomialSbcResourceLimits {
                maximum_replicates: 100,
                maximum_simulated_trials: SBC.maximum_simulated,
                maximum_total_iterations: parts.maximum_total_iterations,
                maximum_output_bytes: 2 * 1_048_576,
                timeout_seconds,
            },
        })
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BetaBinomialSbcReplicate {
    pub replicate: u32,
    pub true_population_probability: f64,
    pub true_concentration: f64,
    pub true_patient_probability_0: f64,
    pub population_probability_rank: u32,
    pub concentration_rank: u32,
    pub patient_probability_0_rank: u32,
    pub population_probability_covered: bool,
    pub concentration_covered: bool,
    pub patient_probability_0_covered: bool,
    pub r_hat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
    pub minimum_ebfmi: f64,
    pub divergences: u64,
    pub max_tree_depth_hits: u64,
}

impl SbcReplicateRow for BetaBinomialSbcReplicate {
    fn replicate(&self) -> u32 {
        self.replicate
    }

    fn ranks(&self) -> Vec<(u32, bool)> {
        vec![
            (
                self.population_probability_rank,
                self.population_probability_covered,
            ),
            (self.concentration_rank, self.concentration_covered),
            (
                self.patient_probability_0_rank,
                self.patient_probability_0_covered,
            ),
        ]
    }

    fn truths_valid(&self) -> bool {
        [
            self.true_population_probability,
            self.true_concentration,
            self.true_patient_probability_0,
        ]
        .iter()
        .all(|value| value.is_finite())
            && (0.0..1.0).contains(&self.true_population_probability)
            && self.true_concentration > 0.0
            && (0.0..1.0).contains(&self.true_patient_probability_0)
    }

    nuts_sampler_row!();
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BetaBinomialSbcDiagnostics {
    pub population_probability: SbcParameterDiagnostics,
    pub concentration: SbcParameterDiagnostics,
    pub patient_probability_0: SbcParameterDiagnostics,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroBetaBinomialSbcWorkerResult {
    format: String,
    version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub replicates: Vec<BetaBinomialSbcReplicate>,
    pub failures: Vec<HierarchicalSbcFailure>,
    pub diagnostics: BetaBinomialSbcDiagnostics,
}

impl NumpyroBetaBinomialSbcWorkerResult {
    pub fn validate(
        &self,
        request: &NumpyroBetaBinomialSbcWorkerRequest,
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
                &self.diagnostics.population_probability,
                &self.diagnostics.concentration,
                &self.diagnostics.patient_probability_0,
            ],
            &request.calibration,
            &request.source_request.sampling,
            &request.source_request.diagnostic_policy,
        )
    }

    pub fn into_result(
        self,
        request: NumpyroBetaBinomialSbcWorkerRequest,
    ) -> BetaBinomialSbcResult {
        BetaBinomialSbcResult {
            format: "marklab.bayesian_beta_binomial_hierarchy_sbc",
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
pub struct BetaBinomialSbcResult {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub model: BetaBinomialHierarchyModelIr,
    pub sampling: NutsSamplingSpec,
    pub calibration: SbcCalibrationPolicy,
    pub resources: BetaBinomialSbcResourceLimits,
    pub fit_state: FitState,
    pub replicates: Vec<BetaBinomialSbcReplicate>,
    pub failures: Vec<HierarchicalSbcFailure>,
    pub diagnostics: BetaBinomialSbcDiagnostics,
    pub claim_status: ClaimStatus,
    pub request_sha256: String,
}
