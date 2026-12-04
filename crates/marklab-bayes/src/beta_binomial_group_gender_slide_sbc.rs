use serde::{Deserialize, Serialize};

use crate::sbc::{
    numpyro_sbc_reply, nuts_sampler_row, sbc_claim_status, NumpyroSbc, SbcCalibrationPolicy,
    SbcControls, SbcReplicateRow,
};
use crate::{
    hierarchical_agreement::JAX_VERSION, BackendContract, BayesError,
    BetaBinomialGroupGenderSlideHierarchyModelIr,
    BetaBinomialGroupGenderSlideHierarchyWorkerRequest, ClaimStatus, FitState,
    HierarchicalSbcFailure, NutsSamplingSpec, SbcParameterDiagnostics, WorkerBackend,
};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "beta-binomial group/gender slide",
    request_format: "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_sbc_worker_request",
    result_format: "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_sbc_worker_result",
    maximum_simulated: 200_000_000,
    work_overflow: "beta-binomial group/gender slide SBC work overflow",
    iterations_overflow: "beta-binomial group/gender slide SBC iterations overflow",
    over_limit: "beta-binomial group/gender slide SBC exceeds trial or iteration limits",
};

#[derive(Clone, Debug, Serialize)]
pub struct BetaBinomialGroupGenderSlideSbcResourceLimits {
    pub maximum_replicates: u32,
    pub maximum_simulated_trials: u64,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: u64,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: String,
    pub source_request: BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    pub calibration: SbcCalibrationPolicy,
    pub resources: BetaBinomialGroupGenderSlideSbcResourceLimits,
}

impl NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest {
    pub fn new(
        source_request: BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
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
            || Ok(source_request.slides.iter().map(|row| row.trials).sum()),
        )?;
        Ok(Self {
            format: SBC.request_format,
            version: 1,
            backend: parts.backend,
            jax_version: JAX_VERSION,
            source_request_sha256: parts.source_request_sha256,
            source_request,
            calibration: parts.calibration,
            resources: BetaBinomialGroupGenderSlideSbcResourceLimits {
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
pub struct BetaBinomialGroupGenderSlideSbcReplicate {
    pub replicate: u32,
    pub true_intercept_log_odds: f64,
    pub true_group_log_odds_effect: f64,
    pub true_gender_log_odds_effect: f64,
    pub true_patient_log_odds_sd: f64,
    pub true_slide_concentration: f64,
    pub true_marginal_probability_difference: f64,
    pub true_patient_probability_0: f64,
    pub true_patient_random_effect_0: f64,
    pub intercept_log_odds_rank: u32,
    pub group_log_odds_effect_rank: u32,
    pub gender_log_odds_effect_rank: u32,
    pub patient_log_odds_sd_rank: u32,
    pub slide_concentration_rank: u32,
    pub marginal_probability_difference_rank: u32,
    pub patient_probability_0_rank: u32,
    pub patient_random_effect_0_rank: u32,
    pub intercept_log_odds_covered: bool,
    pub group_log_odds_effect_covered: bool,
    pub gender_log_odds_effect_covered: bool,
    pub patient_log_odds_sd_covered: bool,
    pub slide_concentration_covered: bool,
    pub marginal_probability_difference_covered: bool,
    pub patient_probability_0_covered: bool,
    pub patient_random_effect_0_covered: bool,
    pub r_hat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
    pub minimum_ebfmi: f64,
    pub divergences: u64,
    pub max_tree_depth_hits: u64,
}

impl SbcReplicateRow for BetaBinomialGroupGenderSlideSbcReplicate {
    fn replicate(&self) -> u32 {
        self.replicate
    }

    fn ranks(&self) -> Vec<(u32, bool)> {
        vec![
            (
                self.intercept_log_odds_rank,
                self.intercept_log_odds_covered,
            ),
            (
                self.group_log_odds_effect_rank,
                self.group_log_odds_effect_covered,
            ),
            (
                self.gender_log_odds_effect_rank,
                self.gender_log_odds_effect_covered,
            ),
            (
                self.patient_log_odds_sd_rank,
                self.patient_log_odds_sd_covered,
            ),
            (
                self.slide_concentration_rank,
                self.slide_concentration_covered,
            ),
            (
                self.marginal_probability_difference_rank,
                self.marginal_probability_difference_covered,
            ),
            (
                self.patient_probability_0_rank,
                self.patient_probability_0_covered,
            ),
            (
                self.patient_random_effect_0_rank,
                self.patient_random_effect_0_covered,
            ),
        ]
    }

    fn truths_valid(&self) -> bool {
        [
            self.true_intercept_log_odds,
            self.true_group_log_odds_effect,
            self.true_gender_log_odds_effect,
            self.true_patient_log_odds_sd,
            self.true_slide_concentration,
            self.true_marginal_probability_difference,
            self.true_patient_probability_0,
            self.true_patient_random_effect_0,
        ]
        .iter()
        .all(|value| value.is_finite())
            && self.true_patient_log_odds_sd > 0.0
            && self.true_slide_concentration > 0.0
            && (-1.0..1.0).contains(&self.true_marginal_probability_difference)
            && (0.0..1.0).contains(&self.true_patient_probability_0)
    }

    nuts_sampler_row!();
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BetaBinomialGroupGenderSlideSbcDiagnostics {
    pub intercept_log_odds: SbcParameterDiagnostics,
    pub group_log_odds_effect: SbcParameterDiagnostics,
    pub gender_log_odds_effect: SbcParameterDiagnostics,
    pub patient_log_odds_sd: SbcParameterDiagnostics,
    pub slide_concentration: SbcParameterDiagnostics,
    pub marginal_probability_difference: SbcParameterDiagnostics,
    pub patient_probability_0: SbcParameterDiagnostics,
    pub patient_random_effect_0: SbcParameterDiagnostics,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroBetaBinomialGroupGenderSlideSbcWorkerResult {
    format: String,
    version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub replicates: Vec<BetaBinomialGroupGenderSlideSbcReplicate>,
    pub failures: Vec<HierarchicalSbcFailure>,
    pub diagnostics: BetaBinomialGroupGenderSlideSbcDiagnostics,
}

impl NumpyroBetaBinomialGroupGenderSlideSbcWorkerResult {
    pub fn validate(
        &self,
        request: &NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest,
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
                &self.diagnostics.intercept_log_odds,
                &self.diagnostics.group_log_odds_effect,
                &self.diagnostics.gender_log_odds_effect,
                &self.diagnostics.patient_log_odds_sd,
                &self.diagnostics.slide_concentration,
                &self.diagnostics.marginal_probability_difference,
                &self.diagnostics.patient_probability_0,
                &self.diagnostics.patient_random_effect_0,
            ],
            &request.calibration,
            &request.source_request.sampling,
            &request.source_request.diagnostic_policy,
        )
    }

    pub fn into_result(
        self,
        request: NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest,
    ) -> BetaBinomialGroupGenderSlideSbcResult {
        BetaBinomialGroupGenderSlideSbcResult {
            format: "marklab.bayesian_beta_binomial_group_gender_slide_hierarchy_sbc",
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
pub struct BetaBinomialGroupGenderSlideSbcResult {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub model: BetaBinomialGroupGenderSlideHierarchyModelIr,
    pub sampling: NutsSamplingSpec,
    pub calibration: SbcCalibrationPolicy,
    pub resources: BetaBinomialGroupGenderSlideSbcResourceLimits,
    pub fit_state: FitState,
    pub replicates: Vec<BetaBinomialGroupGenderSlideSbcReplicate>,
    pub failures: Vec<HierarchicalSbcFailure>,
    pub diagnostics: BetaBinomialGroupGenderSlideSbcDiagnostics,
    pub claim_status: ClaimStatus,
    pub request_sha256: String,
}
