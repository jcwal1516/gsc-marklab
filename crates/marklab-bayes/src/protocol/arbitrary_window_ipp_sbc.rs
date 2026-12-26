use crate::backend_versions::JAX_VERSION;
use crate::sbc::RankSummary;
use crate::{BackendContract, BayesError, InhomogeneousPoissonFitWorkerRequest, WorkerBackend};
use marklab_core::backend::ClaimStatus;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Serialize)]
pub struct SbcRequest<'a> {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: &'a str,
    pub source_request: &'a InhomogeneousPoissonFitWorkerRequest,
    pub replicates: u32,
    pub maximum_generated_count: u64,
    pub maximum_total_work: u64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationSummary {
    replicates: usize,
    posterior_draws_per_replicate: u32,
    normalized_mean_rank: f64,
    coverage_90: f64,
    accepted: bool,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SbcReplicate {
    replicate: u32,
    true_intercept: f64,
    true_coefficient: f64,
    true_total_expected_count: f64,
    realized_total_count: u64,
    intercept_rank: u32,
    coefficient_rank: u32,
    total_expected_count_rank: u32,
    intercept_covered_90: bool,
    coefficient_covered_90: bool,
    total_expected_count_covered_90: bool,
    r_hat: f64,
    divergences: u64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SbcFailure {
    replicate: u32,
    reason: String,
    true_total_expected_count: Option<f64>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SbcResult {
    format: String,
    version: u32,
    backend: WorkerBackend,
    jax_version: String,
    request_sha256: String,
    source_request_sha256: String,
    requested_replicates: usize,
    completed_replicates: usize,
    failed_replicates: usize,
    replicates: Vec<SbcReplicate>,
    failures: Vec<SbcFailure>,
    calibration: BTreeMap<String, CalibrationSummary>,
    calibration_status: String,
    total_work: u64,
    maximum_generated_count: u64,
    claim_status: ClaimStatus,
}

impl SbcReplicate {
    /// In the order of the keys of `SbcResult::calibration`.
    fn ranks(&self) -> [(u32, bool); 3] {
        [
            (self.coefficient_rank, self.coefficient_covered_90),
            (self.intercept_rank, self.intercept_covered_90),
            (
                self.total_expected_count_rank,
                self.total_expected_count_covered_90,
            ),
        ]
    }
}

impl SbcResult {
    pub fn validate(
        &self,
        request: &SbcRequest<'_>,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let source = request.source_request;
        let posterior_draws = source.sampling.chains * source.sampling.draws_per_chain;
        let work = u64::from(request.replicates)
            * source.sampling.total_iterations()
            * source.quadrature.len() as u64;
        let calibration_matches = |(index, value): (usize, &CalibrationSummary)| {
            let ranks = self.replicates.iter().map(|row| row.ranks()[index]);
            value.replicates == self.completed_replicates
                && value.posterior_draws_per_replicate == posterior_draws
                && RankSummary::new(ranks, posterior_draws, 1).is_some_and(|expected| {
                    expected.matches(value.coverage_90, value.normalized_mean_rank)
                })
                && value.accepted
                    == ((0.25..=0.75).contains(&value.normalized_mean_rank)
                        && (0.65..=1.0).contains(&value.coverage_90))
        };
        let quantities = ["coefficient", "intercept", "total_expected_count"];
        let calibration_valid = self.calibration.keys().eq(quantities)
            && self
                .calibration
                .values()
                .enumerate()
                .all(calibration_matches);
        let replicates_valid = self.replicates.iter().all(|value| {
            [
                value.true_intercept,
                value.true_coefficient,
                value.true_total_expected_count,
                value.r_hat,
            ]
            .into_iter()
            .all(f64::is_finite)
                && value.true_total_expected_count > 0.0
        });
        let failures_valid = self.failures.iter().all(|value| {
            matches!(
                value.reason.as_str(),
                "generated_count_resource_ceiling"
                    | "realized_count_resource_ceiling"
                    | "non_finite_posterior"
            ) && value
                .true_total_expected_count
                .is_none_or(|count| count.is_finite() && count > 0.0)
        });
        let completed = self.replicates.iter().map(|row| row.replicate);
        let failed = self.failures.iter().map(|row| row.replicate);
        let dispositions = completed.chain(failed).collect::<BTreeSet<_>>();
        let accepted = self.failures.is_empty()
            && self.calibration.values().all(|value| value.accepted)
            && self
                .replicates
                .iter()
                .all(|value| value.divergences == 0 && value.r_hat <= 1.05);
        let status = if accepted { "accepted" } else { "not_accepted" };
        if self.format != "marklab.arbitrary_window_ipp_sbc"
            || self.version != 1
            || !self.backend.matches(&request.backend)
            || self.jax_version != JAX_VERSION
            || self.request_sha256 != request_sha256
            || self.source_request_sha256 != request.source_request_sha256
            || self.requested_replicates != request.replicates as usize
            || self.completed_replicates != self.replicates.len()
            || self.failed_replicates != self.failures.len()
            || self.completed_replicates + self.failed_replicates != self.requested_replicates
            || !dispositions.into_iter().eq(0..request.replicates)
            || !calibration_valid
            || !replicates_valid
            || !failures_valid
            || self.total_work != work
            || self.total_work > request.maximum_total_work
            || self.maximum_generated_count != request.maximum_generated_count
            || self.calibration_status != status
            || self.claim_status != ClaimStatus::SyntheticPriorGenerativeCalibrationOnly
        {
            return Err(BayesError::WorkerContract(
                "weighted IPP SBC identity, bounds, or calibration contract differs".into(),
            ));
        }
        Ok(())
    }
}
