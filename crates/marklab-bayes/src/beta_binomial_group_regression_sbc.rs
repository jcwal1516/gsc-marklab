use serde::{Deserialize, Serialize};

use crate::sbc::{
    nuts_sampler_row, scalar_sbc_diagnostics, source_sbc_request, source_sbc_result, NumpyroSbc,
    SbcReplicateRow,
};
use crate::{BetaBinomialGroupRegressionModelIr, BetaBinomialGroupRegressionWorkerRequest};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "beta-binomial group",
    request_format: "marklab.numpyro_beta_binomial_group_regression_sbc_worker_request",
    result_format: "marklab.numpyro_beta_binomial_group_regression_sbc_worker_result",
    maximum_simulated: 200_000_000,
    work_overflow: "beta-binomial group SBC work overflow",
    iterations_overflow: "beta-binomial group SBC iterations overflow",
    over_limit: "beta-binomial group SBC exceeds trial or iteration limits",
};

source_sbc_request! {
    spec: SBC,
    request: NumpyroBetaBinomialGroupSbcWorkerRequest,
    source: BetaBinomialGroupRegressionWorkerRequest,
    resources: BetaBinomialGroupSbcResourceLimits,
    maximum_simulated_trials: |source| Ok(source.patients.iter().map(|row| row.trials).sum()),
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BetaBinomialGroupSbcReplicate {
    pub replicate: u32,
    pub true_intercept_log_odds: f64,
    pub true_group_log_odds_effect: f64,
    pub true_concentration: f64,
    pub true_probability_difference: f64,
    pub true_patient_probability_0: f64,
    pub intercept_log_odds_rank: u32,
    pub group_log_odds_effect_rank: u32,
    pub concentration_rank: u32,
    pub probability_difference_rank: u32,
    pub patient_probability_0_rank: u32,
    pub intercept_log_odds_covered: bool,
    pub group_log_odds_effect_covered: bool,
    pub concentration_covered: bool,
    pub probability_difference_covered: bool,
    pub patient_probability_0_covered: bool,
    pub r_hat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
    pub minimum_ebfmi: f64,
    pub divergences: u64,
    pub max_tree_depth_hits: u64,
}

impl SbcReplicateRow for BetaBinomialGroupSbcReplicate {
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
            (self.concentration_rank, self.concentration_covered),
            (
                self.probability_difference_rank,
                self.probability_difference_covered,
            ),
            (
                self.patient_probability_0_rank,
                self.patient_probability_0_covered,
            ),
        ]
    }

    fn truths_valid(&self) -> bool {
        [
            self.true_intercept_log_odds,
            self.true_group_log_odds_effect,
            self.true_concentration,
            self.true_probability_difference,
            self.true_patient_probability_0,
        ]
        .iter()
        .all(|value| value.is_finite())
            && self.true_concentration > 0.0
            && (-1.0..1.0).contains(&self.true_probability_difference)
            && (0.0..1.0).contains(&self.true_patient_probability_0)
    }

    nuts_sampler_row!();
}

scalar_sbc_diagnostics! {
    spec: SBC,
    request: NumpyroBetaBinomialGroupSbcWorkerRequest,
    reply: NumpyroBetaBinomialGroupSbcWorkerResult,
    diagnostics: BetaBinomialGroupSbcDiagnostics {
        intercept_log_odds,
        group_log_odds_effect,
        concentration,
        probability_difference,
        patient_probability_0,
    }
}

source_sbc_result! {
    request: NumpyroBetaBinomialGroupSbcWorkerRequest,
    reply: NumpyroBetaBinomialGroupSbcWorkerResult,
    result: BetaBinomialGroupSbcResult,
    format: "marklab.bayesian_beta_binomial_group_regression_sbc",
    model: BetaBinomialGroupRegressionModelIr,
    resources: BetaBinomialGroupSbcResourceLimits,
    replicate: BetaBinomialGroupSbcReplicate,
    diagnostics: BetaBinomialGroupSbcDiagnostics,
}
