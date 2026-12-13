use serde::{Deserialize, Serialize};

use crate::sbc::{
    nuts_sampler_row, scalar_sbc_diagnostics, source_sbc_request, source_sbc_result, NumpyroSbc,
    SbcReplicateRow,
};
use crate::{
    BetaBinomialGroupGenderSlideHierarchyModelIr,
    BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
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

source_sbc_request! {
    spec: SBC,
    request: NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest,
    source: BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    resources: BetaBinomialGroupGenderSlideSbcResourceLimits,
    maximum_simulated_trials: |source| Ok(source.slides.iter().map(|row| row.trials).sum()),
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

scalar_sbc_diagnostics! {
    spec: SBC,
    request: NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest,
    reply: NumpyroBetaBinomialGroupGenderSlideSbcWorkerResult,
    diagnostics: BetaBinomialGroupGenderSlideSbcDiagnostics {
        intercept_log_odds,
        group_log_odds_effect,
        gender_log_odds_effect,
        patient_log_odds_sd,
        slide_concentration,
        marginal_probability_difference,
        patient_probability_0,
        patient_random_effect_0,
    }
}

source_sbc_result! {
    request: NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest,
    reply: NumpyroBetaBinomialGroupGenderSlideSbcWorkerResult,
    result: BetaBinomialGroupGenderSlideSbcResult,
    format: "marklab.bayesian_beta_binomial_group_gender_slide_hierarchy_sbc",
    model: BetaBinomialGroupGenderSlideHierarchyModelIr,
    resources: BetaBinomialGroupGenderSlideSbcResourceLimits,
    replicate: BetaBinomialGroupGenderSlideSbcReplicate,
    diagnostics: BetaBinomialGroupGenderSlideSbcDiagnostics,
}
