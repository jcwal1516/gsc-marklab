use crate::cross_check::UNIT;
use crate::sbc::{
    scalar_sbc_diagnostics, scalar_sbc_replicate, source_sbc_request, source_sbc_result, NumpyroSbc,
};
use crate::{
    BetaBinomialGroupGenderSlideHierarchyModelIr,
    BetaBinomialGroupGenderSlideHierarchyWorkerRequest, SbcCalibrationPolicy,
};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "beta-binomial group/gender slide",
    request_format: "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_sbc_worker_request",
    result_format: "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_sbc_worker_result",
};

source_sbc_request! {
    spec: SBC,
    request: NumpyroBetaBinomialGroupGenderSlideSbcWorkerRequest,
    source: BetaBinomialGroupGenderSlideHierarchyWorkerRequest,
    calibration: SbcCalibrationPolicy,
    resources: BetaBinomialGroupGenderSlideSbcResourceLimits,
    maximum_simulated_trials: 200_000_000, |source| source.slides.iter().map(|row| row.trials).sum(),
}

scalar_sbc_replicate! {
    BetaBinomialGroupGenderSlideSbcReplicate {
        true_intercept_log_odds, intercept_log_odds_rank, intercept_log_odds_covered;
        true_group_log_odds_effect, group_log_odds_effect_rank, group_log_odds_effect_covered;
        true_gender_log_odds_effect, gender_log_odds_effect_rank, gender_log_odds_effect_covered;
        true_patient_log_odds_sd, patient_log_odds_sd_rank, patient_log_odds_sd_covered;
        true_slide_concentration, slide_concentration_rank, slide_concentration_covered;
        true_marginal_probability_difference, marginal_probability_difference_rank, marginal_probability_difference_covered;
        true_patient_probability_0, patient_probability_0_rank, patient_probability_0_covered;
        true_patient_random_effect_0, patient_random_effect_0_rank, patient_random_effect_0_covered;
    }
    valid: |row| row.true_patient_log_odds_sd > 0.0 && row.true_slide_concentration > 0.0 && (-1.0..1.0).contains(&row.true_marginal_probability_difference) && UNIT.contains(&row.true_patient_probability_0)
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
    source: { model: BetaBinomialGroupGenderSlideHierarchyModelIr },
    calibration: SbcCalibrationPolicy,
    resources: BetaBinomialGroupGenderSlideSbcResourceLimits,
    replicate: BetaBinomialGroupGenderSlideSbcReplicate,
    diagnostics: BetaBinomialGroupGenderSlideSbcDiagnostics,
}
