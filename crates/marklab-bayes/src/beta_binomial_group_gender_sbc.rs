use crate::cross_check::UNIT;
use crate::sbc::{
    scalar_sbc_diagnostics, scalar_sbc_replicate, source_sbc_request, source_sbc_result, NumpyroSbc,
};
use crate::{
    BetaBinomialGroupGenderRegressionModelIr, BetaBinomialGroupGenderRegressionWorkerRequest,
    SbcCalibrationPolicy,
};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "beta-binomial group/gender",
    request_format: "marklab.numpyro_beta_binomial_group_gender_sbc_worker_request",
    result_format: "marklab.numpyro_beta_binomial_group_gender_sbc_worker_result",
};

source_sbc_request! {
    spec: SBC,
    request: NumpyroBetaBinomialGroupGenderSbcWorkerRequest,
    source: BetaBinomialGroupGenderRegressionWorkerRequest,
    calibration: SbcCalibrationPolicy,
    resources: BetaBinomialGroupGenderSbcResourceLimits,
    maximum_simulated_trials: 200_000_000, |source| source.patients.iter().map(|row| row.trials).sum(),
}

scalar_sbc_replicate! {
    BetaBinomialGroupGenderSbcReplicate {
        true_intercept_log_odds, intercept_log_odds_rank, intercept_log_odds_covered;
        true_group_log_odds_effect, group_log_odds_effect_rank, group_log_odds_effect_covered;
        true_gender_log_odds_effect, gender_log_odds_effect_rank, gender_log_odds_effect_covered;
        true_concentration, concentration_rank, concentration_covered;
        true_marginal_probability_difference, marginal_probability_difference_rank, marginal_probability_difference_covered;
        true_patient_probability_0, patient_probability_0_rank, patient_probability_0_covered;
    }
    valid: |row| row.true_concentration > 0.0 && (-1.0..1.0).contains(&row.true_marginal_probability_difference) && UNIT.contains(&row.true_patient_probability_0)
}

scalar_sbc_diagnostics! {
    spec: SBC,
    request: NumpyroBetaBinomialGroupGenderSbcWorkerRequest,
    reply: NumpyroBetaBinomialGroupGenderSbcWorkerResult,
    diagnostics: BetaBinomialGroupGenderSbcDiagnostics {
        intercept_log_odds,
        group_log_odds_effect,
        gender_log_odds_effect,
        concentration,
        marginal_probability_difference,
        patient_probability_0,
    }
}

source_sbc_result! {
    request: NumpyroBetaBinomialGroupGenderSbcWorkerRequest,
    reply: NumpyroBetaBinomialGroupGenderSbcWorkerResult,
    result: BetaBinomialGroupGenderSbcResult,
    format: "marklab.bayesian_beta_binomial_group_gender_sbc",
    source: { model: BetaBinomialGroupGenderRegressionModelIr },
    calibration: SbcCalibrationPolicy,
    resources: BetaBinomialGroupGenderSbcResourceLimits,
    replicate: BetaBinomialGroupGenderSbcReplicate,
    diagnostics: BetaBinomialGroupGenderSbcDiagnostics,
}
