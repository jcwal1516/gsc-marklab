use crate::cross_check::UNIT;
use crate::sbc::{
    scalar_sbc_diagnostics, scalar_sbc_replicate, source_sbc_request, source_sbc_result, NumpyroSbc,
};
use crate::{
    BetaBinomialHierarchyModelIr, BetaBinomialHierarchyWorkerRequest, SbcCalibrationPolicy,
};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "beta-binomial",
    request_format: "marklab.numpyro_beta_binomial_hierarchy_sbc_worker_request",
    result_format: "marklab.numpyro_beta_binomial_hierarchy_sbc_worker_result",
};

source_sbc_request! {
    spec: SBC,
    request: NumpyroBetaBinomialSbcWorkerRequest,
    source: BetaBinomialHierarchyWorkerRequest,
    calibration: SbcCalibrationPolicy,
    resources: BetaBinomialSbcResourceLimits,
    maximum_simulated_trials: 200_000_000, |source| source.patients.iter().map(|row| row.trials).sum(),
}

scalar_sbc_replicate! {
    BetaBinomialSbcReplicate {
        true_population_probability, population_probability_rank, population_probability_covered;
        true_concentration, concentration_rank, concentration_covered;
        true_patient_probability_0, patient_probability_0_rank, patient_probability_0_covered;
    }
    valid: |row| UNIT.contains(&row.true_population_probability) && row.true_concentration > 0.0 && UNIT.contains(&row.true_patient_probability_0)
}

scalar_sbc_diagnostics! {
    spec: SBC,
    request: NumpyroBetaBinomialSbcWorkerRequest,
    reply: NumpyroBetaBinomialSbcWorkerResult,
    diagnostics: BetaBinomialSbcDiagnostics {
        population_probability,
        concentration,
        patient_probability_0,
    }
}

source_sbc_result! {
    request: NumpyroBetaBinomialSbcWorkerRequest,
    reply: NumpyroBetaBinomialSbcWorkerResult,
    result: BetaBinomialSbcResult,
    format: "marklab.bayesian_beta_binomial_hierarchy_sbc",
    source: { model: BetaBinomialHierarchyModelIr },
    calibration: SbcCalibrationPolicy,
    resources: BetaBinomialSbcResourceLimits,
    replicate: BetaBinomialSbcReplicate,
    diagnostics: BetaBinomialSbcDiagnostics,
}
