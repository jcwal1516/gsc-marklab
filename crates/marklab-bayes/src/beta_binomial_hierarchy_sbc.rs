use serde::{Deserialize, Serialize};

use crate::sbc::{
    nuts_sampler_row, scalar_sbc_diagnostics, source_sbc_request, source_sbc_result, NumpyroSbc,
    SbcReplicateRow,
};
use crate::{BetaBinomialHierarchyModelIr, BetaBinomialHierarchyWorkerRequest};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "beta-binomial",
    request_format: "marklab.numpyro_beta_binomial_hierarchy_sbc_worker_request",
    result_format: "marklab.numpyro_beta_binomial_hierarchy_sbc_worker_result",
    maximum_simulated: 200_000_000,
    work_overflow: "beta-binomial SBC work overflow",
    iterations_overflow: "beta-binomial SBC iterations overflow",
    over_limit: "beta-binomial SBC exceeds trial or iteration limits",
};

source_sbc_request! {
    spec: SBC,
    request: NumpyroBetaBinomialSbcWorkerRequest,
    source: BetaBinomialHierarchyWorkerRequest,
    resources: BetaBinomialSbcResourceLimits,
    maximum_simulated_trials: |source| Ok(source.patients.iter().map(|row| row.trials).sum()),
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
    model: BetaBinomialHierarchyModelIr,
    resources: BetaBinomialSbcResourceLimits,
    replicate: BetaBinomialSbcReplicate,
    diagnostics: BetaBinomialSbcDiagnostics,
}
