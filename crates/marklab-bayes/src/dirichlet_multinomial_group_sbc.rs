use serde::{Deserialize, Serialize};

use crate::sbc::{
    numpyro_sbc_reply, nuts_sampler_row, source_sbc_request, source_sbc_result, NumpyroSbc,
    SbcReplicateRow,
};
use crate::{
    BayesError, DirichletMultinomialGroupModelIr, DirichletMultinomialGroupWorkerRequest,
    SbcParameterDiagnostics,
};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "Dirichlet-multinomial",
    request_format: "marklab.numpyro_dirichlet_multinomial_group_sbc_worker_request",
    result_format: "marklab.numpyro_dirichlet_multinomial_group_sbc_worker_result",
    maximum_simulated: 200_000_000,
    work_overflow: "SBC work overflow",
    iterations_overflow: "SBC iterations overflow",
    over_limit: "Dirichlet-multinomial SBC exceeds cell or iteration limits",
};

source_sbc_request! {
    spec: SBC,
    request: NumpyroDirichletMultinomialGroupSbcWorkerRequest,
    source: DirichletMultinomialGroupWorkerRequest,
    resources: DirichletMultinomialGroupSbcResourceLimits,
    maximum_simulated_cells: |source| {
        source
            .patients
            .iter()
            .flat_map(|patient| &patient.counts)
            .try_fold(0_u64, |total, count| total.checked_add(*count))
            .ok_or_else(|| BayesError::InvalidSpec("SBC cell count overflow".into()))
    },
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DirichletMultinomialGroupSbcReplicate {
    pub replicate: u32,
    pub true_baseline_logits: Vec<f64>,
    pub true_group_log_ratio_effects: Vec<f64>,
    pub true_concentration: f64,
    pub true_class_probability_differences: Vec<f64>,
    pub baseline_logit_ranks: Vec<u32>,
    pub group_log_ratio_effect_ranks: Vec<u32>,
    pub concentration_rank: u32,
    pub class_probability_difference_ranks: Vec<u32>,
    pub baseline_logit_covered: Vec<bool>,
    pub group_log_ratio_effect_covered: Vec<bool>,
    pub concentration_covered: bool,
    pub class_probability_difference_covered: Vec<bool>,
    pub r_hat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
    pub minimum_ebfmi: f64,
    pub divergences: u64,
    pub max_tree_depth_hits: u64,
}

impl SbcReplicateRow for DirichletMultinomialGroupSbcReplicate {
    fn replicate(&self) -> u32 {
        self.replicate
    }

    /// Ranks in diagnostics order: baseline logits, group effects, concentration, then
    /// class-probability differences.
    fn ranks(&self) -> Vec<(u32, bool)> {
        let pairs = |ranks: &[u32], covered: &[bool]| -> Vec<(u32, bool)> {
            ranks.iter().copied().zip(covered.iter().copied()).collect()
        };
        let mut ranks = pairs(&self.baseline_logit_ranks, &self.baseline_logit_covered);
        ranks.extend(pairs(
            &self.group_log_ratio_effect_ranks,
            &self.group_log_ratio_effect_covered,
        ));
        ranks.push((self.concentration_rank, self.concentration_covered));
        ranks.extend(pairs(
            &self.class_probability_difference_ranks,
            &self.class_probability_difference_covered,
        ));
        ranks
    }

    fn truths_valid(&self) -> bool {
        self.true_baseline_logits
            .iter()
            .chain(&self.true_group_log_ratio_effects)
            .chain(&self.true_class_probability_differences)
            .chain(std::iter::once(&self.true_concentration))
            .all(|value| value.is_finite())
            && self.true_concentration > 0.0
            && self
                .true_class_probability_differences
                .iter()
                .all(|value| (-1.0..1.0).contains(value))
    }

    nuts_sampler_row!();
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DirichletMultinomialGroupSbcDiagnostics {
    pub baseline_logits: Vec<SbcParameterDiagnostics>,
    pub group_log_ratio_effects: Vec<SbcParameterDiagnostics>,
    pub concentration: SbcParameterDiagnostics,
    pub class_probability_differences: Vec<SbcParameterDiagnostics>,
}

source_sbc_result! {
    request: NumpyroDirichletMultinomialGroupSbcWorkerRequest,
    reply: NumpyroDirichletMultinomialGroupSbcWorkerResult,
    result: DirichletMultinomialGroupSbcResult,
    format: "marklab.bayesian_dirichlet_multinomial_group_sbc",
    model: DirichletMultinomialGroupModelIr,
    resources: DirichletMultinomialGroupSbcResourceLimits,
    replicate: DirichletMultinomialGroupSbcReplicate,
    diagnostics: DirichletMultinomialGroupSbcDiagnostics,
}

impl NumpyroDirichletMultinomialGroupSbcWorkerResult {
    pub fn validate(
        &self,
        request: &NumpyroDirichletMultinomialGroupSbcWorkerRequest,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let classes = request.source_request.model.class_ids.len();
        let free = classes - 1;
        let reply = numpyro_sbc_reply!(self);
        SBC.check_identity(
            &reply,
            &request.backend,
            request_sha256,
            request.calibration.replicates,
        )?;
        if self.diagnostics.baseline_logits.len() != free
            || self.diagnostics.group_log_ratio_effects.len() != free
            || self.diagnostics.class_probability_differences.len() != classes
        {
            return Err(BayesError::WorkerContract(
                "Dirichlet-multinomial SBC result identity or dimensions mismatch".into(),
            ));
        }
        let dimensions_match = self.replicates.iter().all(|row| {
            row.true_baseline_logits.len() == free
                && row.true_group_log_ratio_effects.len() == free
                && row.true_class_probability_differences.len() == classes
                && row.baseline_logit_ranks.len() == free
                && row.group_log_ratio_effect_ranks.len() == free
                && row.class_probability_difference_ranks.len() == classes
                && row.baseline_logit_covered.len() == free
                && row.group_log_ratio_effect_covered.len() == free
                && row.class_probability_difference_covered.len() == classes
        });
        if !dimensions_match {
            return Err(BayesError::WorkerContract(
                "Dirichlet-multinomial SBC replicate is invalid".into(),
            ));
        }
        let diagnostics: Vec<&SbcParameterDiagnostics> = self
            .diagnostics
            .baseline_logits
            .iter()
            .chain(&self.diagnostics.group_log_ratio_effects)
            .chain(std::iter::once(&self.diagnostics.concentration))
            .chain(&self.diagnostics.class_probability_differences)
            .collect();
        SBC.check_rows(
            &reply,
            &diagnostics,
            &request.calibration,
            &request.source_request.sampling,
            &request.source_request.diagnostic_policy,
        )
    }
}
