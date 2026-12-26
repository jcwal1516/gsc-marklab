use super::multitype_rows::{rows, DifferenceRow, EffectRow, NodeRow, Rows, TypeRow};
use super::posterior_validation::summary_valid;
use super::replay_agreement::{
    replay_reply, Declaration, FieldThresholds, Replay, ReplayAgreement,
};
use super::replicated_arbitrary_window_multitype_lgcp_inferred_kernel::{
    KernelPosterior, Output as FitOutput,
};
use crate::{BayesError, McseScalarSummary};
use marklab_core::{backend::ClaimStatus, vocabulary::StatisticalUnit};
use serde::Deserialize;
use serde_json::Value;

replay_reply!(
    NumpyroView,
    "marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_result",
    {
        kernel_posterior: KernelPosterior,
        type_posteriors: Vec<TypeRow>,
        group_effect_differences: Vec<DifferenceRow>,
        patient_type_effects: Vec<EffectRow>,
        pattern_type_effects: Vec<EffectRow>,
        node_type_posteriors: Vec<NodeRow>,
    }
);

const REPORT: Declaration = Declaration {
    format: "marklab.replicated_arbitrary_window_multitype_lgcp_inferred_kernel_backend_agreement",
    statistical_unit: StatisticalUnit::Patient,
    assumptions: &[
        "same_exact_patients_patterns_windows_types_priors_draws_target_accept_and_seed",
        "numpyro_tree_depth_capacity_is_explicit_and_sampler_specific",
        "independent_dynamic_block_cholesky_hierarchy_and_likelihood_implementations",
        "patients_not_patterns_nodes_types_or_cells_are_population_replicates",
    ],
    claim_status: ClaimStatus::ExperimentalCrossBackendValidation,
};

fn kernel_parameters(kernel: &KernelPosterior) -> [&McseScalarSummary; 2] {
    [&kernel.field_amplitude, &kernel.field_length_scale_um]
}

pub fn validate_numpyro(
    numpyro: &NumpyroView,
    pymc: &FitOutput,
    replay: &Replay,
) -> Result<(), BayesError> {
    if !numpyro.answers(replay, &pymc.input_sha256)
        || !numpyro.sampling.same_counts(&pymc.sampling)
        || !rows!(numpyro).valid_against(&rows!(pymc))
        || !kernel_parameters(&numpyro.kernel_posterior)
            .into_iter()
            .all(summary_valid)
    {
        return Err(BayesError::WorkerContract(
            "NumPyro inferred multitype LGCP result differs".into(),
        ));
    }
    Ok(())
}

/// The report repeats `reply` as the worker wrote it.
pub fn agreement(
    pymc: FitOutput,
    reply: Value,
    replay: &Replay,
    thresholds: &FieldThresholds,
) -> Result<ReplayAgreement<FitOutput, Value>, BayesError> {
    let numpyro = NumpyroView::deserialize(&reply)?;
    validate_numpyro(&numpyro, &pymc, replay)?;
    let kernels = [&pymc.kernel_posterior, &numpyro.kernel_posterior].map(std::slice::from_ref);
    let comparison = Rows::compare(rows!(pymc), rows!(numpyro), thresholds, |comparison| {
        let tolerance = thresholds.minimum_parameter_tolerance;
        comparison.vector("kernel_parameters", kernels, kernel_parameters, tolerance);
    });
    let fit_states = [pymc.fit_state, numpyro.fit_state];
    Ok(ReplayAgreement::new(
        REPORT, pymc, reply, fit_states, comparison,
    ))
}
