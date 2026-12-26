use super::multitype_rows::{rows, DifferenceRow, EffectRow, NodeRow, Rows, TypeRow};
use super::replay_agreement::{
    replay_reply, Declaration, FieldThresholds, Replay, ReplayAgreement,
};
use super::replicated_arbitrary_window_multitype_lgcp::Output as FitOutput;
use crate::BayesError;
use marklab_core::{backend::ClaimStatus, vocabulary::StatisticalUnit};
use serde::Deserialize;
use serde_json::Value;

replay_reply!(
    NumpyroView,
    "marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_result",
    {
        type_posteriors: Vec<TypeRow>,
        group_effect_differences: Vec<DifferenceRow>,
        patient_type_effects: Vec<EffectRow>,
        pattern_type_effects: Vec<EffectRow>,
        node_type_posteriors: Vec<NodeRow>,
    }
);

const REPORT: Declaration = Declaration {
    format: "marklab.replicated_arbitrary_window_multitype_lgcp_backend_agreement",
    statistical_unit: StatisticalUnit::Patient,
    assumptions: &[
        "same_exact_patients_patterns_windows_types_nodes_priors_draws_target_accept_and_seed",
        "numpyro_tree_depth_capacity_is_explicit_and_sampler_specific",
        "independent_pymc_and_numpyro_hierarchy_and_likelihood_implementations",
        "patients_not_patterns_nodes_types_or_cells_are_population_replicates",
    ],
    claim_status: ClaimStatus::ExperimentalCrossBackendValidation,
};

pub fn validate_numpyro(
    numpyro: &NumpyroView,
    pymc: &FitOutput,
    replay: &Replay,
) -> Result<(), BayesError> {
    if !numpyro.answers(replay, &pymc.input_sha256)
        || !numpyro.sampling.same_counts(&pymc.sampling)
        || !rows!(numpyro).valid_against(&rows!(pymc))
    {
        return Err(BayesError::WorkerContract(
            "NumPyro replicated multitype LGCP result differs".into(),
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
    let comparison = Rows::compare(rows!(pymc), rows!(numpyro), thresholds, |_| ());
    let fit_states = [pymc.fit_state, numpyro.fit_state];
    Ok(ReplayAgreement::new(
        REPORT, pymc, reply, fit_states, comparison,
    ))
}
