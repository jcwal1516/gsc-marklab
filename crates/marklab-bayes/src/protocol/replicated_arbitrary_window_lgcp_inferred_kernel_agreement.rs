use super::posterior_validation::summary_valid;
use super::replay_agreement::{
    replay_reply, Declaration, FieldThresholds, Replay, ReplayAgreement,
};
use super::replicated_arbitrary_window_lgcp_agreement::compare;
use super::replicated_arbitrary_window_lgcp_fit::{
    NodePosterior, PatientEffect, PatternEffect, WorkerRequest as SourceRequest,
};
use super::replicated_arbitrary_window_lgcp_inferred_kernel::{Posterior, ResultDocument};
use crate::{BayesError, McseScalarSummary};
use marklab_core::{backend::ClaimStatus, vocabulary::StatisticalUnit};

replay_reply!(
    NumpyroResult,
    "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_result",
    {
        posterior: Posterior,
        patient_effects: Vec<PatientEffect>,
        pattern_effects: Vec<PatternEffect>,
        nodes: Vec<NodePosterior>,
    }
);

const REPORT: Declaration = Declaration {
    format: "marklab.replicated_arbitrary_window_lgcp_inferred_kernel_backend_agreement",
    statistical_unit: StatisticalUnit::Patient,
    assumptions: &[
        "same_exact_data_priors_draws_target_accept_and_seed",
        "independent_pymc_and_numpyro_dynamic_kernel_implementations",
        "sampler_tree_depth_capacities_are_explicit",
    ],
    claim_status: ClaimStatus::ExperimentalCrossBackendValidation,
};

fn parameters(posterior: &Posterior) -> [(&'static str, &McseScalarSummary); 7] {
    [
        ("intercept", &posterior.intercept),
        ("group_effect", &posterior.group_effect),
        ("covariate_effect", &posterior.covariate_effect),
        ("patient_sd", &posterior.patient_sd),
        ("pattern_sd", &posterior.pattern_sd),
        ("field_amplitude", &posterior.field_amplitude),
        ("field_length_scale_um", &posterior.field_length_scale_um),
    ]
}

pub fn validate_numpyro(
    numpyro: &NumpyroResult,
    source: &SourceRequest,
    replay: &Replay,
) -> Result<(), BayesError> {
    if !numpyro.answers(replay, source.input_sha256())
        || !numpyro.sampling.matches(&source.sampling)
        || !parameters(&numpyro.posterior)
            .into_iter()
            .all(|(_, summary)| summary_valid(summary))
        || !source.patient_effects_valid(&numpyro.patient_effects)
        || !source.pattern_effects_valid(&numpyro.pattern_effects)
        || !source.nodes_valid(&numpyro.nodes)
    {
        return Err(BayesError::WorkerContract(
            "NumPyro inferred-kernel result differs".into(),
        ));
    }
    Ok(())
}

pub fn agreement(
    pymc: ResultDocument,
    numpyro: NumpyroResult,
    source: &SourceRequest,
    replay: &Replay,
    thresholds: &FieldThresholds,
) -> Result<ReplayAgreement<ResultDocument, NumpyroResult>, BayesError> {
    validate_numpyro(&numpyro, source, replay)?;
    let comparison = compare(
        [parameters(&pymc.posterior), parameters(&numpyro.posterior)],
        [&pymc.patient_effects, &numpyro.patient_effects],
        [&pymc.pattern_effects, &numpyro.pattern_effects],
        [&pymc.nodes, &numpyro.nodes],
        thresholds,
    );
    let fit_states = [pymc.fit_state, numpyro.fit_state];
    Ok(ReplayAgreement::new(
        REPORT, pymc, numpyro, fit_states, comparison,
    ))
}
