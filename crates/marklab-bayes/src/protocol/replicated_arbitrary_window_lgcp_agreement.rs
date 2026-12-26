use super::posterior_validation::summary_valid;
use super::replay_agreement::{
    replay_reply, Comparison, Declaration, FieldThresholds, Replay, ReplayAgreement,
};
use super::replicated_arbitrary_window_lgcp_fit::{
    predictive_valid, NodePosterior, PatientEffect, PatternEffect, PatternPosteriorPredictive,
    Posterior, ResultDocument, WorkerRequest,
};
use crate::{BayesError, McseScalarSummary};
use marklab_core::{backend::ClaimStatus, vocabulary::StatisticalUnit};

replay_reply!(
    NumpyroResult,
    "marklab.numpyro_replicated_arbitrary_window_lgcp_result",
    {
        posterior: Posterior,
        patient_effects: Vec<PatientEffect>,
        pattern_effects: Vec<PatternEffect>,
        nodes: Vec<NodePosterior>,
        pattern_posterior_predictive: Vec<PatternPosteriorPredictive>,
    }
);

const REPORT: Declaration = Declaration {
    format: "marklab.replicated_arbitrary_window_lgcp_backend_agreement",
    statistical_unit: StatisticalUnit::Patient,
    assumptions: &[
        "same_exact_patients_patterns_windows_nodes_priors_draws_target_accept_and_seed",
        "numpyro_tree_depth_capacity_is_explicit_and_sampler_specific",
        "independent_pymc_and_numpyro_nuts_implementations",
        "patients_not_patterns_nodes_or_cells_are_population_replicates",
    ],
    claim_status: ClaimStatus::ExperimentalCrossBackendValidation,
};

fn parameters(posterior: &Posterior) -> [(&'static str, &McseScalarSummary); 5] {
    [
        ("intercept", &posterior.intercept),
        ("group_effect", &posterior.group_effect),
        ("covariate_effect", &posterior.covariate_effect),
        ("patient_sd", &posterior.patient_sd),
        ("pattern_sd", &posterior.pattern_sd),
    ]
}

pub fn validate_numpyro(
    numpyro: &NumpyroResult,
    source: &WorkerRequest,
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
        || !predictive_valid(
            &numpyro.pattern_posterior_predictive,
            source,
            numpyro.sampling.completed_draws,
        )
    {
        return Err(BayesError::WorkerContract(
            "NumPyro replicated LGCP result differs".into(),
        ));
    }
    Ok(())
}

pub fn agreement(
    pymc: ResultDocument,
    numpyro: NumpyroResult,
    source: &WorkerRequest,
    replay: &Replay,
    thresholds: &FieldThresholds,
) -> Result<ReplayAgreement<ResultDocument, NumpyroResult>, BayesError> {
    validate_numpyro(&numpyro, source, replay)?;
    let mut comparison = compare(
        [parameters(&pymc.posterior), parameters(&numpyro.posterior)],
        [&pymc.patient_effects, &numpyro.patient_effects],
        [&pymc.pattern_effects, &numpyro.pattern_effects],
        [&pymc.nodes, &numpyro.nodes],
        thresholds,
    );
    comparison.report_thresholds(thresholds);
    let fit_states = [pymc.fit_state, numpyro.fit_state];
    Ok(ReplayAgreement::new(
        REPORT, pymc, numpyro, fit_states, comparison,
    ))
}

/// Compare two fits of the model with either a fixed or an inferred kernel.
pub(super) fn compare<const N: usize>(
    [pymc, numpyro]: [[(&'static str, &McseScalarSummary); N]; 2],
    patients: [&[PatientEffect]; 2],
    patterns: [&[PatternEffect]; 2],
    nodes: [&[NodePosterior]; 2],
    thresholds: &FieldThresholds,
) -> Comparison {
    let field = thresholds.minimum_field_tolerance;
    let mut comparison = Comparison::new(thresholds.maximum_standardized_difference);
    for ((name, pymc), (_, numpyro)) in pymc.into_iter().zip(numpyro) {
        let tolerance = thresholds.minimum_parameter_tolerance;
        comparison.scalar(name, [pymc, numpyro], tolerance);
    }
    comparison.vector("patient_effects", patients, |row| [&row.effect], field);
    comparison.vector("pattern_effects", patterns, |row| [&row.effect], field);
    comparison.vector("latent_effect", nodes, |row| [&row.latent_effect], field);
    comparison.vector("expected_count", nodes, |row| [&row.expected_count], field);
    comparison.count("patient_count", patients[0].len());
    comparison.count("pattern_count", patterns[0].len());
    comparison.count("node_count", nodes[0].len());
    comparison
}
