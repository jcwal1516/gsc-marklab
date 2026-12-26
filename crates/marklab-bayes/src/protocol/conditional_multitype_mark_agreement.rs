use super::conditional_multitype_mark::{
    AffinitySummary, Comparison as Scores, Output as FitOutput, PosteriorPredictive,
    PotentialSummary, TypeSummary,
};
use super::posterior_validation::summary_valid;
use super::replay_agreement::{
    replay_reply, rows_match, Comparison, Declaration, Replay, ReplayAgreement,
};
use crate::BayesError;
use marklab_core::{backend::ClaimStatus, vocabulary::StatisticalUnit};

replay_reply!(
    NumpyroResult,
    "marklab.numpyro_conditional_multitype_mark_result",
    {
        type_intercepts: Vec<TypeSummary>,
        pair_potentials: Vec<PotentialSummary>,
        pair_affinity_contrasts: Vec<AffinitySummary>,
        comparison: Scores,
        posterior_predictive: PosteriorPredictive,
    }
);

const REPORT: Declaration = Declaration {
    format: "marklab.conditional_multitype_mark_backend_agreement",
    statistical_unit: StatisticalUnit::OneFixedLocationPattern,
    assumptions: &[
        "same_fixed_location_graph_types_priors_draws_and_seed",
        "independent_pymc_and_numpyro_conditional_implementations",
        "composite_pseudolikelihood_is_not_a_normalized_joint_likelihood",
        "one_pattern_does_not_support_patient_population_inference",
    ],
    claim_status: ClaimStatus::ExperimentalCrossBackendValidation,
};

pub fn validate_numpyro(
    numpyro: &NumpyroResult,
    pymc: &FitOutput,
    replay: &Replay,
) -> Result<(), BayesError> {
    let (predictive, expected) = (&numpyro.posterior_predictive, &pymc.posterior_predictive);
    let mut summaries = numpyro
        .type_intercepts
        .iter()
        .map(|row| &row.intercept)
        .chain(numpyro.pair_potentials.iter().map(|row| &row.potential))
        .chain(
            numpyro
                .pair_affinity_contrasts
                .iter()
                .map(|row| &row.contrast),
        )
        .chain(&predictive.expected_type_counts)
        .chain([
            &numpyro.comparison.spatial_composite_log_score,
            &predictive.expected_same_type_edges,
        ]);
    if !numpyro.answers(replay, &pymc.input_sha256)
        || !numpyro.sampling.same_counts(&pymc.sampling)
        || !rows_match(&numpyro.type_intercepts, &pymc.type_intercepts, |a, b| {
            a.type_id == b.type_id
        })
        || !rows_match(&numpyro.pair_potentials, &pymc.pair_potentials, |a, b| {
            a.type_a == b.type_a && a.type_b == b.type_b
        })
        || !rows_match(
            &numpyro.pair_affinity_contrasts,
            &pymc.pair_affinity_contrasts,
            |a, b| a.type_a == b.type_a && a.type_b == b.type_b,
        )
        || predictive.mode != expected.mode
        || predictive.observed_same_type_edges != expected.observed_same_type_edges
        || predictive.observed_type_counts != expected.observed_type_counts
        || predictive.expected_type_counts.len() != expected.expected_type_counts.len()
        || !summaries.all(summary_valid)
    {
        return Err(BayesError::WorkerContract(
            "conditional multitype NumPyro result differs".into(),
        ));
    }
    Ok(())
}

pub fn agreement(
    pymc: FitOutput,
    numpyro: NumpyroResult,
    replay: &Replay,
    maximum_standardized_difference: f64,
    tolerance: f64,
) -> Result<ReplayAgreement<FitOutput, NumpyroResult>, BayesError> {
    validate_numpyro(&numpyro, &pymc, replay)?;
    let mut comparison = Comparison::new(maximum_standardized_difference);
    comparison.vector(
        "intercepts",
        [&pymc.type_intercepts, &numpyro.type_intercepts],
        |row| [&row.intercept],
        tolerance,
    );
    comparison.vector(
        "pair_potentials",
        [&pymc.pair_potentials, &numpyro.pair_potentials],
        |row| [&row.potential],
        tolerance,
    );
    comparison.vector(
        "pair_affinities",
        [
            &pymc.pair_affinity_contrasts,
            &numpyro.pair_affinity_contrasts,
        ],
        |row| [&row.contrast],
        tolerance,
    );
    comparison.scalar(
        "composite_log_score",
        [&pymc.comparison, &numpyro.comparison].map(|scores| &scores.spatial_composite_log_score),
        tolerance,
    );
    let predictive = [&pymc.posterior_predictive, &numpyro.posterior_predictive];
    comparison.scalar(
        "expected_same_type_edges",
        predictive.map(|counts| &counts.expected_same_type_edges),
        tolerance,
    );
    comparison.vector(
        "expected_type_counts",
        predictive.map(|counts| counts.expected_type_counts.as_slice()),
        |count| [count],
        tolerance,
    );
    let fit_states = [pymc.fit_state, numpyro.fit_state];
    Ok(ReplayAgreement::new(
        REPORT, pymc, numpyro, fit_states, comparison,
    ))
}
