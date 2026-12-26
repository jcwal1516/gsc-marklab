use super::posterior_validation::summary_valid;
use super::replay_agreement::{
    replay_reply, rows_match, Comparison, Declaration, Replay, ReplayAgreement,
};
use super::replicated_conditional_multitype_mark::{
    Comparison as Scores, NamedScaleSummary, Output as FitOutput, PairSummary, PatientPairSummary,
    PatternCheck,
};
use crate::BayesError;
use marklab_core::{backend::ClaimStatus, vocabulary::StatisticalUnit};

replay_reply!(
    NumpyroResult,
    "marklab.numpyro_replicated_conditional_multitype_mark_result",
    {
        baseline_affinities: Vec<PairSummary>,
        group_affinity_shifts: Vec<PairSummary>,
        patient_affinities: Vec<PatientPairSummary>,
        hierarchy_scales: Vec<NamedScaleSummary>,
        comparison: Scores,
        pattern_checks: Vec<PatternCheck>,
    }
);

const REPORT: Declaration = Declaration {
    format: "marklab.replicated_conditional_multitype_mark_backend_agreement",
    statistical_unit: StatisticalUnit::Patient,
    assumptions: &[
        "same_fixed_pattern_graphs_hierarchy_priors_draws_and_seed",
        "independent_pymc_and_numpyro_hierarchical_conditional_implementations",
        "patients_are_independent_and_patterns_are_nested_within_patient",
        "composition_and_spatial_pair_effects_are_separate",
        "composite_pseudolikelihood_is_not_a_normalized_joint_likelihood",
    ],
    claim_status: ClaimStatus::ExperimentalPatientHierarchyCrossBackendValidation,
};

pub fn validate_numpyro(
    numpyro: &NumpyroResult,
    pymc: &FitOutput,
    replay: &Replay,
) -> Result<(), BayesError> {
    let mut summaries = numpyro
        .baseline_affinities
        .iter()
        .chain(&numpyro.group_affinity_shifts)
        .map(|row| &row.contrast)
        .chain(numpyro.patient_affinities.iter().map(|row| &row.contrast))
        .chain(numpyro.hierarchy_scales.iter().map(|row| &row.scale))
        .chain(numpyro.pattern_checks.iter().flat_map(|row| {
            std::iter::once(&row.expected_same_type_edges).chain(&row.expected_type_counts)
        }))
        .chain([&numpyro.comparison.spatial_hierarchical_composite_log_score]);
    let independent_score = |scores: &Scores| {
        scores
            .independent_pattern_label_composite_log_score
            .to_bits()
    };
    let pairs_match = |left, right| {
        rows_match(left, right, |a: &PairSummary, b| {
            a.type_a == b.type_a && a.type_b == b.type_b
        })
    };
    if !numpyro.answers(replay, &pymc.input_sha256)
        || !numpyro.sampling.same_counts(&pymc.sampling)
        || !pairs_match(&numpyro.baseline_affinities, &pymc.baseline_affinities)
        || !pairs_match(&numpyro.group_affinity_shifts, &pymc.group_affinity_shifts)
        || !rows_match(
            &numpyro.patient_affinities,
            &pymc.patient_affinities,
            |a, b| {
                a.patient_id == b.patient_id
                    && a.group == b.group
                    && a.type_a == b.type_a
                    && a.type_b == b.type_b
            },
        )
        || !rows_match(&numpyro.hierarchy_scales, &pymc.hierarchy_scales, |a, b| {
            a.level == b.level && a.component == b.component
        })
        || !rows_match(&numpyro.pattern_checks, &pymc.pattern_checks, |a, b| {
            a.pattern_id == b.pattern_id
                && a.observed_same_type_edges == b.observed_same_type_edges
                && a.observed_type_counts == b.observed_type_counts
                && a.expected_type_counts.len() == b.expected_type_counts.len()
        })
        || independent_score(&numpyro.comparison) != independent_score(&pymc.comparison)
        || !summaries.all(summary_valid)
    {
        return Err(BayesError::WorkerContract(
            "replicated conditional-mark NumPyro result differs".into(),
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
        "baseline_affinities",
        [&pymc.baseline_affinities, &numpyro.baseline_affinities],
        |row| [&row.contrast],
        tolerance,
    );
    comparison.vector(
        "group_affinity_shifts",
        [&pymc.group_affinity_shifts, &numpyro.group_affinity_shifts],
        |row| [&row.contrast],
        tolerance,
    );
    comparison.vector(
        "patient_affinities",
        [&pymc.patient_affinities, &numpyro.patient_affinities],
        |row| [&row.contrast],
        tolerance,
    );
    comparison.vector(
        "hierarchy_scales",
        [&pymc.hierarchy_scales, &numpyro.hierarchy_scales],
        |row| [&row.scale],
        tolerance,
    );
    comparison.scalar(
        "composite_log_score",
        [&pymc.comparison, &numpyro.comparison]
            .map(|scores| &scores.spatial_hierarchical_composite_log_score),
        tolerance,
    );
    let checks: [&[PatternCheck]; 2] = [&pymc.pattern_checks, &numpyro.pattern_checks];
    comparison.vector(
        "pattern_same_type_edges",
        checks,
        |row| [&row.expected_same_type_edges],
        tolerance,
    );
    comparison.vector(
        "pattern_type_counts",
        checks,
        |row| &row.expected_type_counts,
        tolerance,
    );
    let fit_states = [pymc.fit_state, numpyro.fit_state];
    Ok(ReplayAgreement::new(
        REPORT, pymc, numpyro, fit_states, comparison,
    ))
}
