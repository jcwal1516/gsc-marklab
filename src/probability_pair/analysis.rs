use crate::result_vocabulary::{
    EdgeCorrection, MarkNormalization, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
    ProbabilityContributionMode,
};
use marklab_project::ContentDigest;

use marklab_numerics::summation::NeumaierSum;

use crate::common::finite::canonical_zero;

use crate::{
    classical::window_summary,
    mark_pair_plan::{build_mark_pair_plan, MarkPairPlan, PermutationBudget},
    marks::DeclaredScalarPatternInput,
    permutation::{envelopes::CurveEvaluation, labels::RandomLabeling},
    ObservationWindow2D,
};

use super::types::*;

/// Estimate positive-positive binary mark connection from exact expected probability contributions.
pub fn probability_mark_connection(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &ProbabilityPairConfig,
) -> Result<ProbabilityPairResult, ProbabilityPairError> {
    let frame = window
        .coordinate_frame_id()
        .ok_or(ProbabilityPairError::UnboundObservationWindow)?;
    if frame != input.coordinate_frame_id() {
        return Err(ProbabilityPairError::CoordinateFrameMismatch);
    }
    let table = input
        .mark_table()
        .ok_or(ProbabilityPairError::MissingProbabilityMark)?;
    let probabilities = table
        .probability_values(&config.mark_id)
        .ok_or(ProbabilityPairError::MissingProbabilityMark)?;
    let measurement_status = table
        .measurement_status(&config.mark_id)
        .ok_or(ProbabilityPairError::MissingProbabilityMark)?;
    if probabilities.len() > config.limits.maximum_points {
        return Err(ProbabilityPairError::PointLimitExceeded {
            observed: probabilities.len(),
            maximum: config.limits.maximum_points,
        });
    }
    let (positive_mass, negative_mass, ordered_positive_pair_mass) =
        effective_masses(probabilities);
    if ordered_positive_pair_mass <= 0.0 {
        return Err(ProbabilityPairError::InsufficientEffectivePositivePairMass);
    }
    if negative_mass <= 0.0 {
        return Err(ProbabilityPairError::NoEffectiveNegativeMass);
    }

    let plan = build_mark_pair_plan(input, window, &config.radii_um, config.limits)?;
    let work = plan.permutation_work(
        probabilities,
        &config.radii_um,
        PermutationBudget {
            permutations: config.permutations,
            curves_per_permutation: 1,
            bytes_per_radius: 2 * size_of::<ProbabilityPairPoint>()
                + 4 * size_of::<f64>()
                + 2 * size_of::<usize>()
                + 2 * size_of::<bool>(),
            maximum_pair_evaluations: config.limits.maximum_permutation_pair_evaluations,
            maximum_retained_bytes: config.limits.maximum_retained_bytes,
        },
    )?;

    let (curve, summary) = RandomLabeling {
        permutations: config.permutations,
        seed: config.seed,
        alpha: config.alpha,
    }
    .infer(
        probabilities,
        |probabilities| evaluate(probabilities, &plan, &config.radii_um),
        |point, lower, upper| {
            point.connection_inference_eligible = true;
            point.lower_connection = Some(canonical_zero(lower));
            point.upper_connection = Some(canonical_zero(upper));
        },
        || ProbabilityPairError::AllocationFailed,
        |reason| ProbabilityPairError::Dependency { reason },
    )?;
    let connection = summary.map(|s| ProbabilityPairComponentInference {
        p_global: canonical_zero(s.p_global),
        erl_depth: canonical_zero(s.erl_depth),
        critical_depth: canonical_zero(s.critical_depth),
        eligible_radius_count: s.eligible_radius_count,
    });
    let denominator = probabilities
        .len()
        .checked_mul(probabilities.len().saturating_sub(1))
        .ok_or(ProbabilityPairError::SizeOverflow)?;
    Ok(ProbabilityPairResult {
        mark_id: config.mark_id.clone(),
        measurement_status,
        coordinate_frame_id: frame.clone(),
        window: window_summary(window.descriptor()),
        normalization: MarkNormalization::ExpectedPositivePositivePairsPerEligibleDirectedPair,
        effective_positive_mass: canonical_zero(positive_mass),
        effective_negative_mass: canonical_zero(negative_mass),
        expected_random_label_connection: canonical_zero(
            ordered_positive_pair_mass / denominator as f64,
        ),
        geometry: ProbabilityPairGeometrySummary {
            point_count: probabilities.len(),
            directed_pair_count: plan.pairs.len(),
            geometry_digest: plan.geometry.logical_digest(),
            pair_plan_digest: plan.digest,
            edge_correction: EdgeCorrection::StandardBorderReducedSample,
            estimated_storage_bytes: work.retained_bytes,
        },
        configuration_digest: configuration_digest(config),
        limits: config.limits,
        curve,
        inference: ProbabilityPairInferenceSummary {
            null_model: MarkNullModel::RandomLabeling,
            permutation_unit: MarkPermutationUnit::CompleteProbabilityRow,
            probability_mode: ProbabilityContributionMode::ExactExpectedContributions,
            alternative: marklab_cohort::InferenceAlternative::TwoSided,
            multiplicity: MultiplicityCorrection::SingleConnectionErlFamily,
            connection,
            permutations_requested: config.permutations,
            seed: config.seed,
            alpha: config.alpha,
            permutation_pair_evaluations: work.pair_evaluations,
        },
    })
}

fn evaluate(
    probabilities: &[f32],
    plan: &MarkPairPlan,
    radii_um: &[f64],
) -> Result<CurveEvaluation<ProbabilityPairPoint>, ProbabilityPairError> {
    let mut shell_counts = vec![0_usize; radii_um.len()];
    let mut shell_mass = vec![0.0_f64; radii_um.len()];
    for pair in &plan.pairs {
        let shell = radii_um.partition_point(|radius| *radius < pair.distance_um);
        let eligible_end = radii_um
            .partition_point(|radius| *radius <= plan.geometry.boundary_distances()[pair.source]);
        if shell >= eligible_end || shell >= radii_um.len() {
            continue;
        }
        shell_counts[shell] = shell_counts[shell]
            .checked_add(1)
            .ok_or(ProbabilityPairError::SizeOverflow)?;
        shell_mass[shell] +=
            f64::from(probabilities[pair.source]) * f64::from(probabilities[pair.target]);
    }
    let mut curve = CurveEvaluation::try_with_capacity(radii_um.len())
        .map_err(|_| ProbabilityPairError::AllocationFailed)?;
    for (index, radius_um) in radii_um.iter().copied().enumerate() {
        let connection = (shell_counts[index] > 0)
            .then(|| canonical_zero(shell_mass[index] / shell_counts[index] as f64));
        curve.values.push(connection.unwrap_or(0.0));
        curve.eligible.push(connection.is_some());
        curve.points.push(ProbabilityPairPoint {
            radius_um,
            shell_lower_um: if index == 0 { 0.0 } else { radii_um[index - 1] },
            status: if connection.is_some() {
                ProbabilityPairPointStatus::Available
            } else {
                ProbabilityPairPointStatus::NoPairsInShell
            },
            directed_pairs_in_shell: shell_counts[index],
            expected_positive_pairs_in_shell: canonical_zero(shell_mass[index]),
            connection_probability: connection,
            connection_inference_eligible: false,
            lower_connection: None,
            upper_connection: None,
        });
    }
    Ok(curve)
}

fn effective_masses(probabilities: &[f32]) -> (f64, f64, f64) {
    let mut positive = NeumaierSum::new();
    let mut negative = NeumaierSum::new();
    let mut unordered_pairs = NeumaierSum::new();
    for probability in probabilities {
        let probability = f64::from(*probability);
        // Sum pair products directly: squaring total mass and subtracting
        // squared probabilities loses tiny pairs beside a dominant probability.
        unordered_pairs.add(probability * positive.total());
        positive.add(probability);
        negative.add(1.0 - probability);
    }
    (
        positive.total(),
        negative.total(),
        2.0 * unordered_pairs.total(),
    )
}

pub(crate) fn configuration_digest(config: &ProbabilityPairConfig) -> ContentDigest {
    let mut fields = vec![
        b"marklab-probability-pair-config-v1".to_vec(),
        config.mark_id.as_str().as_bytes().to_vec(),
    ];
    for radius in &config.radii_um {
        fields.push(radius.to_bits().to_be_bytes().to_vec());
    }
    fields.extend([
        (config.permutations as u128).to_be_bytes().to_vec(),
        config.seed.to_be_bytes().to_vec(),
        config.alpha.to_bits().to_be_bytes().to_vec(),
        (config.limits.maximum_points as u128)
            .to_be_bytes()
            .to_vec(),
        (config.limits.maximum_radii as u128).to_be_bytes().to_vec(),
        (config.limits.maximum_directed_pairs as u128)
            .to_be_bytes()
            .to_vec(),
        (config.limits.maximum_permutation_pair_evaluations as u128)
            .to_be_bytes()
            .to_vec(),
        (config.limits.maximum_retained_bytes as u128)
            .to_be_bytes()
            .to_vec(),
    ]);
    ContentDigest::from_framed(fields.iter().map(Vec::as_slice))
}
