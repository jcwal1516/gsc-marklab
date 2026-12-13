use crate::result_vocabulary::{
    EdgeCorrection, MarkNormalization, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
};
use marklab_numerics::summation::{neumaier_sum, NeumaierSum};
use marklab_project::ContentDigest;

use crate::common::finite::canonical_zero;

use crate::{
    classical::window_summary,
    mark_pair_plan::{build_mark_pair_plan, MarkPairPlan, PermutationBudget},
    marks::DeclaredScalarPatternInput,
    permutation::{envelopes::CurveEvaluation, labels::RandomLabeling},
    ObservationWindow2D,
};

use super::types::*;

/// Estimate global-mean normalized continuous mark correlation with random labeling.
pub fn continuous_mark_correlation(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &ContinuousMarkCorrelationConfig,
) -> Result<ContinuousMarkCorrelationResult, ContinuousMarkCorrelationError> {
    let frame = window
        .coordinate_frame_id()
        .ok_or(ContinuousMarkCorrelationError::UnboundObservationWindow)?;
    if frame != input.coordinate_frame_id() {
        return Err(ContinuousMarkCorrelationError::CoordinateFrameMismatch);
    }
    let table = input
        .mark_table()
        .ok_or(ContinuousMarkCorrelationError::MissingContinuousMark)?;
    let marks = table
        .continuous_values(&config.mark_id)
        .ok_or(ContinuousMarkCorrelationError::MissingContinuousMark)?;
    let measurement_status = table
        .measurement_status(&config.mark_id)
        .ok_or(ContinuousMarkCorrelationError::MissingContinuousMark)?;
    if marks.len() > config.limits.maximum_points {
        return Err(ContinuousMarkCorrelationError::PointLimitExceeded {
            observed: marks.len(),
            maximum: config.limits.maximum_points,
        });
    }
    let (global_mean, global_variance, expected_random) = mark_statistics(marks)?;
    let normalization = global_mean * global_mean;

    let plan = build_mark_pair_plan(input, window, &config.radii_um, config.limits)?;
    let work = plan.permutation_work(
        marks,
        &config.radii_um,
        PermutationBudget {
            permutations: config.permutations,
            curves_per_permutation: 1,
            bytes_per_radius: 2 * size_of::<ContinuousMarkCorrelationPoint>()
                + 5 * size_of::<f64>()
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
        marks,
        |marks| evaluate(marks, normalization, &plan, &config.radii_um),
        |point, lower, upper| {
            point.inference_eligible = true;
            point.lower_correlation = Some(canonical_zero(lower));
            point.upper_correlation = Some(canonical_zero(upper));
        },
        || ContinuousMarkCorrelationError::AllocationFailed,
        |reason| ContinuousMarkCorrelationError::Dependency { reason },
    )?;
    let correlation = summary.map(|s| ContinuousMarkCorrelationComponentInference {
        p_global: canonical_zero(s.p_global),
        erl_depth: canonical_zero(s.erl_depth),
        critical_depth: canonical_zero(s.critical_depth),
        eligible_radius_count: s.eligible_radius_count,
    });
    Ok(ContinuousMarkCorrelationResult {
        mark_id: config.mark_id.clone(),
        measurement_status,
        unit: "square_micrometer".into(),
        coordinate_frame_id: frame.clone(),
        window: window_summary(window.descriptor()),
        normalization: MarkNormalization::GlobalArithmeticMeanProduct,
        global_mark_mean: canonical_zero(global_mean),
        global_mark_population_variance: canonical_zero(global_variance),
        expected_random_label_correlation: canonical_zero(expected_random),
        geometry: ContinuousMarkCorrelationGeometrySummary {
            point_count: marks.len(),
            directed_pair_count: plan.pairs.len(),
            geometry_digest: plan.geometry.logical_digest(),
            pair_plan_digest: plan.digest,
            edge_correction: EdgeCorrection::StandardBorderReducedSample,
            estimated_storage_bytes: work.retained_bytes,
        },
        configuration_digest: configuration_digest(config),
        limits: config.limits,
        curve,
        inference: ContinuousMarkCorrelationInferenceSummary {
            null_model: MarkNullModel::RandomLabeling,
            permutation_unit: MarkPermutationUnit::CompleteContinuousMarkRow,
            alternative: marklab_cohort::InferenceAlternative::TwoSided,
            multiplicity: MultiplicityCorrection::SingleCorrelationErlFamily,
            correlation,
            permutations_requested: config.permutations,
            seed: config.seed,
            alpha: config.alpha,
            permutation_pair_evaluations: work.pair_evaluations,
        },
    })
}

pub(crate) fn mark_statistics(
    marks: &[f32],
) -> Result<(f64, f64, f64), ContinuousMarkCorrelationError> {
    if marks.len() < 2 {
        return Err(ContinuousMarkCorrelationError::ZeroMarkVariance);
    }
    let sum = neumaier_sum(marks.iter().map(|value| f64::from(*value)));
    let mean = sum / marks.len() as f64;
    let variance = neumaier_sum(marks.iter().map(|value| {
        let centered = f64::from(*value) - mean;
        centered * centered
    })) / marks.len() as f64;
    if variance == 0.0 {
        return Err(ContinuousMarkCorrelationError::ZeroMarkVariance);
    }
    // Accumulate the algebraically equivalent ordered mass without subtracting two large,
    // nearly equal quantities when one positive mark dominates all others.
    let mut prefix = NeumaierSum::new();
    let mut unordered_product_mass = NeumaierSum::new();
    for mark in marks {
        let value = f64::from(*mark);
        unordered_product_mass.add(value * prefix.total());
        prefix.add(value);
    }
    let ordered_product_mass = 2.0 * unordered_product_mass.total();
    let ordered_pair_count = marks
        .len()
        .checked_mul(marks.len() - 1)
        .ok_or(ContinuousMarkCorrelationError::SizeOverflow)?;
    let expectation = ordered_product_mass / ordered_pair_count as f64 / (mean * mean);
    Ok((mean, variance, expectation))
}

fn evaluate(
    marks: &[f32],
    normalization: f64,
    plan: &MarkPairPlan,
    radii_um: &[f64],
) -> Result<CurveEvaluation<ContinuousMarkCorrelationPoint>, ContinuousMarkCorrelationError> {
    let mut shell_counts = vec![0_usize; radii_um.len()];
    let mut shell_sums = vec![NeumaierSum::new(); radii_um.len()];
    for pair in &plan.pairs {
        let shell = radii_um.partition_point(|radius| *radius < pair.distance_um);
        let eligible_end = radii_um
            .partition_point(|radius| *radius <= plan.geometry.boundary_distances()[pair.source]);
        if shell >= eligible_end || shell >= radii_um.len() {
            continue;
        }
        shell_counts[shell] = shell_counts[shell]
            .checked_add(1)
            .ok_or(ContinuousMarkCorrelationError::SizeOverflow)?;
        shell_sums[shell].add(f64::from(marks[pair.source]) * f64::from(marks[pair.target]));
    }
    let mut curve = CurveEvaluation::try_with_capacity(radii_um.len())
        .map_err(|_| ContinuousMarkCorrelationError::AllocationFailed)?;
    for (index, radius_um) in radii_um.iter().copied().enumerate() {
        let product_sum = canonical_zero(shell_sums[index].total());
        let correlation = (shell_counts[index] > 0)
            .then(|| canonical_zero(product_sum / shell_counts[index] as f64 / normalization));
        curve.values.push(correlation.unwrap_or(0.0));
        curve.eligible.push(correlation.is_some());
        curve.points.push(ContinuousMarkCorrelationPoint {
            radius_um,
            shell_lower_um: if index == 0 { 0.0 } else { radii_um[index - 1] },
            status: if correlation.is_some() {
                ContinuousMarkCorrelationPointStatus::Available
            } else {
                ContinuousMarkCorrelationPointStatus::NoPairsInShell
            },
            directed_pairs_in_shell: shell_counts[index],
            mark_product_sum_in_shell: product_sum,
            correlation,
            inference_eligible: false,
            lower_correlation: None,
            upper_correlation: None,
        });
    }
    Ok(curve)
}

pub(crate) fn configuration_digest(config: &ContinuousMarkCorrelationConfig) -> ContentDigest {
    let mut fields = vec![
        b"marklab-continuous-mark-correlation-config-v1".to_vec(),
        config.mark_id.as_str().as_bytes().to_vec(),
    ];
    for radius in &config.radii_um {
        fields.push(radius.to_bits().to_be_bytes().to_vec());
    }
    fields.extend([
        b"global_arithmetic_mean_product".to_vec(),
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
