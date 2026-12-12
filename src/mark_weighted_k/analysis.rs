use crate::result_vocabulary::{
    EdgeCorrection, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection, WeightFunction,
};
use marklab_numerics::summation::NeumaierSum;
use marklab_project::ContentDigest;

use crate::{
    classical::window_summary,
    continuous_mark_correlation::mark_statistics,
    mark_pair_plan::{build_mark_pair_plan, MarkPairPlan, PermutationBudget},
    marks::DeclaredScalarPatternInput,
    permutation::{envelopes::CurveEvaluation, labels::RandomLabeling},
    ObservationWindow2D,
};

use super::types::*;

/// Estimate cumulative product-weighted K with an explicit unweighted K baseline.
pub fn continuous_mark_weighted_k(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &MarkWeightedKConfig,
) -> Result<MarkWeightedKResult, MarkWeightedKError> {
    let frame = window
        .coordinate_frame_id()
        .ok_or(MarkWeightedKError::UnboundObservationWindow)?;
    if frame != input.coordinate_frame_id() {
        return Err(MarkWeightedKError::CoordinateFrameMismatch);
    }
    let table = input
        .mark_table()
        .ok_or(MarkWeightedKError::MissingContinuousMark)?;
    let marks = table
        .continuous_values(&config.mark_id)
        .ok_or(MarkWeightedKError::MissingContinuousMark)?;
    let measurement_status = table
        .measurement_status(&config.mark_id)
        .ok_or(MarkWeightedKError::MissingContinuousMark)?;
    if marks.len() > config.limits.maximum_points {
        return Err(MarkWeightedKError::PointLimitExceeded {
            observed: marks.len(),
            maximum: config.limits.maximum_points,
        });
    }
    let (global_mean, global_variance, expected_weight) =
        mark_statistics(marks).map_err(mark_statistics_error)?;
    let normalization = global_mean * global_mean;
    let plan = build_mark_pair_plan(input, window, &config.radii_um, config.limits)?;
    let work = plan.permutation_work(
        marks,
        &config.radii_um,
        PermutationBudget {
            permutations: config.permutations,
            curves_per_permutation: 1,
            bytes_per_radius: 2 * size_of::<MarkWeightedKPoint>()
                + 8 * size_of::<f64>()
                + 10 * size_of::<usize>()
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
        |marks| {
            evaluate(
                marks,
                normalization,
                expected_weight,
                window.area_um2(),
                &plan,
                &config.radii_um,
            )
        },
        |point, lower, upper| {
            point.inference_eligible = true;
            point.lower_weighted_k = Some(lower);
            point.upper_weighted_k = Some(upper);
        },
        || MarkWeightedKError::AllocationFailed,
        |reason| MarkWeightedKError::Dependency { reason },
    )?;
    let weighted_k = summary.map(|s| MarkWeightedKComponentInference {
        p_global: s.p_global,
        erl_depth: s.erl_depth,
        critical_depth: s.critical_depth,
        eligible_radius_count: s.eligible_radius_count,
    });
    Ok(MarkWeightedKResult {
        mark_id: config.mark_id.clone(),
        measurement_status,
        unit: "square_micrometer".into(),
        coordinate_frame_id: frame.clone(),
        window: window_summary(window.descriptor()),
        weight_function: WeightFunction::ProductOverGlobalArithmeticMeanSquared,
        edge_correction: EdgeCorrection::StandardBorderReducedSample,
        global_mark_mean: global_mean,
        global_mark_population_variance: global_variance,
        expected_random_label_weight: expected_weight,
        geometry: MarkWeightedKGeometrySummary {
            point_count: marks.len(),
            directed_pair_count: plan.pairs.len(),
            geometry_digest: plan.geometry.logical_digest(),
            pair_plan_digest: plan.digest,
            estimated_storage_bytes: work.retained_bytes,
        },
        configuration_digest: configuration_digest(config),
        limits: config.limits,
        curve,
        inference: MarkWeightedKInferenceSummary {
            null_model: MarkNullModel::RandomLabeling,
            permutation_unit: MarkPermutationUnit::CompleteContinuousMarkRow,
            alternative: marklab_cohort::InferenceAlternative::TwoSided,
            multiplicity: MultiplicityCorrection::SingleWeightedKErlFamily,
            weighted_k,
            permutations_requested: config.permutations,
            seed: config.seed,
            alpha: config.alpha,
            permutation_pair_evaluations: work.pair_evaluations,
        },
    })
}

fn evaluate(
    marks: &[f32],
    normalization: f64,
    expected_weight: f64,
    area_um2: f64,
    plan: &MarkPairPlan,
    radii_um: &[f64],
) -> Result<CurveEvaluation<MarkWeightedKPoint>, MarkWeightedKError> {
    let width = radii_um
        .len()
        .checked_add(1)
        .ok_or(MarkWeightedKError::SizeOverflow)?;
    let mut eligible_ends = vec![0_usize; width];
    let mut pair_starts = vec![0_usize; width];
    let mut pair_ends = vec![0_usize; width];
    let mut product_starts = vec![NeumaierSum::new(); width];
    let mut product_ends = vec![NeumaierSum::new(); width];
    for boundary in plan.geometry.boundary_distances() {
        let end = radii_um.partition_point(|radius| *radius <= *boundary);
        eligible_ends[end] = eligible_ends[end]
            .checked_add(1)
            .ok_or(MarkWeightedKError::SizeOverflow)?;
    }
    for pair in &plan.pairs {
        let start = radii_um.partition_point(|radius| *radius < pair.distance_um);
        let end = radii_um
            .partition_point(|radius| *radius <= plan.geometry.boundary_distances()[pair.source]);
        if start >= end || start >= radii_um.len() {
            continue;
        }
        pair_starts[start] = pair_starts[start]
            .checked_add(1)
            .ok_or(MarkWeightedKError::SizeOverflow)?;
        pair_ends[end] = pair_ends[end]
            .checked_add(1)
            .ok_or(MarkWeightedKError::SizeOverflow)?;
        let product = f64::from(marks[pair.source]) * f64::from(marks[pair.target]);
        product_starts[start].add(product);
        product_ends[end].add(product);
    }

    let mut eligible_centers = marks.len();
    let mut active_pairs = 0_usize;
    let mut active_product_sum = NeumaierSum::new();
    let mut curve = CurveEvaluation::try_with_capacity(radii_um.len())
        .map_err(|_| MarkWeightedKError::AllocationFailed)?;
    for (index, radius_um) in radii_um.iter().copied().enumerate() {
        eligible_centers = eligible_centers
            .checked_sub(eligible_ends[index])
            .ok_or(MarkWeightedKError::SizeOverflow)?;
        active_pairs = active_pairs
            .checked_sub(pair_ends[index])
            .and_then(|value| value.checked_add(pair_starts[index]))
            .ok_or(MarkWeightedKError::SizeOverflow)?;
        active_product_sum.subtract_sum(&product_ends[index]);
        active_product_sum.add_sum(&product_starts[index]);
        let product_sum = if active_pairs == 0 {
            0.0
        } else {
            active_product_sum.total()
        };
        let normalized_weight_sum = product_sum / normalization;
        let denominator = marks
            .len()
            .checked_mul(eligible_centers)
            .ok_or(MarkWeightedKError::SizeOverflow)?;
        let (weighted_k, unweighted_k, expected_random) = if denominator == 0 {
            (None, None, None)
        } else {
            let unweighted = area_um2 * active_pairs as f64 / denominator as f64;
            (
                Some(area_um2 * normalized_weight_sum / denominator as f64),
                Some(unweighted),
                Some(unweighted * expected_weight),
            )
        };
        curve.values.push(weighted_k.unwrap_or(0.0));
        curve.eligible.push(weighted_k.is_some());
        curve.points.push(MarkWeightedKPoint {
            radius_um,
            status: if weighted_k.is_some() {
                MarkWeightedKPointStatus::Available
            } else {
                MarkWeightedKPointStatus::NoEligibleCenters
            },
            eligible_centers,
            directed_pairs: active_pairs,
            mark_product_sum: product_sum,
            normalized_weight_sum,
            weighted_k,
            unweighted_k,
            expected_random_label_weighted_k: expected_random,
            theoretical_k: std::f64::consts::PI * radius_um * radius_um,
            inference_eligible: false,
            lower_weighted_k: None,
            upper_weighted_k: None,
        });
    }
    Ok(curve)
}

pub(crate) fn configuration_digest(config: &MarkWeightedKConfig) -> ContentDigest {
    let mut fields = vec![
        b"marklab-continuous-mark-weighted-k-config-v1".to_vec(),
        config.mark_id.as_str().as_bytes().to_vec(),
    ];
    for radius in &config.radii_um {
        fields.push(radius.to_bits().to_be_bytes().to_vec());
    }
    fields.extend([
        b"product_over_global_arithmetic_mean_squared".to_vec(),
        b"standard_border_reduced_sample".to_vec(),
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

fn mark_statistics_error(
    error: crate::marks::ContinuousMarkCorrelationError,
) -> MarkWeightedKError {
    match error {
        crate::marks::ContinuousMarkCorrelationError::ZeroMarkVariance => {
            MarkWeightedKError::ZeroMarkVariance
        }
        crate::marks::ContinuousMarkCorrelationError::SizeOverflow => {
            MarkWeightedKError::SizeOverflow
        }
        other => MarkWeightedKError::Dependency {
            reason: other.to_string(),
        },
    }
}
