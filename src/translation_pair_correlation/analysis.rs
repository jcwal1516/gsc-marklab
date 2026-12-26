use crate::edge_corrected::{
    evaluate_curve, inference::conditional_csr_envelope, prepare_geometry, retained_bytes,
    unavailable_curve, CorrectedRadius,
};
use crate::result_vocabulary::{
    DuplicatePointPolicy, EdgeCorrection, OverlapMeasureOwner, PairTraversal, SpatialExecutionMode,
};
use marklab_project::ContentDigest;

use crate::{
    classical::{window_summary, ClassicalNullDesign},
    common::{digest::DigestFields, seeds::SeedEndpoint},
    spatial::{PairCorrelationKernel, PairCorrelationPointStatus, TranslationSpatialError},
    translation_spatial::edge::TranslationOverlapBudget,
    ObservationWindow2D, Pattern,
};

use super::types::*;

pub fn analyze_translation_pair_correlation(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &TranslationPairCorrelationConfig,
) -> Result<TranslationPairCorrelationResult, TranslationSpatialError> {
    let prepared =
        prepare_geometry::<TranslationOverlapBudget>(pattern, window, config.limits, || {
            retained_bytes::<TranslationOverlapBudget, TranslationPairCorrelationPoint>(
                pattern.len(),
                window,
                config.limits,
                config.radii_um.len(),
                config.simulations,
            )
        })?;
    let null_design = ClassicalNullDesign::conditional_csr(
        pattern,
        config.simulations,
        config.seed,
        config.alpha,
    );
    let maximum_query_radius_um = config.radii_um[config.radii_um.len() - 1] + config.bandwidth_um;
    let configuration = TranslationPairCorrelationConfigurationSummary {
        radius_count: config.radii_um.len(),
        logical_digest: translation_pair_correlation_configuration_digest(config).to_string(),
        limits: config.limits,
    };
    let mut geometry = TranslationPairCorrelationGeometrySummary {
        point_count: pattern.len(),
        maximum_query_radius_um,
        observed_pair_visits: 0,
        total_pair_visits: 0,
        observed_overlap_evaluations: 0,
        total_overlap_evaluations: 0,
        total_overlap_candidate_work: 0,
        maximum_overlap_output_vertices_observed: 0,
        estimated_storage_bytes: prepared.estimated_storage_bytes,
        logical_digest: prepared.logical_digest,
        execution_mode: SpatialExecutionMode::Exact,
        duplicate_policy: DuplicatePointPolicy::Reject,
        overlap_owner: OverlapMeasureOwner::ObservationWindow2dExactBooleanIntersection,
        pair_traversal:
            PairTraversal::ExactStreamingUnorderedCompactSupportPairsWithBothOrderedWeights,
    };
    let (curve, inference, csr_candidate_draws) = if pattern.len() < 2 {
        (
            unavailable_curve(&config.radii_um, pair_correlation_point),
            None,
            0,
        )
    } else {
        let mut budget = TranslationOverlapBudget::new(config.limits, window)?;
        let evaluate = |x: &[f64], y: &[f64], budget: &mut TranslationOverlapBudget| {
            evaluate_curve(
                x,
                y,
                window,
                &config.radii_um,
                Some(config.bandwidth_um),
                budget,
                pair_correlation_point,
            )
        };
        let observed = evaluate(&pattern.x_um, &pattern.y_um, &mut budget)?;
        geometry.observed_pair_visits = budget.pair_visits;
        geometry.observed_overlap_evaluations = budget.overlap_evaluations;
        let result = conditional_csr_envelope(
            window,
            &null_design,
            prepared.limits,
            SeedEndpoint::TranslationPairCorrelationCsr,
            observed,
            |x, y| evaluate(x, y, &mut budget),
            |point, lower, upper| {
                point.inference_eligible = true;
                point.lower_g = Some(lower);
                point.upper_g = Some(upper);
            },
        )?;
        geometry.total_pair_visits = budget.pair_visits;
        geometry.total_overlap_evaluations = budget.overlap_evaluations;
        geometry.total_overlap_candidate_work = budget.overlap_candidate_work;
        geometry.maximum_overlap_output_vertices_observed = budget.maximum_output_vertices;
        (result.curve, result.inference, result.candidate_draws)
    };
    Ok(TranslationPairCorrelationResult {
        case_id: pattern.meta.case_id.clone(),
        timepoint: pattern.meta.timepoint.clone(),
        correction: EdgeCorrection::Translation,
        kernel: PairCorrelationKernel::Epanechnikov,
        bandwidth_um: config.bandwidth_um,
        window: window_summary(window.descriptor()),
        geometry,
        configuration,
        null_design,
        randomization_unit: crate::spatial::ClassicalRandomizationUnit::WholeLocationPattern,
        curve,
        inference,
        csr_candidate_draws,
    })
}

fn pair_correlation_point(estimate: CorrectedRadius) -> TranslationPairCorrelationPoint {
    TranslationPairCorrelationPoint {
        radius_um: estimate.radius_um,
        status: if estimate.ordered_pairs == 0 {
            PairCorrelationPointStatus::NoPairsInKernelSupport
        } else {
            PairCorrelationPointStatus::Available
        },
        ordered_pairs_in_support: estimate.ordered_pairs,
        overlap_evaluations: estimate.evaluations,
        translation_overlap_area_sum_um2: estimate.measure_sum,
        translation_weighted_kernel_sum: estimate.weighted_sum,
        g: estimate.statistic,
        theoretical_g: 1.0,
        inference_eligible: false,
        lower_g: None,
        upper_g: None,
    }
}

pub(crate) fn translation_pair_correlation_configuration_digest(
    config: &TranslationPairCorrelationConfig,
) -> ContentDigest {
    DigestFields::new(b"marklab-translation-pair-correlation-configuration-v1")
        .count(config.radii_um.len())
        .floats(&config.radii_um)
        .float(config.bandwidth_um)
        .count(config.simulations)
        .seed(config.seed)
        .float(config.alpha)
        .counts([
            config.limits.maximum_points,
            config.limits.maximum_radii,
            config.limits.maximum_pair_visits,
            config.limits.maximum_overlap_evaluations,
            config.limits.maximum_overlap_candidate_work,
            config.limits.maximum_overlap_output_vertices,
            config.limits.maximum_csr_draws,
            config.limits.maximum_retained_bytes,
        ])
        .finish()
}
