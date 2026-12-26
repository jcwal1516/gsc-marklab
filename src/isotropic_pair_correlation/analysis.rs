use crate::edge_corrected::{
    evaluate_curve, inference::conditional_csr_envelope, prepare_geometry, retained_bytes,
    unavailable_curve, CorrectedRadius,
};
use crate::result_vocabulary::{
    ArcMeasureOwner, DuplicatePointPolicy, EdgeCorrection, PairTraversal, SpatialExecutionMode,
};
use marklab_project::ContentDigest;

use crate::{
    classical::{window_summary, ClassicalNullDesign},
    common::{digest::DigestFields, seeds::SeedEndpoint},
    isotropic_spatial::edge::IsotropicArcBudget,
    spatial::{IsotropicSpatialError, PairCorrelationKernel, PairCorrelationPointStatus},
    ObservationWindow2D, Pattern,
};

use super::types::*;

pub fn analyze_isotropic_pair_correlation(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &IsotropicPairCorrelationConfig,
) -> Result<IsotropicPairCorrelationResult, IsotropicSpatialError> {
    let prepared = prepare_geometry::<IsotropicArcBudget>(pattern, window, config.limits, || {
        retained_bytes::<IsotropicArcBudget, IsotropicPairCorrelationPoint>(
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
    let configuration = IsotropicPairCorrelationConfigurationSummary {
        radius_count: config.radii_um.len(),
        logical_digest: isotropic_pair_correlation_configuration_digest(config).to_string(),
        limits: config.limits,
    };
    let mut geometry = IsotropicPairCorrelationGeometrySummary {
        point_count: pattern.len(),
        maximum_query_radius_um,
        observed_pair_visits: 0,
        total_pair_visits: 0,
        observed_visible_arc_evaluations: 0,
        total_visible_arc_evaluations: 0,
        total_arc_segment_tests: 0,
        total_arc_membership_queries: 0,
        maximum_boundary_intersection_angles: 0,
        estimated_storage_bytes: prepared.estimated_storage_bytes,
        logical_digest: prepared.logical_digest,
        execution_mode: SpatialExecutionMode::Exact,
        duplicate_policy: DuplicatePointPolicy::Reject,
        visible_arc_owner: ArcMeasureOwner::ObservationWindow2dSegmentCirclePartition,
        pair_traversal:
            PairTraversal::ExactStreamingUnorderedCompactSupportPairsWithTwoDirectedArcWeights,
    };
    let (curve, inference, csr_candidate_draws) = if pattern.len() < 2 {
        (
            unavailable_curve(&config.radii_um, pair_correlation_point),
            None,
            0,
        )
    } else {
        let mut budget = IsotropicArcBudget::new(config.limits, window);
        let evaluate = |x: &[f64], y: &[f64], budget: &mut IsotropicArcBudget| {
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
        geometry.observed_visible_arc_evaluations = budget.visible_arc_evaluations;
        let result = conditional_csr_envelope(
            window,
            &null_design,
            prepared.limits,
            SeedEndpoint::IsotropicPairCorrelationCsr,
            observed,
            |x, y| evaluate(x, y, &mut budget),
            |point, lower, upper| {
                point.inference_eligible = true;
                point.lower_g = Some(lower);
                point.upper_g = Some(upper);
            },
        )?;
        geometry.total_pair_visits = budget.pair_visits;
        geometry.total_visible_arc_evaluations = budget.visible_arc_evaluations;
        geometry.total_arc_segment_tests = budget.arc_segment_tests;
        geometry.total_arc_membership_queries = budget.arc_membership_queries;
        geometry.maximum_boundary_intersection_angles = budget.maximum_intersection_angles;
        (result.curve, result.inference, result.candidate_draws)
    };
    Ok(IsotropicPairCorrelationResult {
        case_id: pattern.meta.case_id.clone(),
        timepoint: pattern.meta.timepoint.clone(),
        correction: EdgeCorrection::Isotropic,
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

fn pair_correlation_point(estimate: CorrectedRadius) -> IsotropicPairCorrelationPoint {
    IsotropicPairCorrelationPoint {
        radius_um: estimate.radius_um,
        status: if estimate.ordered_pairs == 0 {
            PairCorrelationPointStatus::NoPairsInKernelSupport
        } else {
            PairCorrelationPointStatus::Available
        },
        directed_pairs_in_support: estimate.ordered_pairs,
        visible_arc_evaluations: estimate.evaluations,
        visible_arc_fraction_sum: estimate.measure_sum,
        inverse_visible_arc_weighted_kernel_sum: estimate.weighted_sum,
        g: estimate.statistic,
        theoretical_g: 1.0,
        inference_eligible: false,
        lower_g: None,
        upper_g: None,
    }
}

pub(crate) fn isotropic_pair_correlation_configuration_digest(
    config: &IsotropicPairCorrelationConfig,
) -> ContentDigest {
    DigestFields::new(b"marklab-isotropic-pair-correlation-configuration-v1")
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
            config.limits.maximum_visible_arc_evaluations,
            config.limits.maximum_arc_segment_tests,
            config.limits.maximum_arc_membership_queries,
            config.limits.maximum_csr_draws,
            config.limits.maximum_retained_bytes,
        ])
        .finish()
}
