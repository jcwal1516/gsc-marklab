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
    data::Pattern,
    geom::window::ObservationWindow2D,
};

use super::{edge::TranslationOverlapBudget, types::*};

pub fn analyze_translation_spatial_pattern(
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &TranslationSpatialConfig,
) -> Result<TranslationSpatialResult, TranslationSpatialError> {
    let prepared =
        prepare_geometry::<TranslationOverlapBudget>(pattern, window, config.limits, || {
            retained_bytes::<TranslationOverlapBudget, TranslationKlPoint>(
                pattern.len(),
                window,
                config.limits,
                config.radii_um.len(),
                config.simulations,
            )
        })?;
    let maximum_radius_um = *config.radii_um.last().expect("validated radii");
    let null_design = ClassicalNullDesign::conditional_csr(
        pattern,
        config.simulations,
        config.seed,
        config.alpha,
    );
    let configuration = TranslationConfigurationSummary {
        radius_count: config.radii_um.len(),
        logical_digest: translation_configuration_digest(config).to_string(),
        limits: config.limits,
    };
    let mut geometry = TranslationGeometrySummary {
        point_count: pattern.len(),
        maximum_radius_um,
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
        pair_traversal: PairTraversal::ExactStreamingUnorderedPairsWithBothOrderedWeights,
    };
    let (status, curve, inference, csr_candidate_draws) = if pattern.len() < 2 {
        (
            TranslationSpatialStatus::InsufficientPoints,
            unavailable_curve(&config.radii_um, kl_point),
            None,
            0,
        )
    } else {
        let mut budget = TranslationOverlapBudget::new(config.limits, window)?;
        let evaluate = |x: &[f64], y: &[f64], budget: &mut TranslationOverlapBudget| {
            evaluate_curve(x, y, window, &config.radii_um, None, budget, kl_point)
        };
        let observed = evaluate(&pattern.x_um, &pattern.y_um, &mut budget)?;
        geometry.observed_pair_visits = budget.pair_visits;
        geometry.observed_overlap_evaluations = budget.overlap_evaluations;
        let result = conditional_csr_envelope(
            window,
            &null_design,
            prepared.limits,
            SeedEndpoint::TranslationSpatialCsr,
            observed,
            |x, y| evaluate(x, y, &mut budget),
            |point, lower, upper| {
                point.lower_l = Some(lower);
                point.upper_l = Some(upper);
            },
        )?;
        geometry.total_pair_visits = budget.pair_visits;
        geometry.total_overlap_evaluations = budget.overlap_evaluations;
        geometry.total_overlap_candidate_work = budget.overlap_candidate_work;
        geometry.maximum_overlap_output_vertices_observed = budget.maximum_output_vertices;
        (
            TranslationSpatialStatus::Available,
            result.curve,
            result.inference,
            result.candidate_draws,
        )
    };
    Ok(TranslationSpatialResult {
        case_id: pattern.meta.case_id.clone(),
        timepoint: pattern.meta.timepoint.clone(),
        correction: EdgeCorrection::Translation,
        status,
        window: window_summary(window.descriptor()),
        geometry,
        configuration,
        null_design,
        curve,
        inference,
        csr_candidate_draws,
    })
}

fn kl_point(estimate: CorrectedRadius) -> TranslationKlPoint {
    TranslationKlPoint {
        radius_um: estimate.radius_um,
        ordered_pairs: estimate.ordered_pairs,
        overlap_evaluations: estimate.evaluations,
        translation_overlap_area_sum_um2: estimate.measure_sum,
        translation_weight_sum: estimate.weighted_sum,
        k: estimate.statistic,
        l: estimate.tested,
        theoretical_k: std::f64::consts::PI * estimate.radius_um * estimate.radius_um,
        theoretical_l: estimate.radius_um,
        lower_l: None,
        upper_l: None,
    }
}

pub(super) fn translation_configuration_digest(config: &TranslationSpatialConfig) -> ContentDigest {
    DigestFields::new(b"marklab-translation-spatial-configuration-v1")
        .count(config.radii_um.len())
        .floats(&config.radii_um)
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
