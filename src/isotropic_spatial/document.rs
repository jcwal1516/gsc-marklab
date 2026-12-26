use crate::edge_corrected::document::{
    self, valid_digest, Analysis, DocumentTexts, Limits, Point, Statistic, StoredAnalysis,
};
use crate::result_vocabulary::{
    ArcMeasureOwner, DuplicatePointPolicy, EdgeCorrection, PairTraversal, SpatialExecutionMode,
};

use crate::errors::{MarklabError, Result};

use super::{
    analysis::isotropic_configuration_digest, IsotropicSpatialConfig, IsotropicSpatialResult,
    IsotropicSpatialStatus,
};

pub const ISOTROPIC_SPATIAL_FORMAT: &str = "marklab.isotropic_spatial";
pub const ISOTROPIC_SPATIAL_FORMAT_VERSION: &str = "1";

impl StoredAnalysis for IsotropicSpatialResult {
    const FORMAT: &'static str = ISOTROPIC_SPATIAL_FORMAT;
    const FORMAT_VERSION: &'static str = ISOTROPIC_SPATIAL_FORMAT_VERSION;
    const TEXTS: DocumentTexts = DocumentTexts {
        decoded: "isotropic spatial result",
        encoded: "isotropic result",
        normalized: Some("isotropic"),
        format_error: "isotropic result format differs",
        workflow_error: "isotropic workflow identity is invalid",
    };

    fn validate_document(&self) -> Result<()> {
        validate_analysis(self)
    }
}

fn validate_analysis(analysis: &IsotropicSpatialResult) -> Result<()> {
    let geometry = &analysis.geometry;
    let configuration = &analysis.configuration;
    let limits = configuration.limits;
    let null = &analysis.null_design;
    if analysis.correction != EdgeCorrection::Isotropic
        || !valid_digest(&geometry.logical_digest)
        || geometry.execution_mode != SpatialExecutionMode::Exact
        || geometry.duplicate_policy != DuplicatePointPolicy::Reject
        || geometry.visible_arc_owner != ArcMeasureOwner::ObservationWindow2dSegmentCirclePartition
        || geometry.pair_traversal
            != PairTraversal::ExactStreamingUnorderedPairsWithTwoDirectedArcWeights
        || configuration.radius_count != analysis.curve.len()
        || !valid_digest(&configuration.logical_digest)
    {
        return schema("isotropic estimator identity or configuration is invalid");
    }
    document::validate_analysis(
        Analysis {
            limits: Limits::Isotropic(limits),
            statistic: Statistic::Kl {
                available: analysis.status == IsotropicSpatialStatus::Available,
            },
            window: &analysis.window,
            null,
            inference: analysis.inference.as_ref(),
            point_count: geometry.point_count,
            maximum_radius: geometry.maximum_radius_um,
            observed_pairs: geometry.observed_pair_visits,
            total_pairs: geometry.total_pair_visits,
            observed_evaluations: geometry.observed_visible_arc_evaluations,
            total_evaluations: geometry.total_visible_arc_evaluations,
            total_work: geometry.total_arc_segment_tests,
            auxiliary_work: geometry.total_arc_membership_queries,
            maximum_angles: geometry.maximum_boundary_intersection_angles,
            csr_draws: analysis.csr_candidate_draws,
            curve_count: analysis.curve.len(),
            estimated_storage_bytes: geometry.estimated_storage_bytes,
        },
        analysis.curve.iter().map(|point| Point {
            radius: point.radius_um,
            pairs: point.directed_pairs,
            evaluations: point.visible_arc_evaluations,
            measure: point.visible_arc_fraction_sum,
            weight: point.inverse_visible_arc_fraction_sum,
            value: point.k,
            l: point.l,
            theoretical: point.theoretical_k,
            theoretical_l: point.theoretical_l,
            lower: point.lower_l,
            upper: point.upper_l,
            status: None,
            eligible: false,
        }),
    )?;
    let config = IsotropicSpatialConfig::new(
        analysis.curve.iter().map(|point| point.radius_um).collect(),
        null.simulations,
        null.seed,
        null.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Schema(error.to_string()))?;
    if configuration.logical_digest != isotropic_configuration_digest(&config).to_string() {
        return schema("isotropic configuration digest differs");
    }
    Ok(())
}

fn schema<T>(reason: &str) -> Result<T> {
    Err(MarklabError::Schema(reason.into()))
}
