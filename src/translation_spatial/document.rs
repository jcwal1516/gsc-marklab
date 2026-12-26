use crate::edge_corrected::document::{
    self, valid_digest, Analysis, DocumentTexts, Limits, Point, Statistic, StoredAnalysis,
};
use crate::result_vocabulary::{
    DuplicatePointPolicy, EdgeCorrection, OverlapMeasureOwner, PairTraversal, SpatialExecutionMode,
};

use crate::errors::{MarklabError, Result};

use super::{
    analysis::translation_configuration_digest, TranslationSpatialConfig, TranslationSpatialResult,
    TranslationSpatialStatus,
};

pub const TRANSLATION_SPATIAL_FORMAT: &str = "marklab.translation_spatial";
pub const TRANSLATION_SPATIAL_FORMAT_VERSION: &str = "1";

impl StoredAnalysis for TranslationSpatialResult {
    const FORMAT: &'static str = TRANSLATION_SPATIAL_FORMAT;
    const FORMAT_VERSION: &'static str = TRANSLATION_SPATIAL_FORMAT_VERSION;
    const TEXTS: DocumentTexts = DocumentTexts {
        decoded: "translation spatial result",
        encoded: "translation result",
        normalized: None,
        format_error: "translation result format differs",
        workflow_error: "translation workflow identity is invalid",
    };

    fn validate_document(&self) -> Result<()> {
        validate_analysis(self)
    }
}

fn validate_analysis(analysis: &TranslationSpatialResult) -> Result<()> {
    let geometry = &analysis.geometry;
    let configuration = &analysis.configuration;
    let limits = configuration.limits;
    let null = &analysis.null_design;
    if analysis.correction != EdgeCorrection::Translation
        || !valid_digest(&geometry.logical_digest)
        || geometry.execution_mode != SpatialExecutionMode::Exact
        || geometry.duplicate_policy != DuplicatePointPolicy::Reject
        || geometry.overlap_owner
            != OverlapMeasureOwner::ObservationWindow2dExactBooleanIntersection
        || geometry.pair_traversal
            != PairTraversal::ExactStreamingUnorderedPairsWithBothOrderedWeights
        || configuration.radius_count != analysis.curve.len()
        || !valid_digest(&configuration.logical_digest)
    {
        return schema("translation estimator identity or configuration is invalid");
    }
    document::validate_analysis(
        Analysis {
            limits: Limits::Translation(limits),
            statistic: Statistic::Kl {
                available: analysis.status == TranslationSpatialStatus::Available,
            },
            window: &analysis.window,
            null,
            inference: analysis.inference.as_ref(),
            point_count: geometry.point_count,
            maximum_radius: geometry.maximum_radius_um,
            observed_pairs: geometry.observed_pair_visits,
            total_pairs: geometry.total_pair_visits,
            observed_evaluations: geometry.observed_overlap_evaluations,
            total_evaluations: geometry.total_overlap_evaluations,
            total_work: geometry.total_overlap_candidate_work,
            auxiliary_work: geometry.maximum_overlap_output_vertices_observed,
            maximum_angles: 0,
            csr_draws: analysis.csr_candidate_draws,
            curve_count: analysis.curve.len(),
            estimated_storage_bytes: geometry.estimated_storage_bytes,
        },
        analysis.curve.iter().map(|point| Point {
            radius: point.radius_um,
            pairs: point.ordered_pairs,
            evaluations: point.overlap_evaluations,
            measure: point.translation_overlap_area_sum_um2,
            weight: point.translation_weight_sum,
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
    let config = TranslationSpatialConfig::new(
        analysis.curve.iter().map(|point| point.radius_um).collect(),
        null.simulations,
        null.seed,
        null.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Schema(error.to_string()))?;
    if configuration.logical_digest != translation_configuration_digest(&config).to_string() {
        return schema("translation configuration digest differs");
    }
    Ok(())
}

fn schema<T>(reason: &str) -> Result<T> {
    Err(MarklabError::Schema(reason.into()))
}
