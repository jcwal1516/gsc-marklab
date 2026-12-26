use crate::edge_corrected::document::{
    self, valid_digest, Analysis, DocumentTexts, Limits, Point, Statistic, StoredAnalysis,
};
use crate::result_vocabulary::{
    DuplicatePointPolicy, EdgeCorrection, OverlapMeasureOwner, PairTraversal, SpatialExecutionMode,
};

use crate::{
    errors::{MarklabError, Result},
    spatial::{
        PairCorrelationKernel, TranslationPairCorrelationConfig, TranslationPairCorrelationResult,
    },
};

use super::analysis::translation_pair_correlation_configuration_digest;

pub const TRANSLATION_PAIR_CORRELATION_FORMAT: &str = "marklab.translation_pair_correlation";
pub const TRANSLATION_PAIR_CORRELATION_FORMAT_VERSION: &str = "1";

impl StoredAnalysis for TranslationPairCorrelationResult {
    const FORMAT: &'static str = TRANSLATION_PAIR_CORRELATION_FORMAT;
    const FORMAT_VERSION: &'static str = TRANSLATION_PAIR_CORRELATION_FORMAT_VERSION;
    const TEXTS: DocumentTexts = DocumentTexts {
        decoded: "translation pair-correlation result",
        encoded: "translation pair-correlation result",
        normalized: None,
        format_error: "translation pair-correlation format differs",
        workflow_error: "translation pair-correlation workflow identity is invalid",
    };

    fn validate_document(&self) -> Result<()> {
        validate_analysis(self)
    }
}

fn validate_analysis(analysis: &TranslationPairCorrelationResult) -> Result<()> {
    let geometry = &analysis.geometry;
    let configuration = &analysis.configuration;
    let limits = configuration.limits;
    let null = &analysis.null_design;
    if analysis.correction != EdgeCorrection::Translation
        || analysis.kernel != PairCorrelationKernel::Epanechnikov
        || !analysis.bandwidth_um.is_finite()
        || analysis.bandwidth_um <= 0.0
        || analysis.randomization_unit
            != crate::spatial::ClassicalRandomizationUnit::WholeLocationPattern
        || !valid_digest(&geometry.logical_digest)
        || geometry.execution_mode != SpatialExecutionMode::Exact
        || geometry.duplicate_policy != DuplicatePointPolicy::Reject
        || geometry.overlap_owner
            != OverlapMeasureOwner::ObservationWindow2dExactBooleanIntersection
        || geometry.pair_traversal
            != PairTraversal::ExactStreamingUnorderedCompactSupportPairsWithBothOrderedWeights
        || configuration.radius_count != analysis.curve.len()
        || !valid_digest(&configuration.logical_digest)
    {
        return schema("translation estimator identity or configuration is invalid");
    }
    document::validate_analysis(
        Analysis {
            limits: Limits::Translation(limits),
            statistic: Statistic::PairCorrelation {
                bandwidth: analysis.bandwidth_um,
            },
            window: &analysis.window,
            null,
            inference: analysis.inference.as_ref(),
            point_count: geometry.point_count,
            maximum_radius: geometry.maximum_query_radius_um,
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
            pairs: point.ordered_pairs_in_support,
            evaluations: point.overlap_evaluations,
            measure: point.translation_overlap_area_sum_um2,
            weight: point.translation_weighted_kernel_sum,
            value: point.g,
            l: None,
            theoretical: point.theoretical_g,
            theoretical_l: 0.0,
            lower: point.lower_g,
            upper: point.upper_g,
            status: Some(point.status),
            eligible: point.inference_eligible,
        }),
    )?;
    let config = TranslationPairCorrelationConfig::new(
        analysis.curve.iter().map(|point| point.radius_um).collect(),
        analysis.bandwidth_um,
        null.simulations,
        null.seed,
        null.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Schema(error.to_string()))?;
    if configuration.logical_digest
        != translation_pair_correlation_configuration_digest(&config).to_string()
    {
        return schema("translation configuration digest differs");
    }
    Ok(())
}

fn schema<T>(reason: &str) -> Result<T> {
    Err(MarklabError::Schema(reason.into()))
}
