use marklab_project::ContentDigest;
use serde::{Deserialize, Serialize};

use crate::{
    classical::window_summary,
    marks::DeclaredScalarPatternInput,
    result_vocabulary::EdgeCorrection,
    spatial::{
        ClassicalWindowSummary, PairCorrelationKernel, PairCorrelationPointStatus,
        TranslationSpatialLimits,
    },
    translation_spatial::edge::{preflight_overlap_complexity, TranslationOverlapBudget},
    ObservationWindow2D,
};

use super::{
    analysis::{dependency, CrossPairs},
    CategoricalCrossPairCorrelationError, CategoricalCrossPairCorrelationInference,
};

/// Standard categorical cross-g controls plus exact polygon-translation ceilings.
#[derive(Clone, Debug, PartialEq)]
pub struct TranslationCategoricalCrossPairCorrelationConfig {
    base: super::CategoricalCrossPairCorrelationConfig,
    translation_limits: TranslationSpatialLimits,
}

impl TranslationCategoricalCrossPairCorrelationConfig {
    /// Bind an already validated directed categorical design to exact translation work limits.
    pub fn new(
        base: super::CategoricalCrossPairCorrelationConfig,
        translation_limits: TranslationSpatialLimits,
    ) -> Result<Self, CategoricalCrossPairCorrelationError> {
        if translation_limits.maximum_points < base.limits.maximum_points
            || translation_limits.maximum_radii < base.radii_um.len()
            || translation_limits.maximum_retained_bytes < base.limits.maximum_retained_bytes
        {
            return Err(CategoricalCrossPairCorrelationError::InvalidConfig(
                "translation ceilings must cover the categorical point, radius, and memory design"
                    .into(),
            ));
        }
        Ok(Self {
            base,
            translation_limits,
        })
    }

    pub fn base(&self) -> &super::CategoricalCrossPairCorrelationConfig {
        &self.base
    }

    pub fn translation_limits(&self) -> TranslationSpatialLimits {
        self.translation_limits
    }
}

/// One radius of exact translation-corrected directed categorical cross-g.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationCategoricalCrossPairCorrelationPoint {
    pub radius_um: f64,
    pub status: PairCorrelationPointStatus,
    pub directed_source_target_pairs_in_support: usize,
    pub overlap_evaluations: usize,
    pub translation_overlap_area_sum_um2: f64,
    pub translation_weighted_kernel_sum: f64,
    pub cross_g: Option<f64>,
    pub theoretical_cross_g: f64,
    pub inference_eligible: bool,
    pub lower_cross_g: Option<f64>,
    pub upper_cross_g: Option<f64>,
}

/// Complete exact translation-corrected directed categorical cross-g result.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationCategoricalCrossPairCorrelationResult {
    pub mark_id: String,
    #[serde(with = "crate::measurement_status_wire")]
    pub measurement_status: marklab_data::MeasurementStatus,
    pub coordinate_frame_id: String,
    pub window: ClassicalWindowSummary,
    pub source_level: String,
    pub target_level: String,
    pub source_count: usize,
    pub target_count: usize,
    pub kernel: PairCorrelationKernel,
    pub bandwidth_um: f64,
    pub edge_correction: EdgeCorrection,
    pub geometry_digest: String,
    pub pair_plan_digest: String,
    pub retained_directed_pair_count: usize,
    pub observed_unordered_pair_visits: usize,
    pub overlap_evaluations: usize,
    pub overlap_candidate_work: usize,
    pub maximum_overlap_output_vertices_observed: usize,
    pub estimated_storage_bytes: usize,
    pub configuration_digest: String,
    pub curve: Vec<TranslationCategoricalCrossPairCorrelationPoint>,
    pub inference: CategoricalCrossPairCorrelationInference,
}

/// Estimate exact polygon translation-corrected directed categorical cross-g.
pub fn translation_categorical_cross_pair_correlation(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &TranslationCategoricalCrossPairCorrelationConfig,
) -> Result<TranslationCategoricalCrossPairCorrelationResult, CategoricalCrossPairCorrelationError>
{
    let base = &config.base;
    preflight_overlap_complexity(window, config.translation_limits).map_err(dependency)?;
    let pairs = CrossPairs::prepare(input, window, base)?;
    let mut budget =
        TranslationOverlapBudget::new(config.translation_limits, window).map_err(dependency)?;
    let fit = pairs.corrected(
        &mut budget,
        config.translation_limits.maximum_retained_bytes,
        |point| TranslationCategoricalCrossPairCorrelationPoint {
            radius_um: point.radius_um,
            status: point.status,
            directed_source_target_pairs_in_support: point.count,
            overlap_evaluations: point.count,
            translation_overlap_area_sum_um2: point.measure_sum,
            translation_weighted_kernel_sum: point.weighted_sum,
            cross_g: Some(point.cross_g),
            theoretical_cross_g: 1.0,
            inference_eligible: false,
            lower_cross_g: None,
            upper_cross_g: None,
        },
        |point, lower, upper| {
            point.inference_eligible = true;
            point.lower_cross_g = Some(lower);
            point.upper_cross_g = Some(upper);
        },
    )?;
    Ok(TranslationCategoricalCrossPairCorrelationResult {
        mark_id: pairs.mark_id.as_str().into(),
        measurement_status: fit.measurement_status,
        coordinate_frame_id: input.coordinate_frame_id().as_str().into(),
        window: window_summary(window.descriptor()),
        source_level: base.source_level.clone(),
        target_level: base.target_level.clone(),
        source_count: pairs.source_count,
        target_count: pairs.target_count,
        kernel: PairCorrelationKernel::Epanechnikov,
        bandwidth_um: base.bandwidth_um,
        edge_correction: EdgeCorrection::Translation,
        geometry_digest: pairs.plan.geometry.logical_digest().to_string(),
        pair_plan_digest: pairs.plan.digest.to_string(),
        retained_directed_pair_count: pairs.plan.pairs.len(),
        observed_unordered_pair_visits: budget.pair_visits,
        overlap_evaluations: budget.overlap_evaluations,
        overlap_candidate_work: budget.overlap_candidate_work,
        maximum_overlap_output_vertices_observed: budget.maximum_output_vertices,
        estimated_storage_bytes: fit.estimated_storage_bytes,
        configuration_digest: configuration_digest(config).to_string(),
        curve: fit.curve,
        inference: fit.inference,
    })
}

pub(crate) fn configuration_digest(
    config: &TranslationCategoricalCrossPairCorrelationConfig,
) -> ContentDigest {
    let base = super::configuration_digest(&config.base);
    let limits = config.translation_limits;
    ContentDigest::from_framed([
        b"marklab-translation-categorical-cross-g-config-v1".as_slice(),
        base.as_bytes(),
        &(limits.maximum_points as u128).to_be_bytes(),
        &(limits.maximum_radii as u128).to_be_bytes(),
        &(limits.maximum_pair_visits as u128).to_be_bytes(),
        &(limits.maximum_overlap_evaluations as u128).to_be_bytes(),
        &(limits.maximum_overlap_candidate_work as u128).to_be_bytes(),
        &(limits.maximum_overlap_output_vertices as u128).to_be_bytes(),
        &(limits.maximum_csr_draws as u128).to_be_bytes(),
        &(limits.maximum_retained_bytes as u128).to_be_bytes(),
    ])
}
