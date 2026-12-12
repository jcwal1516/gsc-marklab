use marklab_project::ContentDigest;
use serde::{Deserialize, Serialize};

use crate::{
    classical::window_summary,
    isotropic_spatial::edge::IsotropicArcBudget,
    marks::DeclaredScalarPatternInput,
    result_vocabulary::EdgeCorrection,
    spatial::{
        ClassicalWindowSummary, IsotropicSpatialLimits, PairCorrelationKernel,
        PairCorrelationPointStatus,
    },
    ObservationWindow2D,
};

use super::{
    analysis::CrossPairs, CategoricalCrossPairCorrelationConfig,
    CategoricalCrossPairCorrelationError, CategoricalCrossPairCorrelationInference,
};

#[derive(Clone, Debug, PartialEq)]
pub struct IsotropicCategoricalCrossPairCorrelationConfig {
    pub(super) base: CategoricalCrossPairCorrelationConfig,
    pub(super) limits: IsotropicSpatialLimits,
}

impl IsotropicCategoricalCrossPairCorrelationConfig {
    pub fn new(
        base: CategoricalCrossPairCorrelationConfig,
        limits: IsotropicSpatialLimits,
    ) -> Result<Self, CategoricalCrossPairCorrelationError> {
        if limits.maximum_points < base.limits.maximum_points
            || limits.maximum_radii < base.radii_um.len()
            || limits.maximum_retained_bytes < base.limits.maximum_retained_bytes
        {
            return Err(CategoricalCrossPairCorrelationError::InvalidConfig(
                "isotropic ceilings must cover categorical point, radius, and memory limits".into(),
            ));
        }
        Ok(Self { base, limits })
    }

    pub fn base(&self) -> &CategoricalCrossPairCorrelationConfig {
        &self.base
    }

    pub fn isotropic_limits(&self) -> IsotropicSpatialLimits {
        self.limits
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicCategoricalCrossPairCorrelationPoint {
    pub radius_um: f64,
    pub status: PairCorrelationPointStatus,
    pub directed_source_target_pairs_in_support: usize,
    pub visible_arc_evaluations: usize,
    pub visible_arc_fraction_sum: f64,
    pub inverse_visible_arc_weighted_kernel_sum: f64,
    pub cross_g: Option<f64>,
    pub theoretical_cross_g: f64,
    pub inference_eligible: bool,
    pub lower_cross_g: Option<f64>,
    pub upper_cross_g: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicCategoricalCrossPairCorrelationResult {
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
    pub visible_arc_evaluations: usize,
    pub arc_segment_tests: usize,
    pub arc_membership_queries: usize,
    pub maximum_boundary_intersection_angles: usize,
    pub estimated_storage_bytes: usize,
    pub configuration_digest: String,
    pub curve: Vec<IsotropicCategoricalCrossPairCorrelationPoint>,
    pub inference: CategoricalCrossPairCorrelationInference,
}

pub fn isotropic_categorical_cross_pair_correlation(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &IsotropicCategoricalCrossPairCorrelationConfig,
) -> Result<IsotropicCategoricalCrossPairCorrelationResult, CategoricalCrossPairCorrelationError> {
    let base = &config.base;
    let pairs = CrossPairs::prepare(input, window, base)?;
    let mut budget = IsotropicArcBudget::new(config.limits, window);
    let fit = pairs.corrected(
        &mut budget,
        config.limits.maximum_retained_bytes,
        |point| IsotropicCategoricalCrossPairCorrelationPoint {
            radius_um: point.radius_um,
            status: point.status,
            directed_source_target_pairs_in_support: point.count,
            visible_arc_evaluations: point.count,
            visible_arc_fraction_sum: point.measure_sum,
            inverse_visible_arc_weighted_kernel_sum: point.weighted_sum,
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
    Ok(IsotropicCategoricalCrossPairCorrelationResult {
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
        edge_correction: EdgeCorrection::Isotropic,
        geometry_digest: pairs.plan.geometry.logical_digest().to_string(),
        pair_plan_digest: pairs.plan.digest.to_string(),
        retained_directed_pair_count: pairs.plan.pairs.len(),
        observed_unordered_pair_visits: budget.pair_visits,
        visible_arc_evaluations: budget.visible_arc_evaluations,
        arc_segment_tests: budget.arc_segment_tests,
        arc_membership_queries: budget.arc_membership_queries,
        maximum_boundary_intersection_angles: budget.maximum_intersection_angles,
        estimated_storage_bytes: fit.estimated_storage_bytes,
        configuration_digest: configuration_digest(config).to_string(),
        curve: fit.curve,
        inference: fit.inference,
    })
}

pub(crate) fn configuration_digest(
    config: &IsotropicCategoricalCrossPairCorrelationConfig,
) -> ContentDigest {
    let base = super::configuration_digest(&config.base);
    let limits = config.limits;
    ContentDigest::from_framed([
        b"marklab-isotropic-categorical-cross-g-config-v1".as_slice(),
        base.as_bytes(),
        &(limits.maximum_points as u128).to_be_bytes(),
        &(limits.maximum_radii as u128).to_be_bytes(),
        &(limits.maximum_pair_visits as u128).to_be_bytes(),
        &(limits.maximum_visible_arc_evaluations as u128).to_be_bytes(),
        &(limits.maximum_arc_segment_tests as u128).to_be_bytes(),
        &(limits.maximum_arc_membership_queries as u128).to_be_bytes(),
        &(limits.maximum_csr_draws as u128).to_be_bytes(),
        &(limits.maximum_retained_bytes as u128).to_be_bytes(),
    ])
}
