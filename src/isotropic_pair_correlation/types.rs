use crate::result_vocabulary::{
    ArcMeasureOwner, DuplicatePointPolicy, EdgeCorrection, PairTraversal, SpatialExecutionMode,
};
use serde::{Deserialize, Serialize};

use crate::spatial::{
    ClassicalInferenceSummary, ClassicalNullDesign, ClassicalWindowSummary, IsotropicSpatialError,
    IsotropicSpatialLimits, PairCorrelationKernel, PairCorrelationPointStatus,
};

#[derive(Clone, Debug, PartialEq)]
pub struct IsotropicPairCorrelationConfig {
    pub(super) radii_um: Box<[f64]>,
    pub(super) bandwidth_um: f64,
    pub(super) simulations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: IsotropicSpatialLimits,
}

impl IsotropicPairCorrelationConfig {
    pub fn new(
        radii_um: Vec<f64>,
        bandwidth_um: f64,
        simulations: usize,
        seed: u64,
        alpha: f64,
        limits: IsotropicSpatialLimits,
    ) -> Result<Self, IsotropicSpatialError> {
        crate::spatial_config::CsrCurve::PairCorrelation { bandwidth_um }.validate(
            &radii_um,
            limits.maximum_radii,
            simulations,
            alpha,
            |reason| IsotropicSpatialError::InvalidConfig { reason },
            IsotropicSpatialError::SizeOverflow,
        )?;
        Ok(Self {
            radii_um: radii_um.into_boxed_slice(),
            bandwidth_um,
            simulations,
            seed,
            alpha,
            limits,
        })
    }

    pub fn radii_um(&self) -> &[f64] {
        &self.radii_um
    }
    /// Positive Epanechnikov half-bandwidth.
    pub fn bandwidth_um(&self) -> f64 {
        self.bandwidth_um
    }
    pub fn simulations(&self) -> usize {
        self.simulations
    }
    pub fn seed(&self) -> u64 {
        self.seed
    }
    pub fn alpha(&self) -> f64 {
        self.alpha
    }
    pub fn limits(&self) -> IsotropicSpatialLimits {
        self.limits
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicPairCorrelationPoint {
    pub radius_um: f64,
    pub status: PairCorrelationPointStatus,
    /// Directed distinct pairs within strict compact support.
    pub directed_pairs_in_support: usize,
    pub visible_arc_evaluations: usize,
    pub visible_arc_fraction_sum: f64,
    /// Sum of kernel weights divided by each directed visible fraction.
    pub inverse_visible_arc_weighted_kernel_sum: f64,
    pub g: Option<f64>,
    pub theoretical_g: f64,
    pub inference_eligible: bool,
    pub lower_g: Option<f64>,
    pub upper_g: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicPairCorrelationGeometrySummary {
    pub point_count: usize,
    /// Largest radius plus the explicit half-bandwidth.
    pub maximum_query_radius_um: f64,
    /// Unordered observed-pattern pairs inspected.
    pub observed_pair_visits: usize,
    /// Unordered pairs inspected across observed and null patterns.
    pub total_pair_visits: usize,
    pub observed_visible_arc_evaluations: usize,
    pub total_visible_arc_evaluations: usize,
    pub total_arc_segment_tests: usize,
    pub total_arc_membership_queries: usize,
    pub maximum_boundary_intersection_angles: usize,
    pub estimated_storage_bytes: usize,
    pub logical_digest: String,
    pub execution_mode: SpatialExecutionMode,
    pub duplicate_policy: DuplicatePointPolicy,
    pub visible_arc_owner: ArcMeasureOwner,
    pub pair_traversal: PairTraversal,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicPairCorrelationConfigurationSummary {
    pub radius_count: usize,
    pub logical_digest: String,
    pub limits: IsotropicSpatialLimits,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicPairCorrelationResult {
    pub case_id: String,
    pub timepoint: String,
    pub correction: EdgeCorrection,
    pub kernel: PairCorrelationKernel,
    /// Positive physical half-bandwidth.
    pub bandwidth_um: f64,
    pub window: ClassicalWindowSummary,
    pub geometry: IsotropicPairCorrelationGeometrySummary,
    pub configuration: IsotropicPairCorrelationConfigurationSummary,
    pub null_design: ClassicalNullDesign,
    pub randomization_unit: crate::spatial::ClassicalRandomizationUnit,
    pub curve: Vec<IsotropicPairCorrelationPoint>,
    pub inference: Option<ClassicalInferenceSummary>,
    pub csr_candidate_draws: usize,
}
