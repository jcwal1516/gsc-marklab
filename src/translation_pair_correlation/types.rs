use crate::result_vocabulary::{
    DuplicatePointPolicy, EdgeCorrection, OverlapMeasureOwner, PairTraversal, SpatialExecutionMode,
};
use serde::{Deserialize, Serialize};

use crate::spatial::{
    ClassicalInferenceSummary, ClassicalNullDesign, ClassicalWindowSummary, PairCorrelationKernel,
    PairCorrelationPointStatus, TranslationSpatialError, TranslationSpatialLimits,
};

#[derive(Clone, Debug, PartialEq)]
pub struct TranslationPairCorrelationConfig {
    pub(super) radii_um: Box<[f64]>,
    pub(super) bandwidth_um: f64,
    pub(super) simulations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: TranslationSpatialLimits,
}

impl TranslationPairCorrelationConfig {
    pub fn new(
        radii_um: Vec<f64>,
        bandwidth_um: f64,
        simulations: usize,
        seed: u64,
        alpha: f64,
        limits: TranslationSpatialLimits,
    ) -> Result<Self, TranslationSpatialError> {
        crate::spatial_config::CsrCurve::PairCorrelation { bandwidth_um }.validate(
            &radii_um,
            limits.maximum_radii,
            simulations,
            alpha,
            |reason| TranslationSpatialError::InvalidConfig { reason },
            TranslationSpatialError::SizeOverflow,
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

    pub fn limits(&self) -> TranslationSpatialLimits {
        self.limits
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationPairCorrelationPoint {
    pub radius_um: f64,
    /// Empty kernel support gives an eligible zero when at least two events are present.
    pub status: PairCorrelationPointStatus,
    /// Ordered distinct pairs within strict compact support.
    pub ordered_pairs_in_support: usize,
    /// Unordered exact overlap calls represented at this radius.
    pub overlap_evaluations: usize,
    pub translation_overlap_area_sum_um2: f64,
    /// Sum of Epanechnikov weights times both ordered `area(W) / overlap` factors.
    pub translation_weighted_kernel_sum: f64,
    pub g: Option<f64>,
    pub theoretical_g: f64,
    pub inference_eligible: bool,
    pub lower_g: Option<f64>,
    pub upper_g: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationPairCorrelationGeometrySummary {
    pub point_count: usize,
    /// Largest radius plus the explicit kernel half-bandwidth.
    pub maximum_query_radius_um: f64,
    /// Unordered pairs inspected for the observed pattern.
    pub observed_pair_visits: usize,
    /// Unordered pairs inspected across observed and null patterns.
    pub total_pair_visits: usize,
    pub observed_overlap_evaluations: usize,
    pub total_overlap_evaluations: usize,
    pub total_overlap_candidate_work: usize,
    pub maximum_overlap_output_vertices_observed: usize,
    pub estimated_storage_bytes: usize,
    pub logical_digest: String,
    pub execution_mode: SpatialExecutionMode,
    pub duplicate_policy: DuplicatePointPolicy,
    pub overlap_owner: OverlapMeasureOwner,
    pub pair_traversal: PairTraversal,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationPairCorrelationConfigurationSummary {
    pub radius_count: usize,
    pub logical_digest: String,
    pub limits: TranslationSpatialLimits,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationPairCorrelationResult {
    pub case_id: String,
    pub timepoint: String,
    pub correction: EdgeCorrection,
    pub kernel: PairCorrelationKernel,
    /// Positive physical half-bandwidth.
    pub bandwidth_um: f64,
    pub window: ClassicalWindowSummary,
    pub geometry: TranslationPairCorrelationGeometrySummary,
    pub configuration: TranslationPairCorrelationConfigurationSummary,
    pub null_design: ClassicalNullDesign,
    pub randomization_unit: crate::spatial::ClassicalRandomizationUnit,
    pub curve: Vec<TranslationPairCorrelationPoint>,
    pub inference: Option<ClassicalInferenceSummary>,
    pub csr_candidate_draws: usize,
}
