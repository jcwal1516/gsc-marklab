use crate::result_vocabulary::{
    DuplicatePointPolicy, EdgeCorrection, OverlapMeasureOwner, PairTraversal, SpatialExecutionMode,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::classical::{ClassicalInferenceSummary, ClassicalNullDesign, ClassicalWindowSummary};
use crate::geom::window::ObservationWindowError;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationSpatialLimits {
    pub maximum_points: usize,
    pub maximum_radii: usize,
    /// Maximum unordered pairs inspected across observed and null patterns.
    pub maximum_pair_visits: usize,
    pub maximum_overlap_evaluations: usize,
    /// Maximum conservative segment-pair work across all overlap evaluations.
    pub maximum_overlap_candidate_work: usize,
    /// Maximum positions returned by any one Boolean intersection.
    pub maximum_overlap_output_vertices: usize,
    /// Maximum bounding-box proposals across all conditional-CSR patterns.
    pub maximum_csr_draws: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    TranslationSpatialLimits,
    TranslationSpatialError,
    maximum_points,
    maximum_radii,
    maximum_pair_visits,
    maximum_overlap_evaluations,
    maximum_overlap_candidate_work,
    maximum_overlap_output_vertices,
    maximum_csr_draws,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct TranslationSpatialConfig {
    pub(super) radii_um: Box<[f64]>,
    pub(super) simulations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: TranslationSpatialLimits,
}

impl TranslationSpatialConfig {
    pub fn new(
        radii_um: Vec<f64>,
        simulations: usize,
        seed: u64,
        alpha: f64,
        limits: TranslationSpatialLimits,
    ) -> Result<Self, TranslationSpatialError> {
        crate::spatial_config::CsrCurve::Kl.validate(
            &radii_um,
            limits.maximum_radii,
            simulations,
            alpha,
            |reason| TranslationSpatialError::InvalidConfig { reason },
            TranslationSpatialError::SizeOverflow,
        )?;
        Ok(Self {
            radii_um: radii_um.into_boxed_slice(),
            simulations,
            seed,
            alpha,
            limits,
        })
    }

    pub fn radii_um(&self) -> &[f64] {
        &self.radii_um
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

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslationSpatialStatus {
    Available,
    InsufficientPoints,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationKlPoint {
    pub radius_um: f64,
    /// Ordered distinct pairs contributed at this radius.
    pub ordered_pairs: usize,
    /// Unordered exact overlap evaluations contributing at this radius.
    pub overlap_evaluations: usize,
    pub translation_overlap_area_sum_um2: f64,
    /// Sum of both ordered `area(W) / overlap` weights.
    pub translation_weight_sum: f64,
    pub k: Option<f64>,
    pub l: Option<f64>,
    pub theoretical_k: f64,
    pub theoretical_l: f64,
    pub lower_l: Option<f64>,
    pub upper_l: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationGeometrySummary {
    pub point_count: usize,
    pub maximum_radius_um: f64,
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
pub struct TranslationConfigurationSummary {
    pub radius_count: usize,
    pub logical_digest: String,
    pub limits: TranslationSpatialLimits,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TranslationSpatialResult {
    pub case_id: String,
    pub timepoint: String,
    pub correction: EdgeCorrection,
    pub status: TranslationSpatialStatus,
    pub window: ClassicalWindowSummary,
    pub geometry: TranslationGeometrySummary,
    pub configuration: TranslationConfigurationSummary,
    pub null_design: ClassicalNullDesign,
    pub curve: Vec<TranslationKlPoint>,
    pub inference: Option<ClassicalInferenceSummary>,
    pub csr_candidate_draws: usize,
}

#[derive(Debug, Error)]
pub enum TranslationSpatialError {
    #[error("translation spatial resource limits must be positive")]
    InvalidResourceLimit,
    #[error("invalid translation spatial configuration: {reason}")]
    InvalidConfig { reason: String },
    #[error("translation spatial pattern is invalid: {reason}")]
    InvalidPattern { reason: String },
    #[error("translation pattern has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("translation pair traversal used {observed} visits; maximum is {maximum}")]
    PairVisitLimitExceeded { observed: usize, maximum: usize },
    #[error("translation overlap used {observed} evaluations; maximum is {maximum}")]
    OverlapEvaluationLimitExceeded { observed: usize, maximum: usize },
    #[error("translation overlap requires {required} candidate work; maximum is {maximum}")]
    OverlapCandidateWorkLimitExceeded { required: usize, maximum: usize },
    #[error("translation overlap is nonpositive for pair rows {left} and {right}")]
    NonPositiveOverlap { left: usize, right: usize },
    #[error("translation conditional CSR failed: {reason}")]
    Csr { reason: String },
    #[error("translation analysis requires {required} retained bytes; maximum is {maximum}")]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error(transparent)]
    Window(#[from] ObservationWindowError),
    #[error("translation global inference failed: {reason}")]
    Inference { reason: String },
    #[error("translation analysis allocation failed")]
    AllocationFailed,
    #[error("translation analysis size arithmetic overflow")]
    SizeOverflow,
}
