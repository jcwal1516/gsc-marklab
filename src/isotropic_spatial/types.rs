use crate::result_vocabulary::{
    ArcMeasureOwner, DuplicatePointPolicy, EdgeCorrection, PairTraversal, SpatialExecutionMode,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::classical::{ClassicalInferenceSummary, ClassicalNullDesign, ClassicalWindowSummary};
use crate::geom::window::ObservationWindowError;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicSpatialLimits {
    pub maximum_points: usize,
    pub maximum_radii: usize,
    /// Maximum unordered pairs inspected across observed and null patterns.
    pub maximum_pair_visits: usize,
    /// Maximum directed visible-circle evaluations.
    pub maximum_visible_arc_evaluations: usize,
    pub maximum_arc_segment_tests: usize,
    /// Maximum open-arc midpoint membership queries.
    pub maximum_arc_membership_queries: usize,
    /// Maximum conditional-CSR bounding-box proposals.
    pub maximum_csr_draws: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    IsotropicSpatialLimits,
    IsotropicSpatialError,
    maximum_points,
    maximum_radii,
    maximum_pair_visits,
    maximum_visible_arc_evaluations,
    maximum_arc_segment_tests,
    maximum_arc_membership_queries,
    maximum_csr_draws,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct IsotropicSpatialConfig {
    pub(super) radii_um: Box<[f64]>,
    pub(super) simulations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: IsotropicSpatialLimits,
}

impl IsotropicSpatialConfig {
    pub fn new(
        radii_um: Vec<f64>,
        simulations: usize,
        seed: u64,
        alpha: f64,
        limits: IsotropicSpatialLimits,
    ) -> Result<Self, IsotropicSpatialError> {
        crate::spatial_config::CsrCurve::Kl.validate(
            &radii_um,
            limits.maximum_radii,
            simulations,
            alpha,
            |reason| IsotropicSpatialError::InvalidConfig { reason },
            IsotropicSpatialError::SizeOverflow,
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

    pub fn limits(&self) -> IsotropicSpatialLimits {
        self.limits
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IsotropicSpatialStatus {
    Available,
    InsufficientPoints,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicKlPoint {
    pub radius_um: f64,
    /// Directed distinct pairs within the cumulative radius.
    pub directed_pairs: usize,
    pub visible_arc_evaluations: usize,
    pub visible_arc_fraction_sum: f64,
    /// Sum of reciprocal directed visible-circumference fractions.
    pub inverse_visible_arc_fraction_sum: f64,
    pub k: Option<f64>,
    pub l: Option<f64>,
    pub theoretical_k: f64,
    pub theoretical_l: f64,
    pub lower_l: Option<f64>,
    pub upper_l: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicGeometrySummary {
    pub point_count: usize,
    pub maximum_radius_um: f64,
    /// Unordered pairs inspected for the observed pattern.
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
pub struct IsotropicConfigurationSummary {
    pub radius_count: usize,
    pub logical_digest: String,
    pub limits: IsotropicSpatialLimits,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicSpatialResult {
    pub case_id: String,
    pub timepoint: String,
    pub correction: EdgeCorrection,
    pub status: IsotropicSpatialStatus,
    pub window: ClassicalWindowSummary,
    pub geometry: IsotropicGeometrySummary,
    pub configuration: IsotropicConfigurationSummary,
    pub null_design: ClassicalNullDesign,
    pub curve: Vec<IsotropicKlPoint>,
    pub inference: Option<ClassicalInferenceSummary>,
    pub csr_candidate_draws: usize,
}

#[derive(Debug, Error)]
pub enum IsotropicSpatialError {
    #[error("isotropic spatial resource limits must be positive")]
    InvalidResourceLimit,
    #[error("invalid isotropic spatial configuration: {reason}")]
    InvalidConfig { reason: String },
    #[error("isotropic spatial pattern is invalid: {reason}")]
    InvalidPattern { reason: String },
    #[error("isotropic pattern has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("isotropic pair traversal used {observed} visits; maximum is {maximum}")]
    PairVisitLimitExceeded { observed: usize, maximum: usize },
    #[error("isotropic correction used {observed} arc evaluations; maximum is {maximum}")]
    VisibleArcEvaluationLimitExceeded { observed: usize, maximum: usize },
    #[error("isotropic correction requires {required} segment tests; maximum is {maximum}")]
    ArcSegmentTestLimitExceeded { required: usize, maximum: usize },
    #[error("isotropic correction requires more than {maximum} arc membership queries")]
    ArcMembershipQueryLimitExceeded { maximum: usize },
    #[error("isotropic visible arc is nonpositive for directed pair rows {center} -> {neighbor}")]
    NonPositiveVisibleArc { center: usize, neighbor: usize },
    #[error("isotropic conditional CSR failed: {reason}")]
    Csr { reason: String },
    #[error("isotropic analysis requires {required} retained bytes; maximum is {maximum}")]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error(transparent)]
    Window(#[from] ObservationWindowError),
    #[error("isotropic global inference failed: {reason}")]
    Inference { reason: String },
    #[error("isotropic analysis allocation failed")]
    AllocationFailed,
    #[error("isotropic analysis size arithmetic overflow")]
    SizeOverflow,
}
