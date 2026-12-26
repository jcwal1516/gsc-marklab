use crate::result_vocabulary::{
    BoundaryDistanceOwner, DuplicatePointPolicy, PairTraversal, SpatialExecutionMode,
    WindowCoordinateFrame, WindowCoordinateUnit, WindowMembershipPolicy,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::geom::window::ObservationWindowError;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClassicalSpatialLimits {
    pub maximum_points: usize,
    pub maximum_radii: usize,
    /// Maximum ordered neighbor visits across observed and simulated patterns.
    pub maximum_pair_visits: usize,
    /// Maximum bounding-box candidates drawn across all CSR simulations.
    pub maximum_csr_draws: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    ClassicalSpatialLimits,
    ClassicalSpatialError,
    maximum_points,
    maximum_radii,
    maximum_pair_visits,
    maximum_csr_draws,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct ClassicalSpatialConfig {
    pub(super) radii_um: Box<[f64]>,
    pub(super) simulations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: ClassicalSpatialLimits,
}

impl ClassicalSpatialConfig {
    pub fn new(
        radii_um: Vec<f64>,
        simulations: usize,
        seed: u64,
        alpha: f64,
        limits: ClassicalSpatialLimits,
    ) -> Result<Self, ClassicalSpatialError> {
        crate::spatial_config::CsrCurve::Kl.validate(
            &radii_um,
            limits.maximum_radii,
            simulations,
            alpha,
            |reason| ClassicalSpatialError::InvalidConfig { reason },
            ClassicalSpatialError::SizeOverflow,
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

    pub fn limits(&self) -> ClassicalSpatialLimits {
        self.limits
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassicalNullModel {
    HomogeneousCsrConditionalOnCount,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassicalRandomizationUnit {
    /// Resample every location jointly; cells are not independent population replicates.
    WholeLocationPattern,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClassicalNullDesign {
    pub null_model: ClassicalNullModel,
    pub randomization_unit: ClassicalRandomizationUnit,
    pub conditioned_point_count: usize,
    pub simulations: usize,
    pub seed: u64,
    pub alpha: f64,
}

impl ClassicalNullDesign {
    pub(crate) fn conditional_csr(
        pattern: &crate::Pattern,
        simulations: usize,
        seed: u64,
        alpha: f64,
    ) -> Self {
        Self {
            null_model: ClassicalNullModel::HomogeneousCsrConditionalOnCount,
            randomization_unit: ClassicalRandomizationUnit::WholeLocationPattern,
            conditioned_point_count: pattern.len(),
            simulations,
            seed,
            alpha,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassicalSpatialStatus {
    Available,
    InsufficientPoints,
    /// Observed K/L exists but no radius is eligible across every CSR curve.
    InsufficientInferenceSupport,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KlPointStatus {
    Available,
    NoEligibleCenters,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HomogeneousKlPoint {
    pub radius_um: f64,
    pub status: KlPointStatus,
    /// Centers whose boundary distance is at least the radius.
    pub eligible_centers: usize,
    /// Ordered distinct pairs contributed by eligible centers.
    pub ordered_pairs: usize,
    pub k: Option<f64>,
    pub l: Option<f64>,
    pub theoretical_k: f64,
    pub theoretical_l: f64,
    /// Whether observed and every simulated L value are available.
    pub inference_eligible: bool,
    pub lower_l: Option<f64>,
    pub upper_l: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClassicalWindowSummary {
    pub coordinate_unit: WindowCoordinateUnit,
    pub coordinate_frame: WindowCoordinateFrame,
    pub membership_policy: WindowMembershipPolicy,
    pub area_um2: f64,
    pub perimeter_um: f64,
    /// Physical [min_x, min_y, max_x, max_y] bounds.
    pub bounds_um: [f64; 4],
    pub component_count: usize,
    pub hole_count: usize,
    pub ring_count: usize,
    /// Positions including closures.
    pub vertex_count: usize,
    pub logical_digest: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClassicalGeometrySummary {
    pub point_count: usize,
    pub maximum_radius_um: f64,
    pub observed_pair_visits: usize,
    pub total_pair_visits: usize,
    /// Conservative plan storage estimate.
    pub estimated_storage_bytes: usize,
    pub logical_digest: String,
    pub execution_mode: SpatialExecutionMode,
    pub duplicate_policy: DuplicatePointPolicy,
    pub boundary_distance_owner: BoundaryDistanceOwner,
    pub pair_traversal: PairTraversal,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClassicalConfigurationSummary {
    pub radius_count: usize,
    pub logical_digest: String,
    pub limits: ClassicalSpatialLimits,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClassicalInferenceSummary {
    pub p_global: f64,
    pub erl_depth: f64,
    pub critical_depth: f64,
    pub simulations: usize,
    pub eligible_radius_count: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClassicalSpatialResult {
    pub case_id: String,
    pub timepoint: String,
    pub status: ClassicalSpatialStatus,
    pub window: ClassicalWindowSummary,
    pub geometry: ClassicalGeometrySummary,
    pub configuration: ClassicalConfigurationSummary,
    pub null_design: ClassicalNullDesign,
    pub curve: Vec<HomogeneousKlPoint>,
    pub inference: Option<ClassicalInferenceSummary>,
    pub csr_candidate_draws: usize,
}

#[derive(Debug, Error)]
pub enum ClassicalSpatialError {
    #[error("classical spatial resource limits must be positive")]
    InvalidResourceLimit,
    #[error("invalid classical spatial configuration: {reason}")]
    InvalidConfig { reason: String },
    #[error("classical pattern coordinate/validity arrays must match the row count")]
    PatternShapeMismatch,
    #[error("classical pattern has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("classical point row {row} is non-finite")]
    NonFinitePoint { row: usize },
    #[error("classical point row {row} is outside the observation window")]
    PointOutsideWindow { row: usize },
    /// Duplicate coordinates violate the version-one simple-point contract.
    #[error("classical point rows {first_row} and {second_row} have duplicate coordinates")]
    DuplicatePoint { first_row: usize, second_row: usize },
    #[error("classical pair traversal used {observed} visits; maximum is {maximum}")]
    PairVisitLimitExceeded { observed: usize, maximum: usize },
    #[error("conditional CSR used more than {maximum} candidate draws")]
    CsrDrawLimitExceeded { maximum: usize },
    #[error("classical analysis requires {required} retained bytes; maximum is {maximum}")]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error("classical analysis allocation failed")]
    AllocationFailed,
    #[error("classical analysis size arithmetic overflow")]
    SizeOverflow,
    #[error(transparent)]
    Window(#[from] ObservationWindowError),
    #[error("classical geometry failed: {reason}")]
    Geometry { reason: String },
    #[error("classical global inference failed: {reason}")]
    Inference { reason: String },
}

impl ClassicalSpatialError {
    pub(super) fn geometry(error: impl std::fmt::Display) -> Self {
        Self::Geometry {
            reason: error.to_string(),
        }
    }
}
