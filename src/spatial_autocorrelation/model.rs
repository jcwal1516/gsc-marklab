use marklab_cohort::InferenceAlternative;
use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::ContentDigest;
use thiserror::Error;

use crate::scalar_mark::ScalarMarkId;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GlobalMoranWeightPolicy {
    /// Every directed radius-neighbour edge has weight one; isolated rows are rejected.
    BinarySymmetric,
    /// Binary weights retaining isolated rows in centering, variance and permutation support.
    /// At least one spatial edge is required.
    BinarySymmetricIncludingIsolates,
    /// Each outgoing radius-neighbour row sums to one.
    RowStandardized,
}

impl GlobalMoranWeightPolicy {
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::BinarySymmetric => "binary_symmetric",
            Self::BinarySymmetricIncludingIsolates => "binary_symmetric_including_isolates",
            Self::RowStandardized => "row_standardized",
        }
    }
}

pub type GlobalMoranAlternative = InferenceAlternative;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GlobalMoranConditioning {
    None,
    HistologicCompartment,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GlobalMoranDesign {
    pub(super) conditioning: GlobalMoranConditioning,
    pub(super) permutations: usize,
    pub(super) seed: u64,
    pub(super) alternative: GlobalMoranAlternative,
}

impl GlobalMoranDesign {
    pub fn random_labeling(
        permutations: usize,
        seed: u64,
        alternative: GlobalMoranAlternative,
    ) -> Result<Self, GlobalMoranError> {
        Self::new(
            GlobalMoranConditioning::None,
            permutations,
            seed,
            alternative,
        )
    }

    pub fn histologic_compartment_random_labeling(
        permutations: usize,
        seed: u64,
        alternative: GlobalMoranAlternative,
    ) -> Result<Self, GlobalMoranError> {
        Self::new(
            GlobalMoranConditioning::HistologicCompartment,
            permutations,
            seed,
            alternative,
        )
    }

    fn new(
        conditioning: GlobalMoranConditioning,
        permutations: usize,
        seed: u64,
        alternative: GlobalMoranAlternative,
    ) -> Result<Self, GlobalMoranError> {
        if permutations == 0 {
            return Err(GlobalMoranError::InvalidDesign(
                "global Moran inference requires at least one permutation".into(),
            ));
        }
        Ok(Self {
            conditioning,
            permutations,
            seed,
            alternative,
        })
    }

    pub fn conditioning(&self) -> GlobalMoranConditioning {
        self.conditioning
    }

    pub fn permutations(&self) -> usize {
        self.permutations
    }

    /// Base seed before method-domain separation.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn alternative(&self) -> GlobalMoranAlternative {
        self.alternative
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GlobalMoranLimits {
    pub maximum_points: usize,
    pub maximum_directed_edges: usize,
    pub maximum_permutation_edge_evaluations: usize,
}

impl GlobalMoranLimits {
    pub fn new(
        maximum_points: usize,
        maximum_directed_edges: usize,
        maximum_permutation_edge_evaluations: usize,
    ) -> Result<Self, GlobalMoranError> {
        if maximum_points == 0
            || maximum_directed_edges == 0
            || maximum_permutation_edge_evaluations == 0
        {
            return Err(GlobalMoranError::InvalidResourceLimit);
        }
        Ok(Self {
            maximum_points,
            maximum_directed_edges,
            maximum_permutation_edge_evaluations,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GlobalMoranResult {
    pub mark_id: ScalarMarkId,
    pub measurement_status: MeasurementStatus,
    pub coordinate_frame_id: CoordinateFrameId,
    pub radius_um: f64,
    pub weight_policy: GlobalMoranWeightPolicy,
    pub weights_digest: ContentDigest,
    pub point_count: usize,
    pub directed_edge_count: usize,
    pub stratum_count: usize,
    pub conditioning_mark_id: Option<ScalarMarkId>,
    pub conditioning_measurement_status: Option<MeasurementStatus>,
    pub statistic: f64,
    /// Exact expectation under the declared random-labeling conditioning.
    pub null_expectation: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alternative: GlobalMoranAlternative,
    pub conditioning: GlobalMoranConditioning,
}

pub type GlobalGearyAlternative = GlobalMoranAlternative;

pub type GlobalGearyDesign = GlobalMoranDesign;

pub type GlobalGearyLimits = GlobalMoranLimits;

#[derive(Clone, Debug, PartialEq)]
pub struct GlobalGearyResult {
    pub mark_id: ScalarMarkId,
    pub measurement_status: MeasurementStatus,
    pub coordinate_frame_id: CoordinateFrameId,
    pub radius_um: f64,
    pub weight_policy: GlobalMoranWeightPolicy,
    pub weights_digest: ContentDigest,
    pub point_count: usize,
    pub directed_edge_count: usize,
    pub stratum_count: usize,
    pub conditioning_mark_id: Option<ScalarMarkId>,
    pub conditioning_measurement_status: Option<MeasurementStatus>,
    pub statistic: f64,
    /// Exact expectation under the declared random-labeling conditioning.
    pub null_expectation: f64,
    pub p_value: f64,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alternative: GlobalGearyAlternative,
    pub conditioning: GlobalMoranConditioning,
}

pub type GlobalMoranError = GlobalSpatialAutocorrelationError;

pub type GlobalGearyError = GlobalSpatialAutocorrelationError;

#[derive(Debug, Error, PartialEq)]
pub enum GlobalSpatialAutocorrelationError {
    #[error("global spatial-autocorrelation resource limits must be positive")]
    InvalidResourceLimit,
    #[error("invalid global spatial-autocorrelation design: {0}")]
    InvalidDesign(String),
    #[error("global spatial-autocorrelation neighbour radius must be finite and positive")]
    InvalidRadius,
    #[error("global spatial autocorrelation requires a coordinate-frame-bound observation window")]
    UnboundObservationWindow,
    #[error(
        "global spatial-autocorrelation frame mismatch: expected {expected}, observed {observed}"
    )]
    CoordinateFrameMismatch {
        expected: CoordinateFrameId,
        observed: CoordinateFrameId,
    },
    #[error("global spatial autocorrelation requires at least three points; observed {observed}")]
    InsufficientPoints { observed: usize },
    #[error("global spatial autocorrelation has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("global spatial-autocorrelation point row {row} lies outside the observation window")]
    PointOutsideWindow { row: usize },
    #[error("global spatial-autocorrelation duplicate point rows {first_row} and {second_row}")]
    DuplicatePoint { first_row: usize, second_row: usize },
    #[error("global spatial autocorrelation requires a typed MarkTable input")]
    TypedMarkTableRequired,
    #[error("global spatial-autocorrelation continuous mark {mark_id:?} is absent")]
    ContinuousMarkMissing { mark_id: ScalarMarkId },
    #[error("global spatial-autocorrelation row count mismatch: expected {expected}, observed {observed}")]
    RowCountMismatch { expected: usize, observed: usize },
    #[error("global spatial-autocorrelation geometry failed: {0}")]
    Geometry(String),
    #[error(
        "global spatial-autocorrelation point row {row} is isolated under the declared weights"
    )]
    IsolatedPoint { row: usize },
    #[error("global spatial-autocorrelation graph has no spatial edges")]
    NoSpatialEdges,
    #[error("global spatial-autocorrelation directed-edge count exceeds {maximum}")]
    DirectedEdgeLimitExceeded { maximum: usize },
    #[error("global spatial-autocorrelation permutation work is {observed}; maximum is {maximum}")]
    PermutationWorkExceeded { observed: usize, maximum: usize },
    #[error("global spatial-autocorrelation histologic_compartment stratum is missing")]
    MissingCompartmentStratum,
    #[error("global spatial-autocorrelation random-labeling null is degenerate")]
    DegenerateNull,
    #[error("global spatial-autocorrelation continuous mark has zero variance")]
    ZeroVariance,
    #[error("global spatial-autocorrelation size arithmetic overflow")]
    SizeOverflow,
    #[error("global spatial autocorrelation produced a non-finite numerical result")]
    NumericalFailure,
}
