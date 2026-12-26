use crate::result_vocabulary::{EdgeCorrection, VariogramInferenceStatus, VariogramMultiplicity};
use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::ContentDigest;
use thiserror::Error;

use crate::{common::finite::canonical_zero, scalar_mark::ScalarMarkId};

mod evaluation;
mod validation;
mod workflow;

pub(crate) use validation::pair_plan_digest;
pub use workflow::{scalar_semivariogram, scalar_semivariogram_permutation};

/// One half-open physical lag interval `[lower_um, upper_um)`, except the final bin includes its
/// upper edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarVariogramBin {
    lower_um: f64,
    upper_um: f64,
}

impl ScalarVariogramBin {
    pub fn new(lower_um: f64, upper_um: f64) -> Result<Self, ScalarVariogramError> {
        if !lower_um.is_finite() || !upper_um.is_finite() || lower_um < 0.0 || upper_um <= lower_um
        {
            return Err(ScalarVariogramError::InvalidBins);
        }
        Ok(Self {
            lower_um: canonical_zero(lower_um),
            upper_um: canonical_zero(upper_um),
        })
    }

    pub fn lower_um(self) -> f64 {
        self.lower_um
    }

    pub fn upper_um(self) -> f64 {
        self.upper_um
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScalarVariogramLimits {
    pub maximum_points: usize,
    /// Maximum unordered pair visits, including pairs outside the declared lag range.
    pub maximum_pair_visits: usize,
}

impl ScalarVariogramLimits {
    pub fn new(
        maximum_points: usize,
        maximum_pair_visits: usize,
    ) -> Result<Self, ScalarVariogramError> {
        if maximum_points == 0 || maximum_pair_visits == 0 {
            return Err(ScalarVariogramError::InvalidResourceLimit);
        }
        Ok(Self {
            maximum_points,
            maximum_pair_visits,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScalarVariogramInferenceDesign {
    conditioning: ScalarVariogramConditioning,
    permutations: usize,
    seed: u64,
    alpha: f64,
}

impl ScalarVariogramInferenceDesign {
    pub fn random_labeling(
        permutations: usize,
        seed: u64,
        alpha: f64,
    ) -> Result<Self, ScalarVariogramError> {
        Self::new(ScalarVariogramConditioning::None, permutations, seed, alpha)
    }

    pub fn histologic_compartment_random_labeling(
        permutations: usize,
        seed: u64,
        alpha: f64,
    ) -> Result<Self, ScalarVariogramError> {
        Self::new(
            ScalarVariogramConditioning::HistologicCompartment,
            permutations,
            seed,
            alpha,
        )
    }

    fn new(
        conditioning: ScalarVariogramConditioning,
        permutations: usize,
        seed: u64,
        alpha: f64,
    ) -> Result<Self, ScalarVariogramError> {
        let curve_count = permutations
            .checked_add(1)
            .ok_or(ScalarVariogramError::SizeOverflow)?;
        if permutations == 0
            || !alpha.is_finite()
            || alpha <= 0.0
            || alpha >= 1.0
            || curve_count as f64 * alpha < 1.0
        {
            return Err(ScalarVariogramError::InvalidInferenceDesign);
        }
        Ok(Self {
            conditioning,
            permutations,
            seed,
            alpha,
        })
    }

    pub fn conditioning(&self) -> ScalarVariogramConditioning {
        self.conditioning
    }

    pub fn permutations(&self) -> usize {
        self.permutations
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarVariogramConditioning {
    None,
    HistologicCompartment,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScalarVariogramInferenceLimits {
    observed: ScalarVariogramLimits,
    maximum_permutation_pair_evaluations: usize,
}

impl ScalarVariogramInferenceLimits {
    pub fn new(
        maximum_points: usize,
        maximum_pair_visits: usize,
        maximum_permutation_pair_evaluations: usize,
    ) -> Result<Self, ScalarVariogramError> {
        if maximum_permutation_pair_evaluations == 0 {
            return Err(ScalarVariogramError::InvalidResourceLimit);
        }
        Ok(Self {
            observed: ScalarVariogramLimits::new(maximum_points, maximum_pair_visits)?,
            maximum_permutation_pair_evaluations,
        })
    }

    pub(crate) fn observed(self) -> ScalarVariogramLimits {
        self.observed
    }

    pub(crate) fn maximum_permutation_pair_evaluations(self) -> usize {
        self.maximum_permutation_pair_evaluations
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScalarVariogramRow {
    pub lower_um: f64,
    pub upper_um: f64,
    pub upper_inclusive: bool,
    pub pair_count: usize,
    /// Half the mean squared scalar difference, absent for an empty bin.
    pub semivariance: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScalarVariogramResult {
    pub mark_id: ScalarMarkId,
    pub measurement_status: MeasurementStatus,
    pub coordinate_frame_id: CoordinateFrameId,
    pub declared_input_digest: ContentDigest,
    pub pair_plan_digest: ContentDigest,
    pub point_count: usize,
    pub pair_visits: usize,
    pub curve: Vec<ScalarVariogramRow>,
    pub edge_correction: EdgeCorrection,
    pub inference_status: VariogramInferenceStatus,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScalarVariogramEnvelopeRow {
    pub observed: ScalarVariogramRow,
    pub lower_global_envelope: Option<f64>,
    pub upper_global_envelope: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScalarVariogramInferenceResult {
    pub observed: ScalarVariogramResult,
    pub curve: Vec<ScalarVariogramEnvelopeRow>,
    pub p_global: f64,
    pub observed_erl_depth: f64,
    pub critical_erl_depth: f64,
    pub alpha: f64,
    pub eligible_bin_count: usize,
    pub stratum_count: usize,
    pub conditioning_mark_id: Option<ScalarMarkId>,
    pub conditioning_measurement_status: Option<MeasurementStatus>,
    pub conditioning: ScalarVariogramConditioning,
    pub permutations_requested: usize,
    pub seed: u64,
    pub multiplicity_policy: VariogramMultiplicity,
}

#[derive(Debug, Error, PartialEq)]
pub enum ScalarVariogramError {
    #[error("scalar variogram input identity is invalid: {0}")]
    InvalidInput(String),
    #[error("scalar variogram bins must be finite, increasing, nonnegative, and contiguous")]
    InvalidBins,
    #[error("scalar variogram resource limits must be positive")]
    InvalidResourceLimit,
    #[error("scalar variogram inference requires positive permutations, alpha in (0,1), and (B+1)*alpha >= 1")]
    InvalidInferenceDesign,
    #[error("scalar variogram requires a coordinate-frame-bound observation window")]
    UnboundObservationWindow,
    #[error("scalar variogram frame mismatch: expected {expected}, observed {observed}")]
    CoordinateFrameMismatch {
        expected: CoordinateFrameId,
        observed: CoordinateFrameId,
    },
    #[error("scalar variogram requires at least two points")]
    InsufficientPoints,
    #[error("scalar variogram has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("scalar variogram pair visits are {observed}; maximum is {maximum}")]
    PairVisitLimitExceeded { observed: usize, maximum: usize },
    #[error("scalar variogram permutation work is {observed}; maximum is {maximum}")]
    PermutationWorkExceeded { observed: usize, maximum: usize },
    #[error("scalar variogram coordinate row mismatch: x has {x_rows}, y has {y_rows}")]
    PointShapeMismatch { x_rows: usize, y_rows: usize },
    #[error("scalar variogram point row {row} lies outside the observation window")]
    PointOutsideWindow { row: usize },
    #[error("scalar variogram duplicate point rows {first_row} and {second_row}")]
    DuplicatePoint { first_row: usize, second_row: usize },
    #[error("scalar variogram requires a typed MarkTable input")]
    TypedMarkTableRequired,
    #[error("scalar variogram continuous mark {mark_id:?} is absent")]
    ContinuousMarkMissing { mark_id: ScalarMarkId },
    #[error("scalar variogram row count mismatch: expected {expected}, observed {observed}")]
    RowCountMismatch { expected: usize, observed: usize },
    #[error("scalar variogram histologic_compartment stratum is missing")]
    MissingCompartmentStratum,
    #[error("scalar variogram random-labeling null is degenerate")]
    DegenerateNull,
    #[error("scalar variogram has no nonempty bin eligible for curve inference")]
    NoEligibleBins,
    #[error("scalar variogram inference failed: {0}")]
    Inference(String),
    #[error("scalar variogram size arithmetic overflow")]
    SizeOverflow,
    #[error("scalar variogram produced a non-finite numerical result")]
    NumericalFailure,
}
