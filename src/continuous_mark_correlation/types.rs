use crate::result_vocabulary::{
    EdgeCorrection, MarkNormalization, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
};
use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::ContentDigest;
use thiserror::Error;

use crate::{
    marks::ScalarMarkId, spatial::ClassicalWindowSummary, spatial_config::resolvable_inference,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ContinuousMarkCorrelationLimits {
    pub maximum_points: usize,
    pub maximum_radii: usize,
    pub maximum_directed_pairs: usize,
    pub maximum_permutation_pair_evaluations: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    ContinuousMarkCorrelationLimits,
    ContinuousMarkCorrelationError,
    maximum_points,
    maximum_radii,
    maximum_directed_pairs,
    maximum_permutation_pair_evaluations,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousMarkCorrelationConfig {
    pub(super) mark_id: ScalarMarkId,
    pub(super) radii_um: Box<[f64]>,
    pub(super) permutations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: ContinuousMarkCorrelationLimits,
}

impl ContinuousMarkCorrelationConfig {
    pub fn new(
        mark_id: ScalarMarkId,
        radii_um: Vec<f64>,
        permutations: usize,
        seed: u64,
        alpha: f64,
        limits: ContinuousMarkCorrelationLimits,
    ) -> Result<Self, ContinuousMarkCorrelationError> {
        if radii_um.is_empty() || radii_um.len() > limits.maximum_radii {
            return Err(ContinuousMarkCorrelationError::InvalidConfig(
                "radius count must be within the configured positive bound".into(),
            ));
        }
        if radii_um
            .iter()
            .any(|radius| !radius.is_finite() || *radius <= 0.0)
            || radii_um.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(ContinuousMarkCorrelationError::InvalidConfig(
                "radii must be finite, positive, and strictly increasing".into(),
            ));
        }
        if !resolvable_inference(permutations, alpha) {
            return Err(ContinuousMarkCorrelationError::InvalidConfig(
                "permutations/alpha do not support exact Monte Carlo inference".into(),
            ));
        }
        Ok(Self {
            mark_id,
            radii_um: radii_um.into_boxed_slice(),
            permutations,
            seed,
            alpha,
            limits,
        })
    }

    pub fn mark_id(&self) -> &ScalarMarkId {
        &self.mark_id
    }

    pub fn radii_um(&self) -> &[f64] {
        &self.radii_um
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

    pub fn limits(&self) -> ContinuousMarkCorrelationLimits {
        self.limits
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContinuousMarkCorrelationPointStatus {
    Available,
    NoPairsInShell,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousMarkCorrelationPoint {
    /// Inclusive shell upper edge.
    pub radius_um: f64,
    /// Exclusive shell lower edge, zero for the first radius.
    pub shell_lower_um: f64,
    pub status: ContinuousMarkCorrelationPointStatus,
    /// All directed boundary-eligible pairs in the shell.
    pub directed_pairs_in_shell: usize,
    pub mark_product_sum_in_shell: f64,
    /// Mean pair product divided by the squared global mark mean.
    pub correlation: Option<f64>,
    pub inference_eligible: bool,
    pub lower_correlation: Option<f64>,
    pub upper_correlation: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousMarkCorrelationGeometrySummary {
    pub point_count: usize,
    pub directed_pair_count: usize,
    pub geometry_digest: ContentDigest,
    pub pair_plan_digest: ContentDigest,
    pub edge_correction: EdgeCorrection,
    /// Conservative retained-byte estimate including ERL workspace.
    pub estimated_storage_bytes: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousMarkCorrelationComponentInference {
    pub p_global: f64,
    pub erl_depth: f64,
    pub critical_depth: f64,
    pub eligible_radius_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousMarkCorrelationInferenceSummary {
    pub null_model: MarkNullModel,
    pub permutation_unit: MarkPermutationUnit,
    pub alternative: marklab_cohort::InferenceAlternative,
    pub multiplicity: MultiplicityCorrection,
    pub correlation: Option<ContinuousMarkCorrelationComponentInference>,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alpha: f64,
    pub permutation_pair_evaluations: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousMarkCorrelationResult {
    pub mark_id: ScalarMarkId,
    pub measurement_status: MeasurementStatus,
    pub unit: String,
    pub coordinate_frame_id: CoordinateFrameId,
    pub window: ClassicalWindowSummary,
    pub normalization: MarkNormalization,
    pub global_mark_mean: f64,
    pub global_mark_population_variance: f64,
    pub expected_random_label_correlation: f64,
    pub geometry: ContinuousMarkCorrelationGeometrySummary,
    pub configuration_digest: ContentDigest,
    pub limits: ContinuousMarkCorrelationLimits,
    pub curve: Vec<ContinuousMarkCorrelationPoint>,
    pub inference: ContinuousMarkCorrelationInferenceSummary,
}

#[derive(Debug, Error)]
pub enum ContinuousMarkCorrelationError {
    #[error("continuous mark-correlation resource limits must be positive")]
    InvalidResourceLimit,
    #[error("invalid continuous mark-correlation configuration: {0}")]
    InvalidConfig(String),
    #[error(
        "continuous mark correlation requires the declared finite continuous MarkTable column"
    )]
    MissingContinuousMark,
    #[error("continuous mark correlation requires nonzero global mark variance")]
    ZeroMarkVariance,
    #[error("continuous mark-correlation observation window is not frame-bound")]
    UnboundObservationWindow,
    #[error("continuous mark-correlation coordinate frames disagree")]
    CoordinateFrameMismatch,
    #[error("continuous mark correlation has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("continuous mark-correlation plan requires more than {maximum} directed pairs")]
    DirectedPairLimitExceeded { maximum: usize },
    #[error("continuous mark-correlation null requires {required} pair evaluations; maximum is {maximum}")]
    PermutationPairLimitExceeded { required: usize, maximum: usize },
    #[error(
        "continuous mark correlation requires {required} retained bytes; maximum is {maximum}"
    )]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error("continuous mark-correlation allocation failed")]
    AllocationFailed,
    #[error("continuous mark-correlation size arithmetic overflow")]
    SizeOverflow,
    #[error("continuous mark-correlation dependency failed: {reason}")]
    Dependency { reason: String },
}
