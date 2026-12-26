use crate::result_vocabulary::{
    EdgeCorrection, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection, WeightFunction,
};
use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::ContentDigest;
use thiserror::Error;

use crate::{
    marks::ScalarMarkId,
    spatial::ClassicalWindowSummary,
    spatial_config::{resolvable_inference, valid_kl_radii},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MarkWeightedKLimits {
    pub maximum_points: usize,
    pub maximum_radii: usize,
    pub maximum_directed_pairs: usize,
    pub maximum_permutation_pair_evaluations: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    MarkWeightedKLimits,
    MarkWeightedKError,
    maximum_points,
    maximum_radii,
    maximum_directed_pairs,
    maximum_permutation_pair_evaluations,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct MarkWeightedKConfig {
    pub(super) mark_id: ScalarMarkId,
    pub(super) radii_um: Box<[f64]>,
    pub(super) permutations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: MarkWeightedKLimits,
}

impl MarkWeightedKConfig {
    pub fn new(
        mark_id: ScalarMarkId,
        radii_um: Vec<f64>,
        permutations: usize,
        seed: u64,
        alpha: f64,
        limits: MarkWeightedKLimits,
    ) -> Result<Self, MarkWeightedKError> {
        if radii_um.is_empty() || radii_um.len() > limits.maximum_radii {
            return Err(MarkWeightedKError::InvalidConfig(
                "radius count must be within the configured positive bound".into(),
            ));
        }
        if !valid_kl_radii(&radii_um) {
            return Err(MarkWeightedKError::InvalidConfig(
                "radii must be finite, positive, strictly increasing, and support finite pi-r-squared output".into(),
            ));
        }
        if !resolvable_inference(permutations, alpha) {
            return Err(MarkWeightedKError::InvalidConfig(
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
    pub fn limits(&self) -> MarkWeightedKLimits {
        self.limits
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MarkWeightedKPointStatus {
    Available,
    NoEligibleCenters,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkWeightedKPoint {
    /// Inclusive cumulative radius.
    pub radius_um: f64,
    pub status: MarkWeightedKPointStatus,
    /// Centers at least this far from the boundary.
    pub eligible_centers: usize,
    /// Cumulative ordered pairs from eligible centers.
    pub directed_pairs: usize,
    pub mark_product_sum: f64,
    /// Product sum divided by the squared global mean.
    pub normalized_weight_sum: f64,
    pub weighted_k: Option<f64>,
    pub unweighted_k: Option<f64>,
    pub expected_random_label_weighted_k: Option<f64>,
    pub theoretical_k: f64,
    pub inference_eligible: bool,
    pub lower_weighted_k: Option<f64>,
    pub upper_weighted_k: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkWeightedKGeometrySummary {
    pub point_count: usize,
    pub directed_pair_count: usize,
    pub geometry_digest: ContentDigest,
    pub pair_plan_digest: ContentDigest,
    /// Conservative retained-byte estimate including ERL workspace.
    pub estimated_storage_bytes: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkWeightedKComponentInference {
    pub p_global: f64,
    pub erl_depth: f64,
    pub critical_depth: f64,
    pub eligible_radius_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkWeightedKInferenceSummary {
    pub null_model: MarkNullModel,
    pub permutation_unit: MarkPermutationUnit,
    pub alternative: marklab_cohort::InferenceAlternative,
    pub multiplicity: MultiplicityCorrection,
    pub weighted_k: Option<MarkWeightedKComponentInference>,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alpha: f64,
    pub permutation_pair_evaluations: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkWeightedKResult {
    pub mark_id: ScalarMarkId,
    pub measurement_status: MeasurementStatus,
    pub unit: String,
    pub coordinate_frame_id: CoordinateFrameId,
    pub window: ClassicalWindowSummary,
    pub weight_function: WeightFunction,
    pub edge_correction: EdgeCorrection,
    pub global_mark_mean: f64,
    pub global_mark_population_variance: f64,
    pub expected_random_label_weight: f64,
    pub geometry: MarkWeightedKGeometrySummary,
    pub configuration_digest: ContentDigest,
    pub limits: MarkWeightedKLimits,
    pub curve: Vec<MarkWeightedKPoint>,
    pub inference: MarkWeightedKInferenceSummary,
}

#[derive(Debug, Error)]
pub enum MarkWeightedKError {
    #[error("mark-weighted K resource limits must be positive")]
    InvalidResourceLimit,
    #[error("invalid mark-weighted K configuration: {0}")]
    InvalidConfig(String),
    #[error("mark-weighted K requires the declared finite continuous MarkTable column")]
    MissingContinuousMark,
    #[error("mark-weighted K requires nonzero global mark variance")]
    ZeroMarkVariance,
    #[error("mark-weighted K observation window is not frame-bound")]
    UnboundObservationWindow,
    #[error("mark-weighted K coordinate frames disagree")]
    CoordinateFrameMismatch,
    #[error("mark-weighted K has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("mark-weighted K plan requires more than {maximum} directed pairs")]
    DirectedPairLimitExceeded { maximum: usize },
    #[error("mark-weighted K null requires {required} pair evaluations; maximum is {maximum}")]
    PermutationPairLimitExceeded { required: usize, maximum: usize },
    #[error("mark-weighted K requires {required} retained bytes; maximum is {maximum}")]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error("mark-weighted K allocation failed")]
    AllocationFailed,
    #[error("mark-weighted K size arithmetic overflow")]
    SizeOverflow,
    #[error("mark-weighted K dependency failed: {reason}")]
    Dependency { reason: String },
}
