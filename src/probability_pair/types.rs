use crate::result_vocabulary::{
    EdgeCorrection, MarkNormalization, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
    ProbabilityContributionMode,
};
use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::ContentDigest;
use thiserror::Error;

use crate::{
    marks::ScalarMarkId, spatial::ClassicalWindowSummary, spatial_config::resolvable_inference,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProbabilityPairLimits {
    pub maximum_points: usize,
    pub maximum_radii: usize,
    pub maximum_directed_pairs: usize,
    pub maximum_permutation_pair_evaluations: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    ProbabilityPairLimits,
    ProbabilityPairError,
    maximum_points,
    maximum_radii,
    maximum_directed_pairs,
    maximum_permutation_pair_evaluations,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct ProbabilityPairConfig {
    pub(super) mark_id: ScalarMarkId,
    pub(super) radii_um: Box<[f64]>,
    pub(super) permutations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: ProbabilityPairLimits,
}

impl ProbabilityPairConfig {
    pub fn new(
        mark_id: ScalarMarkId,
        radii_um: Vec<f64>,
        permutations: usize,
        seed: u64,
        alpha: f64,
        limits: ProbabilityPairLimits,
    ) -> Result<Self, ProbabilityPairError> {
        if radii_um.is_empty() || radii_um.len() > limits.maximum_radii {
            return Err(ProbabilityPairError::InvalidConfig(
                "radius count must be within the configured positive bound".into(),
            ));
        }
        if radii_um
            .iter()
            .any(|radius| !radius.is_finite() || *radius <= 0.0)
            || radii_um.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(ProbabilityPairError::InvalidConfig(
                "radii must be finite, positive, and strictly increasing".into(),
            ));
        }
        if !resolvable_inference(permutations, alpha) {
            return Err(ProbabilityPairError::InvalidConfig(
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

    pub fn limits(&self) -> ProbabilityPairLimits {
        self.limits
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProbabilityPairPointStatus {
    Available,
    NoPairsInShell,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProbabilityPairPoint {
    /// Inclusive shell upper edge.
    pub radius_um: f64,
    /// Exclusive shell lower edge, zero for the first radius.
    pub shell_lower_um: f64,
    pub status: ProbabilityPairPointStatus,
    /// All directed boundary-eligible pairs in the shell.
    pub directed_pairs_in_shell: usize,
    /// Sum of `p_i p_j` over eligible directed pairs in the shell.
    pub expected_positive_pairs_in_shell: f64,
    pub connection_probability: Option<f64>,
    pub connection_inference_eligible: bool,
    pub lower_connection: Option<f64>,
    pub upper_connection: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProbabilityPairGeometrySummary {
    pub point_count: usize,
    pub directed_pair_count: usize,
    pub geometry_digest: ContentDigest,
    pub pair_plan_digest: ContentDigest,
    pub edge_correction: EdgeCorrection,
    pub estimated_storage_bytes: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProbabilityPairComponentInference {
    pub p_global: f64,
    pub erl_depth: f64,
    pub critical_depth: f64,
    pub eligible_radius_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProbabilityPairInferenceSummary {
    pub null_model: MarkNullModel,
    pub permutation_unit: MarkPermutationUnit,
    pub probability_mode: ProbabilityContributionMode,
    pub alternative: marklab_cohort::InferenceAlternative,
    pub multiplicity: MultiplicityCorrection,
    pub connection: Option<ProbabilityPairComponentInference>,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alpha: f64,
    pub permutation_pair_evaluations: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProbabilityPairResult {
    pub mark_id: ScalarMarkId,
    pub measurement_status: MeasurementStatus,
    pub coordinate_frame_id: CoordinateFrameId,
    pub window: ClassicalWindowSummary,
    pub normalization: MarkNormalization,
    pub effective_positive_mass: f64,
    pub effective_negative_mass: f64,
    pub expected_random_label_connection: f64,
    pub geometry: ProbabilityPairGeometrySummary,
    pub configuration_digest: ContentDigest,
    pub limits: ProbabilityPairLimits,
    pub curve: Vec<ProbabilityPairPoint>,
    pub inference: ProbabilityPairInferenceSummary,
}

#[derive(Debug, Error)]
pub enum ProbabilityPairError {
    #[error("probability pair resource limits must be positive")]
    InvalidResourceLimit,
    #[error("invalid probability pair configuration: {0}")]
    InvalidConfig(String),
    #[error("probability pair requires the declared dense probability MarkTable column")]
    MissingProbabilityMark,
    #[error("probability pair has insufficient expected positive-positive pair mass")]
    InsufficientEffectivePositivePairMass,
    #[error("probability pair has no effective negative mass")]
    NoEffectiveNegativeMass,
    #[error("probability pair observation window is not frame-bound")]
    UnboundObservationWindow,
    #[error("probability pair coordinate frames disagree")]
    CoordinateFrameMismatch,
    #[error("probability pair has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("probability pair plan requires more than {maximum} directed pairs")]
    DirectedPairLimitExceeded { maximum: usize },
    #[error("probability pair null requires {required} pair evaluations; maximum is {maximum}")]
    PermutationPairLimitExceeded { required: usize, maximum: usize },
    #[error("probability pair requires {required} retained bytes; maximum is {maximum}")]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error("probability pair allocation failed")]
    AllocationFailed,
    #[error("probability pair size arithmetic overflow")]
    SizeOverflow,
    #[error("probability pair dependency failed: {reason}")]
    Dependency { reason: String },
}
