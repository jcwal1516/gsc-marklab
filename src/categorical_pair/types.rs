use crate::result_vocabulary::{
    EdgeCorrection, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
};
use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::ContentDigest;
use thiserror::Error;

use crate::{
    common::{bounded_label, identifier_error},
    marks::ScalarMarkId,
    spatial::ClassicalWindowSummary,
    spatial_config::{resolvable_inference, valid_kl_radii},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CategoricalPairLimits {
    pub maximum_points: usize,
    pub maximum_radii: usize,
    pub maximum_directed_pairs: usize,
    pub maximum_permutation_pair_evaluations: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    CategoricalPairLimits,
    CategoricalPairError,
    maximum_points,
    maximum_radii,
    maximum_directed_pairs,
    maximum_permutation_pair_evaluations,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct CategoricalPairConfig {
    pub(super) radii_um: Box<[f64]>,
    pub(super) source_level: String,
    pub(super) target_level: String,
    pub(super) permutations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: CategoricalPairLimits,
}

impl CategoricalPairConfig {
    pub fn new(
        radii_um: Vec<f64>,
        source_level: impl Into<String>,
        target_level: impl Into<String>,
        permutations: usize,
        seed: u64,
        alpha: f64,
        limits: CategoricalPairLimits,
    ) -> Result<Self, CategoricalPairError> {
        if radii_um.is_empty() || radii_um.len() > limits.maximum_radii {
            return Err(CategoricalPairError::InvalidConfig(
                "radius count must be within the configured positive bound".into(),
            ));
        }
        if !valid_kl_radii(&radii_um) {
            return Err(CategoricalPairError::InvalidConfig(
                "radii must be finite, positive, strictly increasing, and support finite pi-r-squared output".into(),
            ));
        }
        let source_level = source_level.into();
        let target_level = target_level.into();
        for (field, level) in [
            ("source level", &source_level),
            ("target level", &target_level),
        ] {
            if !bounded_label(level) {
                return Err(CategoricalPairError::InvalidConfig(identifier_error(field)));
            }
        }
        if source_level == target_level {
            return Err(CategoricalPairError::InvalidConfig(
                "source and target must be distinct bounded nonempty level labels".into(),
            ));
        }
        if !resolvable_inference(permutations, alpha) {
            return Err(CategoricalPairError::InvalidConfig(
                "permutations/alpha do not support exact Monte Carlo inference".into(),
            ));
        }
        Ok(Self {
            radii_um: radii_um.into_boxed_slice(),
            source_level,
            target_level,
            permutations,
            seed,
            alpha,
            limits,
        })
    }

    pub fn radii_um(&self) -> &[f64] {
        &self.radii_um
    }

    pub fn source_level(&self) -> &str {
        &self.source_level
    }

    pub fn target_level(&self) -> &str {
        &self.target_level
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

    pub fn limits(&self) -> CategoricalPairLimits {
        self.limits
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CategoricalPairPointStatus {
    Available,
    NoPairsInShell,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CategoricalPairPoint {
    /// Inclusive cumulative radius and shell upper edge.
    pub radius_um: f64,
    /// Exclusive shell lower edge, zero for the first radius.
    pub shell_lower_um: f64,
    pub status: CategoricalPairPointStatus,
    /// Source-level centers at least this far from the boundary.
    pub eligible_source_centers: usize,
    /// Cumulative directed source-to-target pairs within the radius.
    pub directed_source_target_pairs: usize,
    /// All directed boundary-eligible pairs in this shell.
    pub directed_pairs_in_shell: usize,
    pub source_target_pairs_in_shell: usize,
    pub connection_probability: Option<f64>,
    pub cross_k: Option<f64>,
    pub cross_l: Option<f64>,
    pub theoretical_cross_k: f64,
    pub theoretical_cross_l: f64,
    pub connection_inference_eligible: bool,
    pub lower_connection: Option<f64>,
    pub upper_connection: Option<f64>,
    pub cross_k_inference_eligible: bool,
    pub lower_cross_k: Option<f64>,
    pub upper_cross_k: Option<f64>,
    /// Lower cross-L ERL envelope, transformed from the cross-K family.
    pub lower_cross_l: Option<f64>,
    pub upper_cross_l: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CategoricalPairGeometrySummary {
    pub point_count: usize,
    pub directed_pair_count: usize,
    pub geometry_digest: ContentDigest,
    pub pair_plan_digest: ContentDigest,
    pub edge_correction: EdgeCorrection,
    pub estimated_storage_bytes: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CategoricalPairComponentInference {
    pub p_global: f64,
    pub erl_depth: f64,
    pub critical_depth: f64,
    pub eligible_radius_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CategoricalPairInferenceSummary {
    pub null_model: MarkNullModel,
    pub permutation_unit: MarkPermutationUnit,
    pub alternative: marklab_cohort::InferenceAlternative,
    pub multiplicity: MultiplicityCorrection,
    pub connection: Option<CategoricalPairComponentInference>,
    pub cross_k: Option<CategoricalPairComponentInference>,
    pub permutations_requested: usize,
    pub seed: u64,
    pub alpha: f64,
    pub permutation_pair_evaluations: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CategoricalPairResult {
    pub mark_id: ScalarMarkId,
    pub measurement_status: MeasurementStatus,
    pub coordinate_frame_id: CoordinateFrameId,
    pub window: ClassicalWindowSummary,
    pub source_level: String,
    pub target_level: String,
    pub source_count: usize,
    pub target_count: usize,
    pub expected_random_label_connection: f64,
    pub geometry: CategoricalPairGeometrySummary,
    pub configuration_digest: ContentDigest,
    pub limits: CategoricalPairLimits,
    pub curve: Vec<CategoricalPairPoint>,
    pub inference: CategoricalPairInferenceSummary,
}

#[derive(Debug, Error)]
pub enum CategoricalPairError {
    #[error("categorical pair resource limits must be positive")]
    InvalidResourceLimit,
    #[error("invalid categorical pair configuration: {0}")]
    InvalidConfig(String),
    #[error(
        "categorical pair workflow requires the typed histologic_compartment MarkTable column"
    )]
    MissingCategoricalMark,
    #[error("categorical pair level {level:?} is absent from the exact codebook")]
    UnknownLevel { level: String },
    #[error("categorical pair level {level:?} has no retained rows")]
    EmptyLevel { level: String },
    #[error("categorical pair observation window is not frame-bound")]
    UnboundObservationWindow,
    #[error("categorical pair coordinate frames disagree")]
    CoordinateFrameMismatch,
    #[error("categorical pair has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("categorical pair plan requires more than {maximum} directed pairs")]
    DirectedPairLimitExceeded { maximum: usize },
    #[error("categorical pair null requires {required} pair evaluations; maximum is {maximum}")]
    PermutationPairLimitExceeded { required: usize, maximum: usize },
    #[error("categorical pair requires {required} retained bytes; maximum is {maximum}")]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error("categorical pair allocation failed")]
    AllocationFailed,
    #[error("categorical pair size arithmetic overflow")]
    SizeOverflow,
    #[error("categorical pair dependency failed: {reason}")]
    Dependency { reason: String },
}
