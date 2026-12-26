use crate::result_vocabulary::{EdgeCorrection, NearestNeighborOwner, ProbeSamplingMethod};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::spatial::{ClassicalNullDesign, ClassicalWindowSummary};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NearestSpaceLimits {
    pub maximum_points: usize,
    pub maximum_radii: usize,
    pub maximum_probes: usize,
    /// Maximum event and probe nearest-neighbour queries across observed and null patterns.
    pub maximum_nearest_queries: usize,
    /// Maximum conditional-CSR bounding-box candidate draws.
    pub maximum_csr_draws: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    NearestSpaceLimits,
    NearestSpaceError,
    maximum_points,
    maximum_radii,
    maximum_probes,
    maximum_nearest_queries,
    maximum_csr_draws,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct NearestSpaceConfig {
    pub(super) radii_um: Box<[f64]>,
    pub(super) probe_grid: [usize; 2],
    pub(super) simulations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) j_denominator_epsilon: f64,
    pub(super) limits: NearestSpaceLimits,
}

impl NearestSpaceConfig {
    pub fn new(
        radii_um: Vec<f64>,
        probe_grid: [usize; 2],
        simulations: usize,
        seed: u64,
        alpha: f64,
        j_denominator_epsilon: f64,
        limits: NearestSpaceLimits,
    ) -> Result<Self, NearestSpaceError> {
        if radii_um.is_empty() || radii_um.len() > limits.maximum_radii {
            return Err(NearestSpaceError::InvalidConfig {
                reason: "radius count must be within the configured positive bound".into(),
            });
        }
        if radii_um
            .iter()
            .any(|radius| !radius.is_finite() || *radius <= 0.0)
            || radii_um.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(NearestSpaceError::InvalidConfig {
                reason: "radii must be finite, positive, and strictly increasing".into(),
            });
        }
        let requested_probes = probe_grid[0]
            .checked_mul(probe_grid[1])
            .ok_or(NearestSpaceError::SizeOverflow)?;
        if probe_grid.contains(&0) || requested_probes > limits.maximum_probes {
            return Err(NearestSpaceError::InvalidConfig {
                reason: "probe-grid dimensions must be positive and within the probe limit".into(),
            });
        }
        if !crate::spatial_config::resolvable_inference(simulations, alpha) {
            return Err(NearestSpaceError::InvalidConfig {
                reason: "simulations/alpha do not support exact Monte Carlo inference".into(),
            });
        }
        if !j_denominator_epsilon.is_finite()
            || j_denominator_epsilon <= 0.0
            || j_denominator_epsilon >= 1.0
        {
            return Err(NearestSpaceError::InvalidConfig {
                reason: "J denominator epsilon must be finite in (0, 1)".into(),
            });
        }
        Ok(Self {
            radii_um: radii_um.into_boxed_slice(),
            probe_grid,
            simulations,
            seed,
            alpha,
            j_denominator_epsilon,
            limits,
        })
    }

    pub fn radii_um(&self) -> &[f64] {
        &self.radii_um
    }

    /// Requested fixed cell-centred probe grid `[x, y]`.
    pub fn probe_grid(&self) -> [usize; 2] {
        self.probe_grid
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

    /// J is unavailable when `1−F` is at or below this positive floor.
    pub fn j_denominator_epsilon(&self) -> f64 {
        self.j_denominator_epsilon
    }

    pub fn limits(&self) -> NearestSpaceLimits {
        self.limits
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NearestSpaceStatus {
    /// At least one component has exact observed and global-inference support.
    Available,
    /// Fewer than two events make G and J unavailable.
    InsufficientEvents,
    /// Observed curves exist but no component is jointly eligible across null patterns.
    InsufficientInferenceSupport,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DistributionPointStatus {
    Available,
    /// No probe or event center is at least this far from the window boundary.
    NoEligibleCenters,
    /// F requires at least one event and G at least two distinct events.
    InsufficientEvents,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JPointStatus {
    Available,
    MissingComponent,
    DenominatorTooSmall,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NearestSpacePoint {
    pub radius_um: f64,
    pub f_status: DistributionPointStatus,
    pub g_status: DistributionPointStatus,
    pub j_status: JPointStatus,
    pub eligible_probes: usize,
    pub probes_with_event_within_radius: usize,
    pub eligible_event_centers: usize,
    pub events_with_neighbor_within_radius: usize,
    /// Border-corrected empty-space CDF.
    pub f: Option<f64>,
    /// Border-corrected event nearest-neighbour CDF.
    pub g: Option<f64>,
    /// `J=(1-G)/(1-F)` when finite and identified.
    pub j: Option<f64>,
    pub f_inference_eligible: bool,
    pub lower_f: Option<f64>,
    pub upper_f: Option<f64>,
    pub g_inference_eligible: bool,
    pub lower_g: Option<f64>,
    pub upper_g: Option<f64>,
    pub j_inference_eligible: bool,
    pub lower_j: Option<f64>,
    pub upper_j: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NearestSpaceProbeSummary {
    pub requested_grid: [usize; 2],
    pub retained_probe_count: usize,
    pub spacing_um: [f64; 2],
    /// Half-cell diagonal: maximum location displacement inside one grid cell.
    pub maximum_location_error_um: f64,
    pub logical_digest: String,
    pub method: ProbeSamplingMethod,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NearestSpaceGeometrySummary {
    pub point_count: usize,
    pub maximum_radius_um: f64,
    pub nearest_query_count: usize,
    /// Estimated storage for geometry, probes and curves, excluding temporary envelope workspace.
    pub estimated_storage_bytes: usize,
    pub logical_digest: String,
    pub nearest_neighbor_owner: NearestNeighborOwner,
    pub edge_correction: EdgeCorrection,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NearestSpaceConfigurationSummary {
    pub radius_count: usize,
    pub j_denominator_epsilon: f64,
    pub logical_digest: String,
    pub limits: NearestSpaceLimits,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NearestSpaceComponentInference {
    pub p_global: f64,
    pub erl_depth: f64,
    pub critical_depth: f64,
    pub eligible_radius_count: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NearestSpaceInferenceSummary {
    pub f: Option<NearestSpaceComponentInference>,
    pub g: Option<NearestSpaceComponentInference>,
    /// J inference only where every observed/null denominator is stable.
    pub j: Option<NearestSpaceComponentInference>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NearestSpaceResult {
    pub case_id: String,
    pub timepoint: String,
    pub status: NearestSpaceStatus,
    pub window: ClassicalWindowSummary,
    pub probes: NearestSpaceProbeSummary,
    pub geometry: NearestSpaceGeometrySummary,
    pub configuration: NearestSpaceConfigurationSummary,
    pub null_design: ClassicalNullDesign,
    pub curve: Vec<NearestSpacePoint>,
    pub inference: NearestSpaceInferenceSummary,
    pub csr_candidate_draws: usize,
}

#[derive(Debug, Error)]
pub enum NearestSpaceError {
    #[error("nearest-space resource limits must be positive")]
    InvalidResourceLimit,
    #[error("invalid nearest-space configuration: {reason}")]
    InvalidConfig { reason: String },
    #[error("nearest-space pattern coordinate/validity arrays disagree")]
    PatternShapeMismatch,
    #[error("nearest-space pattern has {observed} points; maximum is {maximum}")]
    PointLimitExceeded { observed: usize, maximum: usize },
    #[error("nearest-space deterministic probe grid retains no points inside the window")]
    NoProbesInsideWindow,
    #[error("nearest-space requires more than {maximum} nearest queries")]
    NearestQueryLimitExceeded { maximum: usize },
    #[error("nearest-space conditional CSR used more than {maximum} candidate draws")]
    CsrDrawLimitExceeded { maximum: usize },
    #[error("nearest-space requires {required} retained bytes; maximum is {maximum}")]
    RetainedByteLimitExceeded { required: usize, maximum: usize },
    #[error("nearest-space allocation failed")]
    AllocationFailed,
    #[error("nearest-space size arithmetic overflow")]
    SizeOverflow,
    #[error("nearest-space geometry failed: {reason}")]
    Geometry { reason: String },
    #[error("nearest-space global inference failed: {reason}")]
    Inference { reason: String },
}
