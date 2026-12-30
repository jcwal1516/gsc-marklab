use crate::result_vocabulary::{
    CompartmentInterfaceEventPolicy, EdgeCorrection, IntensityBoundaryCorrection,
    IntensityCrossFit, IntensityEstimator,
};
use serde::{Deserialize, Serialize};

use crate::spatial::{
    ClassicalWindowSummary, InhomogeneousPairCorrelationPoint, PairCorrelationKernel,
};

use super::{
    g_types::validate_pair_bandwidth, InhomogeneousSpatialError, InhomogeneousSpatialInference,
    InhomogeneousSpatialPoint,
};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PiecewiseCompartmentSpatialLimits {
    pub maximum_points: usize,
    pub maximum_radii: usize,
    pub maximum_compartment_queries: usize,
    /// Maximum indexed directed pair visits across observed and null patterns.
    pub maximum_pair_visits: usize,
    /// Maximum rejection-sampling candidate draws across all null patterns.
    pub maximum_null_draws: usize,
    pub maximum_retained_bytes: usize,
}

crate::spatial_config::impl_spatial_limits!(
    PiecewiseCompartmentSpatialLimits,
    InhomogeneousSpatialError,
    maximum_points,
    maximum_radii,
    maximum_compartment_queries,
    maximum_pair_visits,
    maximum_null_draws,
    maximum_retained_bytes,
);

#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseCompartmentSpatialConfig {
    pub(super) radii_um: Box<[f64]>,
    pub(super) simulations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) limits: PiecewiseCompartmentSpatialLimits,
}

impl PiecewiseCompartmentSpatialConfig {
    pub fn new(
        radii_um: Vec<f64>,
        simulations: usize,
        seed: u64,
        alpha: f64,
        limits: PiecewiseCompartmentSpatialLimits,
    ) -> Result<Self, InhomogeneousSpatialError> {
        if radii_um.is_empty()
            || radii_um.len() > limits.maximum_radii
            || !crate::spatial_config::valid_kl_radii(&radii_um)
            || !crate::spatial_config::resolvable_inference(simulations, alpha)
        {
            return Err(InhomogeneousSpatialError::InvalidConfig(
                "radii or inference controls are invalid".into(),
            ));
        }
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

    pub fn limits(&self) -> PiecewiseCompartmentSpatialLimits {
        self.limits
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PiecewiseCompartmentRole {
    /// Compartment with negative signed interface distance.
    Negative,
    /// Compartment with positive signed interface distance.
    Positive,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PiecewiseCompartmentIntensityPoint {
    pub row: usize,
    pub role: PiecewiseCompartmentRole,
    pub compartment_id: String,
    pub observed_compartment_count: usize,
    pub training_point_count: usize,
    /// Training count divided by exact compartment area.
    pub intensity_per_um2: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PiecewiseCompartmentIntensityLevel {
    pub role: PiecewiseCompartmentRole,
    pub compartment_id: String,
    pub area_um2: f64,
    pub event_count: usize,
    pub leave_one_out_training_count: usize,
    pub intensity_per_um2: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PiecewiseCompartmentIntensitySummary {
    pub estimator: IntensityEstimator,
    pub cross_fit: IntensityCrossFit,
    pub boundary_correction: IntensityBoundaryCorrection,
    pub interface_event_policy: CompartmentInterfaceEventPolicy,
    pub partition_digest: String,
    pub artifact_digest: String,
    pub negative: PiecewiseCompartmentIntensityLevel,
    pub positive: PiecewiseCompartmentIntensityLevel,
    pub point_values: Vec<PiecewiseCompartmentIntensityPoint>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PiecewiseCompartmentSpatialResult {
    pub case_id: String,
    pub timepoint: String,
    pub window: ClassicalWindowSummary,
    pub intensity: PiecewiseCompartmentIntensitySummary,
    pub edge_correction: EdgeCorrection,
    pub configuration_digest: String,
    pub compartment_queries: usize,
    pub observed_pair_visits: usize,
    pub total_pair_visits: usize,
    pub estimated_storage_bytes: usize,
    pub limits: PiecewiseCompartmentSpatialLimits,
    pub curve: Vec<InhomogeneousSpatialPoint>,
    pub inference: InhomogeneousSpatialInference,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseCompartmentPairCorrelationConfig {
    pub(super) intensity: PiecewiseCompartmentSpatialConfig,
    pub(super) pair_bandwidth_um: f64,
}

impl PiecewiseCompartmentPairCorrelationConfig {
    pub fn new(
        intensity: PiecewiseCompartmentSpatialConfig,
        pair_bandwidth_um: f64,
    ) -> Result<Self, InhomogeneousSpatialError> {
        validate_pair_bandwidth(
            intensity.radii_um(),
            pair_bandwidth_um,
            InhomogeneousSpatialError::InvalidConfig,
        )?;
        Ok(Self {
            intensity,
            pair_bandwidth_um,
        })
    }

    pub fn intensity_config(&self) -> &PiecewiseCompartmentSpatialConfig {
        &self.intensity
    }

    pub fn pair_bandwidth_um(&self) -> f64 {
        self.pair_bandwidth_um
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PiecewiseCompartmentPairCorrelationResult {
    pub case_id: String,
    pub timepoint: String,
    pub window: ClassicalWindowSummary,
    pub intensity: PiecewiseCompartmentIntensitySummary,
    pub kernel: PairCorrelationKernel,
    pub pair_bandwidth_um: f64,
    pub edge_correction: EdgeCorrection,
    pub configuration_digest: String,
    pub compartment_queries: usize,
    pub observed_pair_visits: usize,
    pub total_pair_visits: usize,
    pub estimated_storage_bytes: usize,
    pub limits: PiecewiseCompartmentSpatialLimits,
    pub curve: Vec<InhomogeneousPairCorrelationPoint>,
    pub inference: InhomogeneousSpatialInference,
}
