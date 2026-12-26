use crate::result_vocabulary::{
    BandwidthSelectionMethod, BandwidthSelectionObjective, BandwidthTieBreak,
};
use serde::{Deserialize, Serialize};

use super::{
    InhomogeneousSpatialConfig, InhomogeneousSpatialError, InhomogeneousSpatialLimits,
    InhomogeneousSpatialResult,
};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianBandwidthSelectionLimits {
    pub maximum_candidates: usize,
    /// Maximum kernel/probe evaluations across all candidate event fits.
    pub maximum_intensity_evaluations: usize,
}

impl GaussianBandwidthSelectionLimits {
    pub fn new(
        maximum_candidates: usize,
        maximum_intensity_evaluations: usize,
    ) -> Result<Self, InhomogeneousSpatialError> {
        if maximum_candidates == 0 || maximum_intensity_evaluations == 0 {
            return Err(InhomogeneousSpatialError::InvalidResourceLimit);
        }
        Ok(Self {
            maximum_candidates,
            maximum_intensity_evaluations,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GaussianBandwidthSelectionConfig {
    pub(super) radii_um: Box<[f64]>,
    pub(super) candidate_bandwidths_um: Box<[f64]>,
    pub(super) integration_grid: [usize; 2],
    pub(super) simulations: usize,
    pub(super) seed: u64,
    pub(super) alpha: f64,
    pub(super) minimum_intensity_per_um2: f64,
    pub(super) analysis_limits: InhomogeneousSpatialLimits,
    pub(super) selection_limits: GaussianBandwidthSelectionLimits,
}

impl GaussianBandwidthSelectionConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        radii_um: Vec<f64>,
        candidate_bandwidths_um: Vec<f64>,
        integration_grid: [usize; 2],
        simulations: usize,
        seed: u64,
        alpha: f64,
        minimum_intensity_per_um2: f64,
        analysis_limits: InhomogeneousSpatialLimits,
        selection_limits: GaussianBandwidthSelectionLimits,
    ) -> Result<Self, InhomogeneousSpatialError> {
        if candidate_bandwidths_um.is_empty()
            || candidate_bandwidths_um.len() > selection_limits.maximum_candidates
            || candidate_bandwidths_um
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || candidate_bandwidths_um
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
        {
            return Err(InhomogeneousSpatialError::InvalidConfig(
                "candidate bandwidths must be nonempty, bounded, finite, positive, and increasing"
                    .into(),
            ));
        }
        InhomogeneousSpatialConfig::new(
            radii_um.clone(),
            candidate_bandwidths_um[0],
            integration_grid,
            simulations,
            seed,
            alpha,
            minimum_intensity_per_um2,
            analysis_limits,
        )?;
        Ok(Self {
            radii_um: radii_um.into_boxed_slice(),
            candidate_bandwidths_um: candidate_bandwidths_um.into_boxed_slice(),
            integration_grid,
            simulations,
            seed,
            alpha,
            minimum_intensity_per_um2,
            analysis_limits,
            selection_limits,
        })
    }

    pub fn candidate_bandwidths_um(&self) -> &[f64] {
        &self.candidate_bandwidths_um
    }

    pub fn analysis_limits(&self) -> InhomogeneousSpatialLimits {
        self.analysis_limits
    }

    pub fn selection_limits(&self) -> GaussianBandwidthSelectionLimits {
        self.selection_limits
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianBandwidthCandidateScore {
    pub bandwidth_um: f64,
    pub mean_log_leave_one_out_intensity: f64,
    pub minimum_intensity_per_um2: f64,
    pub maximum_intensity_per_um2: f64,
    pub intensity_evaluations: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GaussianBandwidthSelectionSummary {
    pub method: BandwidthSelectionMethod,
    pub objective: BandwidthSelectionObjective,
    pub tie_break: BandwidthTieBreak,
    /// Whether selection inspected downstream K/L/g values. Always `false` for this method.
    pub selection_uses_spatial_curve: bool,
    pub selected_index: usize,
    pub selected_bandwidth_um: f64,
    pub candidates: Vec<GaussianBandwidthCandidateScore>,
    pub intensity_evaluations: usize,
    pub artifact_digest: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SelectedInhomogeneousSpatialResult {
    pub selection: GaussianBandwidthSelectionSummary,
    pub analysis: InhomogeneousSpatialResult,
    pub configuration_digest: String,
    pub estimated_storage_bytes: usize,
    pub selection_limits: GaussianBandwidthSelectionLimits,
}
