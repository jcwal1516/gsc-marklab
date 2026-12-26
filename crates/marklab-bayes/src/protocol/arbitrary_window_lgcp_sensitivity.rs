use super::arbitrary_window_lgcp_fit::InputIdentity;
use super::arbitrary_window_lgcp_fit::SpatialPpc;
use super::scenario_shift::GridSummary;
use crate::FitState;
use crate::GriddedLgcpPosterior;
use crate::PosteriorDiagnostics;
use crate::WorkerBackend;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Serialize;
#[derive(Debug, Serialize)]
pub struct Scenario {
    pub name: String,
    pub field_amplitude: f64,
    pub field_length_scale_um: f64,
    pub backend: WorkerBackend,
    pub source_backend: WorkerBackend,
    pub input: InputIdentity,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub posterior: GriddedLgcpPosterior,
    pub diagnostics: PosteriorDiagnostics,
    pub spatial_posterior_predictive: Option<SpatialPpc>,
    pub intercept_standardized_shift: f64,
    pub coefficient_standardized_shift: f64,
    pub latent_field_rms_standardized_shift: f64,
    /// Not part of `maximum_standardized_shift`.
    pub expected_count_rms_relative_shift: f64,
    pub maximum_standardized_shift: f64,
    pub material_change: bool,
}

#[derive(Debug, Serialize)]
pub struct SensitivityResult {
    pub format: &'static str,
    pub version: u32,
    pub scenarios: Vec<Scenario>,
    #[serde(flatten)]
    pub summary: GridSummary,
    pub total_draw_node_work: u64,
    pub statistical_unit: StatisticalUnit,
    pub claim_status: ClaimStatus,
}
