//! Calibration of the replicated LGCP with a fixed kernel, and the request, reply and report
//! that the inferred-kernel calibration shares with it.

use super::replicated_arbitrary_window_lgcp_fit::WorkerRequest as FitRequest;
use crate::backend_versions::JAX_VERSION;
use crate::sbc::{
    numpyro_sbc_reply, sbc_calibration, scalar_sbc_diagnostics, scalar_sbc_replicate, NumpyroSbc,
    SbcDiagnosticSet, SbcReplicateRow,
};
use crate::{
    BackendContract, BayesError, FitState, NutsSamplingSpec, SbcControls, SbcFailure, WorkerBackend,
};
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::{Deserialize, Serialize};

/// What distinguishes the calibrations of the two kernels, besides the calibrated quantities.
pub struct Kernel {
    pub(super) names: NumpyroSbc,
    pub(super) report_format: &'static str,
    pub(super) assumptions: &'static [&'static str],
}

pub const FIXED_KERNEL: Kernel = Kernel {
    names: NumpyroSbc {
        label: "replicated LGCP",
        request_format: "marklab.numpyro_replicated_arbitrary_window_lgcp_sbc_request",
        result_format: "marklab.numpyro_replicated_arbitrary_window_lgcp_sbc_result",
    },
    report_format: "marklab.replicated_arbitrary_window_lgcp_sbc",
    assumptions: &[
        "prior_generative_counts_use_the_exact_replicated_hierarchy",
        "every_failed_replicate_is_retained_with_its_reason",
        "patients_not_patterns_nodes_or_cells_are_population_replicates",
    ],
};

scalar_sbc_replicate! {
    Replicate by quantity, after simulated_total_events {
        true_group_effect, group_effect_rank, group_effect_covered;
        true_patient_sd, patient_sd_rank, patient_sd_covered;
        true_pattern_sd, pattern_sd_rank, pattern_sd_covered;
        true_latent_node, latent_node_rank, latent_node_covered;
    }
}

scalar_sbc_diagnostics! {
    Diagnostics { group_effect, patient_sd, pattern_sd, latent_node, }
}

#[derive(Clone, Debug, Serialize)]
pub struct Calibration {
    pub replicates: u32,
    pub rank_bins: u32,
    pub interval_probability: f64,
    pub latent_node_index: usize,
    pub minimum_rank_uniformity_p_value: f64,
    pub minimum_coverage: f64,
    pub maximum_coverage: f64,
}

sbc_calibration!(Calibration {
    latent_node_index: 0
});

#[derive(Clone, Debug, Serialize)]
pub struct Resources {
    pub maximum_replicates: u32,
    pub maximum_simulated_nodes: u64,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: usize,
    pub timeout_seconds: u64,
}

/// Embeds the fit request of either kernel as `Source`.
#[derive(Serialize)]
pub struct WorkerRequest<'a, Source> {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: &'a str,
    pub source_request: Source,
    pub calibration: Calibration,
    pub resources: Resources,
    #[serde(skip)]
    kernel: &'static Kernel,
    #[serde(skip)]
    fit: &'a FitRequest,
}

impl<'a, Source> WorkerRequest<'a, Source> {
    /// `fit` is the fixed-kernel request that holds the patterns and sampling settings.
    pub fn new(
        kernel: &'static Kernel,
        fit: &'a FitRequest,
        source_request: Source,
        source_request_sha256: &'a str,
        controls: SbcControls,
        backend: BackendContract,
    ) -> Self {
        let replicates = u64::from(controls.replicates);
        Self {
            format: kernel.names.request_format,
            version: 1,
            backend,
            jax_version: JAX_VERSION,
            source_request_sha256,
            source_request,
            calibration: controls.into(),
            resources: Resources {
                maximum_replicates: controls.replicates,
                maximum_simulated_nodes: replicates * fit.resources.maximum_total_nodes as u64,
                maximum_total_iterations: replicates * fit.sampling.total_iterations(),
                maximum_output_bytes: 2 * 1_048_576,
                timeout_seconds: fit.resources.timeout_seconds,
            },
            kernel,
            fit,
        }
    }
}

/// `Row` and `Summaries` are the `Replicate` and `Diagnostics` of the kernel.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResult<Row, Summaries> {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub replicates: Vec<Row>,
    pub failures: Vec<SbcFailure>,
    pub diagnostics: Summaries,
    pub physical_latent_pattern_id: String,
    pub physical_latent_node_id: String,
}

#[derive(Debug, Serialize)]
pub struct Output<Row, Summaries> {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub sampling: NutsSamplingSpec,
    pub calibration: Calibration,
    pub resources: Resources,
    pub replicates: Vec<Row>,
    pub failures: Vec<SbcFailure>,
    pub diagnostics: Summaries,
    pub physical_latent_pattern_id: String,
    pub physical_latent_node_id: String,
    pub statistical_unit: StatisticalUnit,
    pub assumptions: &'static [&'static str],
    pub finite_result_policy: &'static str,
    pub claim_status: ClaimStatus,
}

impl<Row: SbcReplicateRow, Summaries: SbcDiagnosticSet> WorkerResult<Row, Summaries> {
    pub fn validate<Source>(
        &self,
        request: &WorkerRequest<'_, Source>,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let (names, fit) = (&request.kernel.names, request.fit);
        let reply = numpyro_sbc_reply!(self);
        names.check_identity(
            &reply,
            &request.backend,
            request_sha256,
            request.calibration.replicates,
        )?;
        let node = (
            self.physical_latent_pattern_id.as_str(),
            self.physical_latent_node_id.as_str(),
        );
        if self.input_sha256 != fit.input_sha256
            || self.source_request_sha256 != request.source_request_sha256
            || node != fit.first_node_identity()
        {
            return Err(names.source_differs());
        }
        names.check_rows(
            &reply,
            &self.diagnostics.summaries(),
            &request.calibration,
            &fit.sampling,
            &fit.diagnostic_policy,
        )
    }

    pub fn into_result<Source>(self, request: WorkerRequest<'_, Source>) -> Output<Row, Summaries> {
        Output {
            format: request.kernel.report_format,
            version: 1,
            backend: self.backend,
            jax_version: self.jax_version,
            input_sha256: self.input_sha256,
            request_sha256: self.request_sha256,
            source_request_sha256: self.source_request_sha256,
            fit_state: self.fit_state,
            sampling: request.fit.sampling.clone(),
            calibration: request.calibration,
            resources: request.resources,
            replicates: self.replicates,
            failures: self.failures,
            diagnostics: self.diagnostics,
            physical_latent_pattern_id: self.physical_latent_pattern_id,
            physical_latent_node_id: self.physical_latent_node_id,
            statistical_unit: StatisticalUnit::Patient,
            assumptions: request.kernel.assumptions,
            finite_result_policy:
                "accept_only_complete_finite_replicates_and_declared_calibration_bounds",
            claim_status: ClaimStatus::ExperimentalSimulationCalibration,
        }
    }
}
