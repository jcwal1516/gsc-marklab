//! Prior-generator calibration of the replicated multitype LGCP with a fixed or an inferred
//! kernel: draws from the priors must reproduce the analytic moments of the parameters, of the
//! latent field and of the Poisson residuals.

use crate::backend_versions::NUMPY_VERSION;
use crate::{BackendContract, BayesError, FitState, WorkerBackend};
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use marklab_numerics::all_finite;
use serde::{Deserialize, Serialize};

/// Names and constant report fields of one kernel's calibration.
pub struct Kernel {
    pub label: &'static str,
    request_format: &'static str,
    result_format: &'static str,
    report_format: &'static str,
    moments: &'static [&'static str],
    text: ReportText,
}

#[derive(Debug, Serialize)]
pub struct ReportText {
    pub statistical_unit: StatisticalUnit,
    pub generative_model: &'static str,
    pub analytic_oracles: [&'static str; 3],
    pub assumptions: [&'static str; 4],
    pub finite_result_policy: &'static str,
    pub claim_status: ClaimStatus,
}

pub const FIXED_KERNEL: Kernel = Kernel {
    label: "replicated multitype LGCP prior-calibration",
    request_format:
        "marklab.numpy_replicated_arbitrary_window_multitype_lgcp_prior_calibration_request",
    result_format:
        "marklab.numpy_replicated_arbitrary_window_multitype_lgcp_prior_calibration_result",
    report_format: "marklab.replicated_arbitrary_window_multitype_lgcp_prior_calibration",
    moments: &[
        "intercept",
        "group_effect",
        "covariate_effect",
        "patient_sd",
        "pattern_sd",
    ],
    text: ReportText {
        statistical_unit: StatisticalUnit::Patient,
        generative_model: "patient_pattern_hierarchical_fixed_matern_multitype_poisson_intensity",
        analytic_oracles: [
            "gaussian_and_half_normal_prior_moments",
            "exact_centered_cholesky_covariance",
            "conditional_poisson_standardized_residual_moments",
        ],
        assumptions: [
            "patients_are_the_population_units_and_patterns_remain_nested",
            "type_specific_intensities_are_conditionally_independent_given_latent_effects",
            "the_matern_amplitude_and_length_are_fixed_controls",
            "calibration_thresholds_and_seed_are_declared_before_simulation",
        ],
        finite_result_policy:
            "every_calibration_metric_must_be_finite_and_every_analytic_check_must_pass",
        claim_status: ClaimStatus::ExperimentalPriorGenerativeCalibration,
    },
};

pub const INFERRED_KERNEL: Kernel = Kernel {
    label: "inferred multitype calibration",
    request_format: "marklab.numpy_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_prior_calibration_request",
    result_format: "marklab.numpy_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_prior_calibration_result",
    report_format:
        "marklab.replicated_arbitrary_window_multitype_lgcp_inferred_kernel_prior_calibration",
    moments: &[
        "intercept",
        "group_effect",
        "covariate_effect",
        "patient_sd",
        "pattern_sd",
        "field_amplitude",
        "field_length_scale_um",
    ],
    text: ReportText {
        statistical_unit: StatisticalUnit::Patient,
        generative_model:
            "patient_pattern_hierarchical_inferred_shared_matern_multitype_poisson_intensity",
        analytic_oracles: [
            "gaussian_and_half_normal_prior_moments",
            "conditional_cholesky_whitened_standard_normal_moments",
            "conditional_poisson_standardized_residual_moments",
        ],
        assumptions: [
            "patients_are_population_units_and_patterns_remain_nested",
            "kernel_scales_are_drawn_from_the_declared_inferred_model_priors",
            "type_fields_are_conditionally_independent_given_shared_kernel_scales",
            "thresholds_and_seed_are_declared_before_simulation",
        ],
        finite_result_policy: "every_metric_must_be_finite_and_every_analytic_check_must_pass",
        claim_status: ClaimStatus::ExperimentalInferredKernelPriorGenerativeCalibration,
    },
};

#[derive(Clone, Debug, Serialize)]
pub struct Calibration {
    pub replicates: u32,
    pub maximum_mean_error_sd: f64,
    pub maximum_relative_sd_error: f64,
    #[serde(flatten)]
    pub field: FieldTolerance,
    pub maximum_poisson_residual_mean: f64,
    pub maximum_poisson_residual_second_moment_error: f64,
}

/// The largest error of the latent field, measured as the `FieldOracle` of the kernel does.
#[derive(Clone, Copy, Debug, Serialize)]
pub enum FieldTolerance {
    #[serde(rename = "maximum_field_covariance_rmse_scale")]
    CovarianceRmse(f64),
    #[serde(rename = "maximum_field_whitened_moment_error")]
    WhitenedMoments(f64),
}

impl Calibration {
    pub fn is_valid(&self) -> bool {
        let (FieldTolerance::CovarianceRmse(field) | FieldTolerance::WhitenedMoments(field)) =
            self.field;
        (1_024..=65_536).contains(&self.replicates)
            && [
                self.maximum_mean_error_sd,
                self.maximum_relative_sd_error,
                field,
                self.maximum_poisson_residual_mean,
                self.maximum_poisson_residual_second_moment_error,
            ]
            .into_iter()
            .all(|value| value > 0.0 && value <= 1.0)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Resources {
    pub node_type_rows: usize,
    pub simulation_node_type_work: u64,
    pub maximum_simulation_node_type_work: u64,
    #[serde(flatten)]
    pub kernel: Option<KernelWork>,
    pub estimated_working_bytes: u64,
    pub maximum_working_bytes: u64,
    pub timeout_seconds: u64,
}

/// The cost of factorizing the kernel again for every replicate.
#[derive(Clone, Debug, Serialize)]
pub struct KernelWork {
    pub kernel_cube_work_per_replicate: u64,
    pub kernel_simulation_work: u64,
    pub maximum_kernel_simulation_work: u64,
}

#[derive(Serialize)]
pub struct WorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub numpy_version: &'static str,
    pub source_request_sha256: String,
    pub source_request: serde_json::Value,
    pub calibration: Calibration,
    pub resources: Resources,
    #[serde(skip)]
    kernel: &'static Kernel,
    #[serde(skip)]
    input_sha256: String,
}

impl WorkerRequest {
    /// `source_request` is the JSON of the fit request whose priors are calibrated.
    pub fn new(
        kernel: &'static Kernel,
        input_sha256: String,
        source_request: &[u8],
        calibration: Calibration,
        resources: Resources,
        backend: BackendContract,
    ) -> Result<Self, BayesError> {
        Ok(Self {
            format: kernel.request_format,
            version: 1,
            backend,
            numpy_version: NUMPY_VERSION,
            source_request_sha256: crate::sha256_hex(source_request),
            source_request: serde_json::from_slice(source_request)?,
            calibration,
            resources,
            kernel,
            input_sha256,
        })
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MomentCheck {
    pub component: String,
    pub expected_mean: f64,
    pub observed_mean: f64,
    pub mean_error_sd: f64,
    pub expected_sd: f64,
    pub observed_sd: f64,
    pub relative_sd_error: f64,
    pub passes: bool,
}

impl MomentCheck {
    fn verdict(&self, calibration: &Calibration) -> Option<bool> {
        let values = [
            self.expected_mean,
            self.observed_mean,
            self.mean_error_sd,
            self.expected_sd,
            self.observed_sd,
            self.relative_sd_error,
        ];
        let within = self.mean_error_sd <= calibration.maximum_mean_error_sd
            && self.relative_sd_error <= calibration.maximum_relative_sd_error;
        verdict(&values, within, self.passes)
            .filter(|_| self.expected_sd > 0.0 && self.observed_sd >= 0.0)
    }
}

/// The reported verdict, if it follows from finite `values`.
fn verdict(values: &[f64], within: bool, passes: bool) -> Option<bool> {
    (all_finite(values) && passes == within).then_some(passes)
}

/// The fixed kernel reports a covariance error, the inferred kernel whitened moments.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FieldOracle {
    pub maximum_centering_error: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance_rmse_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whitened_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whitened_second_moment: Option<f64>,
    pub passes: bool,
}

impl FieldOracle {
    fn verdict(&self, tolerance: FieldTolerance) -> Option<bool> {
        let reported = (
            self.covariance_rmse_scale,
            self.whitened_mean,
            self.whitened_second_moment,
        );
        let (error, maximum) = match (tolerance, reported) {
            (FieldTolerance::CovarianceRmse(maximum), (Some(rmse), None, None)) => (rmse, maximum),
            (FieldTolerance::WhitenedMoments(maximum), (None, Some(mean), Some(second_moment))) => {
                (mean.abs().max((second_moment - 1.0).abs()), maximum)
            }
            _ => return None,
        };
        let within = self.maximum_centering_error <= 1e-12 && error <= maximum;
        verdict(&[self.maximum_centering_error, error], within, self.passes)
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PoissonOracle {
    pub standardized_residual_count: u64,
    pub standardized_residual_mean: f64,
    pub standardized_residual_second_moment: f64,
    pub passes: bool,
}

impl PoissonOracle {
    fn verdict(&self, calibration: &Calibration) -> Option<bool> {
        let errors = [
            self.standardized_residual_mean.abs(),
            (self.standardized_residual_second_moment - 1.0).abs(),
        ];
        let within = errors[0] <= calibration.maximum_poisson_residual_mean
            && errors[1] <= calibration.maximum_poisson_residual_second_moment_error;
        verdict(&errors, within, self.passes)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResult {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub numpy_version: String,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub moment_checks: Vec<MomentCheck>,
    pub field_oracle: FieldOracle,
    pub poisson_oracle: PoissonOracle,
}

#[derive(Debug, Serialize)]
pub struct Output {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub numpy_version: String,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub calibration: Calibration,
    pub resources: Resources,
    pub moment_checks: Vec<MomentCheck>,
    pub field_oracle: FieldOracle,
    pub poisson_oracle: PoissonOracle,
    #[serde(flatten)]
    pub text: &'static ReportText,
}

impl WorkerResult {
    pub fn validate(
        &self,
        request: &WorkerRequest,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let calibration = &request.calibration;
        let components = self.moment_checks.iter().map(|row| row.component.as_str());
        let verdicts = self
            .moment_checks
            .iter()
            .map(|row| row.verdict(calibration))
            .chain([
                self.field_oracle.verdict(calibration.field),
                self.poisson_oracle.verdict(calibration),
            ])
            .collect::<Option<Vec<_>>>();
        let complete = self.fit_state == FitState::Complete;
        if self.format != request.kernel.result_format
            || self.version != 1
            || !self.backend.matches(&request.backend)
            || self.numpy_version != NUMPY_VERSION
            || self.request_sha256 != request_sha256
            || self.source_request_sha256 != request.source_request_sha256
            || self.input_sha256 != request.input_sha256
            || !components.eq(request.kernel.moments.iter().copied())
            || self.poisson_oracle.standardized_residual_count
                != request.resources.simulation_node_type_work
            || verdicts.is_none_or(|verdicts| complete != verdicts.iter().all(|passes| *passes))
        {
            return Err(BayesError::WorkerContract(format!(
                "{} result differs",
                request.kernel.label
            )));
        }
        Ok(())
    }

    pub fn into_result(self, request: WorkerRequest) -> Output {
        Output {
            format: request.kernel.report_format,
            version: 1,
            backend: self.backend,
            numpy_version: self.numpy_version,
            input_sha256: self.input_sha256,
            request_sha256: self.request_sha256,
            source_request_sha256: self.source_request_sha256,
            fit_state: self.fit_state,
            calibration: request.calibration,
            resources: request.resources,
            moment_checks: self.moment_checks,
            field_oracle: self.field_oracle,
            poisson_oracle: self.poisson_oracle,
            text: &request.kernel.text,
        }
    }
}
