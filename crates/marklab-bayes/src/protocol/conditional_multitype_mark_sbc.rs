//! Calibration of the conditional multitype mark model on one pattern, and the request, reply and
//! report that the replicated model shares with it. Labels are drawn by enumerating every
//! labelling of a pattern, so patterns must be small.

use super::conditional_multitype_mark::WorkerRequest as FitRequest;
use crate::backend_versions::JAX_VERSION;
use crate::sbc::{
    numpyro_sbc_reply, nuts_sampler_row, sbc_calibration, NumpyroSbc, SbcReplicateRow,
};
use crate::{
    BackendContract, BayesError, DiagnosticPolicy, FitState, NutsSamplingSpec, SbcControls,
    SbcFailure, SbcParameterDiagnostics, WorkerBackend,
};
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::StatisticalUnit;
use serde::{Deserialize, Serialize};

/// Names and constant report fields of one mark model.
pub struct Model {
    pub(super) names: NumpyroSbc,
    pub(super) report_format: &'static str,
    pub(super) text: ReportText,
}

#[derive(Debug, Serialize)]
pub struct ReportText {
    pub statistical_unit: StatisticalUnit,
    pub generative_model: &'static str,
    pub fitted_model: &'static str,
    pub assumptions: &'static [&'static str],
    pub finite_result_policy: &'static str,
    pub claim_status: ClaimStatus,
}

pub const ONE_PATTERN: Model = Model {
    names: NumpyroSbc {
        label: "conditional multitype",
        request_format: "marklab.numpyro_conditional_multitype_mark_sbc_request",
        result_format: "marklab.numpyro_conditional_multitype_mark_sbc_result",
    },
    report_format: "marklab.conditional_multitype_mark_sbc",
    text: ReportText {
        statistical_unit: StatisticalUnit::OneFixedLocationPattern,
        generative_model: "exact_normalized_finite_state_symmetric_categorical_gibbs",
        fitted_model: "single_site_conditional_composite_pseudoposterior",
        assumptions: &[
            "all_finite_joint_states_are_enumerated_exactly",
            "truths_are_drawn_from_the_declared_fit_priors",
            "every_failed_replicate_is_retained_with_its_reason",
            "calibration_failure_is_not_repaired_by_threshold_or_seed_search",
        ],
        finite_result_policy:
            "accept_only_exact_dispositions_finite_diagnostics_and_declared_rank_coverage_bounds",
        claim_status: ClaimStatus::ExperimentalSimulationCalibration,
    },
};

/// The patterns and parameters that a reply must describe.
pub struct Design {
    pub model: &'static Model,
    pub input_sha256: String,
    pub types: usize,
    /// `None` for the model of one pattern, whose rows count types without a pattern level.
    pub patterns: Option<usize>,
    pub points_per_pattern: usize,
    pub parameters: Vec<String>,
    pub sampling: NutsSamplingSpec,
}

impl Design {
    pub fn one_pattern(fit: &FitRequest) -> Self {
        Self {
            model: &ONE_PATTERN,
            input_sha256: fit.input_sha256.clone(),
            types: fit.type_ids.len(),
            patterns: None,
            points_per_pattern: fit.points.len(),
            parameters: parameter_names(&fit.type_ids),
            sampling: fit.sampling.clone(),
        }
    }

    /// Labellings of one pattern.
    pub fn states(&self) -> u64 {
        (self.types as u64).pow(self.points_per_pattern as u32)
    }

    pub fn enumeration_bytes(&self) -> u64 {
        self.states() * (2 * self.points_per_pattern as u64 + 16)
    }

    pub fn iterations(&self, replicates: u32) -> u64 {
        u64::from(replicates) * self.sampling.total_iterations()
    }
}

fn parameter_names(type_ids: &[String]) -> Vec<String> {
    let mut names = type_ids[1..]
        .iter()
        .map(|identity| format!("intercept:{identity}"))
        .collect::<Vec<_>>();
    for left in 0..type_ids.len() {
        for right in left..type_ids.len() {
            if left != 0 || right != 0 {
                names.push(format!("potential:{}|{}", type_ids[left], type_ids[right]));
            }
        }
    }
    names.extend(pair_names("affinity", type_ids));
    names
}

/// `prefix:left|right` for every pair of distinct types.
pub(super) fn pair_names<'a>(
    prefix: &'a str,
    type_ids: &'a [String],
) -> impl Iterator<Item = String> + 'a {
    type_ids.iter().enumerate().flat_map(move |(index, left)| {
        type_ids[index + 1..]
            .iter()
            .map(move |right| format!("{prefix}:{left}|{right}"))
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct Calibration {
    pub replicates: u32,
    pub rank_bins: u32,
    pub interval_probability: f64,
    pub minimum_rank_uniformity_p_value: f64,
    pub minimum_coverage: f64,
    pub maximum_coverage: f64,
}

sbc_calibration!(Calibration {});

#[derive(Clone, Debug, Serialize)]
pub struct Resources {
    pub maximum_states: u64,
    pub state_count: u64,
    pub maximum_enumeration_work: u64,
    pub enumeration_work: u64,
    pub maximum_enumeration_bytes: u64,
    pub enumeration_bytes: u64,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: usize,
    pub timeout_seconds: u64,
}

/// `Limits` is the `Resources` of the model.
#[derive(Serialize)]
pub struct WorkerRequest<'a, Limits> {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: &'a str,
    pub source_request: serde_json::Value,
    pub calibration: Calibration,
    pub resources: Limits,
    #[serde(skip)]
    design: Design,
}

impl<'a, Limits> WorkerRequest<'a, Limits> {
    /// `source_request` is the JSON of the fit request that `design` describes.
    pub fn new(
        design: Design,
        source_request: &[u8],
        source_request_sha256: &'a str,
        controls: SbcControls,
        resources: Limits,
        backend: BackendContract,
    ) -> Result<Self, BayesError> {
        Ok(Self {
            format: design.model.names.request_format,
            version: 1,
            backend,
            jax_version: JAX_VERSION,
            source_request_sha256,
            source_request: serde_json::from_slice(source_request)?,
            calibration: controls.into(),
            resources,
            design,
        })
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReplicateParameter {
    pub parameter: String,
    pub truth: f64,
    pub rank: u32,
    pub covered: bool,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Replicate {
    pub replicate: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_type_counts: Option<Vec<u64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_pattern_type_counts: Option<Vec<Vec<u64>>>,
    pub parameters: Vec<ReplicateParameter>,
    pub r_hat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
    pub minimum_ebfmi: f64,
    pub divergences: u64,
    pub max_tree_depth_hits: u64,
}

impl Replicate {
    fn describes(&self, design: &Design) -> bool {
        let counts = match (
            design.patterns,
            &self.simulated_type_counts,
            &self.simulated_pattern_type_counts,
        ) {
            (None, Some(counts), None) => std::slice::from_ref(counts),
            (Some(patterns), None, Some(counts)) if counts.len() == patterns => counts,
            _ => return false,
        };
        let names = self.parameters.iter().map(|row| &row.parameter);
        names.eq(&design.parameters)
            && counts.iter().all(|counts| {
                counts.len() == design.types
                    && counts.iter().sum::<u64>() == design.points_per_pattern as u64
            })
    }
}

impl SbcReplicateRow for Replicate {
    fn replicate(&self) -> u32 {
        self.replicate
    }
    fn ranks(&self) -> Vec<(u32, bool)> {
        let rows = self.parameters.iter();
        rows.map(|row| (row.rank, row.covered)).collect()
    }
    fn truths_valid(&self) -> bool {
        self.parameters.iter().all(|row| row.truth.is_finite())
    }
    nuts_sampler_row!();
}

/// Labellings of one pattern, and their log normalizer when every parameter is zero.
#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum EnumerationOracle {
    OnePattern {
        state_count: u64,
        zero_parameter_log_normalizer: f64,
    },
    EachPattern {
        states_per_pattern: u64,
        zero_parameter_log_normalizer_per_pattern: f64,
    },
}

impl EnumerationOracle {
    fn describes(&self, design: &Design) -> bool {
        let (states, log_normalizer) = match (design.patterns, self) {
            (
                None,
                Self::OnePattern {
                    state_count,
                    zero_parameter_log_normalizer,
                },
            ) => (state_count, zero_parameter_log_normalizer),
            (
                Some(_),
                Self::EachPattern {
                    states_per_pattern,
                    zero_parameter_log_normalizer_per_pattern,
                },
            ) => (
                states_per_pattern,
                zero_parameter_log_normalizer_per_pattern,
            ),
            _ => return false,
        };
        let expected = design.points_per_pattern as f64 * (design.types as f64).ln();
        *states == design.states() && (log_normalizer - expected).abs() <= 1e-12
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Diagnostic {
    pub parameter: String,
    pub rank_histogram: Vec<u32>,
    pub rank_uniformity_p_value: f64,
    pub coverage_90: f64,
    pub mean_normalized_rank: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResult {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub enumeration_oracle: EnumerationOracle,
    pub replicates: Vec<Replicate>,
    pub failures: Vec<SbcFailure>,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Serialize)]
pub struct Output<Limits> {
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
    pub resources: Limits,
    pub enumeration_oracle: EnumerationOracle,
    pub replicates: Vec<Replicate>,
    pub failures: Vec<SbcFailure>,
    pub diagnostics: Vec<Diagnostic>,
    #[serde(flatten)]
    pub text: &'static ReportText,
}

impl WorkerResult {
    pub fn validate<Limits>(
        &self,
        request: &WorkerRequest<'_, Limits>,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let design = &request.design;
        let names = &design.model.names;
        let reply = numpyro_sbc_reply!(self);
        names.check_identity(
            &reply,
            &request.backend,
            request_sha256,
            request.calibration.replicates,
        )?;
        if self.input_sha256 != design.input_sha256
            || self.source_request_sha256 != request.source_request_sha256
        {
            return Err(names.source_differs());
        }
        let summary_names = self.diagnostics.iter().map(|row| &row.parameter);
        if !self.enumeration_oracle.describes(design)
            || !self.replicates.iter().all(|row| row.describes(design))
            || !summary_names.eq(&design.parameters)
        {
            return Err(BayesError::WorkerContract(format!(
                "{} SBC enumeration, simulated labels or parameter names differ",
                names.label
            )));
        }
        let summaries = self
            .diagnostics
            .iter()
            .map(|row| SbcParameterDiagnostics {
                rank_histogram: row.rank_histogram.clone(),
                rank_uniformity_p_value: row.rank_uniformity_p_value,
                coverage_90: row.coverage_90,
                mean_normalized_rank: row.mean_normalized_rank,
            })
            .collect::<Vec<_>>();
        names.check_rows(
            &reply,
            &summaries.iter().collect::<Vec<_>>(),
            &request.calibration,
            &design.sampling,
            &DiagnosticPolicy::default(),
        )
    }

    pub fn into_result<Limits>(self, request: WorkerRequest<'_, Limits>) -> Output<Limits> {
        let model = request.design.model;
        Output {
            format: model.report_format,
            version: 1,
            backend: self.backend,
            jax_version: self.jax_version,
            input_sha256: self.input_sha256,
            request_sha256: self.request_sha256,
            source_request_sha256: self.source_request_sha256,
            fit_state: self.fit_state,
            sampling: request.design.sampling,
            calibration: request.calibration,
            resources: request.resources,
            enumeration_oracle: self.enumeration_oracle,
            replicates: self.replicates,
            failures: self.failures,
            diagnostics: self.diagnostics,
            text: &model.text,
        }
    }
}
