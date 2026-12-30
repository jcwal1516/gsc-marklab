//! Coregionalized replicated multitype LGCP with cross-type correlated latent fields (NumPyro).
//!
//! Likelihood, quadrature, fixed effects, hierarchy priors and centring are those of
//! `replicated_arbitrary_window_multitype_lgcp`. Set `Z = field_raw chol(K + jitter I)^T`
//! for unit-variance Matérn-3/2 `K` with length `field_length_scale_um`. Before centring,
//! `diag(field_scale) C Z` has covariance `field_scale_t field_scale_u (C C^T)_tu (K + jitter I)(x,y)`.
//! The worker centres each row of `Z` within its pattern before mixing. Priors are
//! `field_scale_t ~ HalfNormal(marginal_field_scale)`, `C ~
//! LKJCholesky(types, lkj_concentration)` with concentration at least 1, and
//! `field_length_scale_um ~ HalfNormal(field_length_scale_scale_um)`. Posterior correlation
//! matrices must have unit diagonal and be positive definite. The zero-correlation null is
//! reported as a descriptor and is not tested.

use super::posterior_validation::{fit_state_valid, summary_valid};
use super::replicated_arbitrary_window_multitype_lgcp::pair_differences_valid;
use super::replicated_arbitrary_window_multitype_lgcp::type_pairs;
use super::replicated_arbitrary_window_multitype_lgcp::type_posteriors_valid;
use super::replicated_arbitrary_window_multitype_lgcp::PairDifference;
use super::replicated_arbitrary_window_multitype_lgcp::PatternTypePredictive;
use super::replicated_arbitrary_window_multitype_lgcp::TypePosterior;
use super::replicated_arbitrary_window_multitype_lgcp_inferred_kernel as inferred_kernel;
use crate::backend_versions::JAX_VERSION;
use crate::sha256_hex;
use crate::BackendContract;
use crate::BayesError;
use crate::DiagnosticPolicy;
use crate::FitState;
use crate::McseScalarSummary;
use crate::PosteriorDiagnostics;
use crate::SamplingSummary;
use crate::WorkerBackend;
use marklab_core::backend::ClaimStatus;
use marklab_core::vocabulary::NullHypothesis;
use marklab_core::vocabulary::StatisticalUnit;
use serde::Deserialize;
use serde::Serialize;
use std::collections::BTreeSet;

pub struct ValidationContext<'a> {
    pub source_value: &'a serde_json::Value,
    pub backend: &'a BackendContract,
    pub source_request_bytes: &'a [u8],
    pub request_sha256: &'a str,
    pub input_sha256: &'a str,
    pub correlation_prior: &'a CorrelationPrior,
    pub resources: &'a Resources,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CorrelationPrior {
    pub lkj_concentration: f64,
    pub marginal_field_scale: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    pub coregionalization_work: u64,
    pub maximum_coregionalization_work: u64,
    pub maximum_output_bytes: usize,
    pub timeout_seconds: u64,
}

#[derive(Serialize)]
pub struct WorkerRequest<'a> {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub source_request_sha256: &'a str,
    pub source_request: serde_json::Value,
    pub correlation_prior: CorrelationPrior,
    pub resources: Resources,
    pub maximum_tree_depth: u32,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TypeFieldScale {
    pub type_id: String,
    pub scale: McseScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CrossTypeCorrelation {
    pub type_a: String,
    pub type_b: String,
    pub correlation: McseScalarSummary,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CoregionalizationOracle {
    pub target_correlation_matrix: Vec<f64>,
    pub reconstructed_correlation_matrix: Vec<f64>,
    pub maximum_absolute_error: f64,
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
    pub sampling: SamplingSummary,
    pub field_length_scale_um: McseScalarSummary,
    pub type_field_scales: Vec<TypeFieldScale>,
    pub cross_type_correlations: Vec<CrossTypeCorrelation>,
    pub posterior_mean_correlation_matrix: Vec<f64>,
    pub type_posteriors: Vec<TypePosterior>,
    pub group_effect_differences: Vec<PairDifference>,
    pub pattern_type_posterior_predictive: Vec<PatternTypePredictive>,
    pub diagnostics: PosteriorDiagnostics,
    pub coregionalization_oracle: CoregionalizationOracle,
    pub coregionalization_work: u64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub format: String,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub input_sha256: String,
    pub request_sha256: String,
    pub source_request_sha256: String,
    pub fit_state: FitState,
    pub sampling: SamplingSummary,
    pub field_length_scale_um: McseScalarSummary,
    pub type_field_scales: Vec<TypeFieldScale>,
    pub cross_type_correlations: Vec<CrossTypeCorrelation>,
    pub posterior_mean_correlation_matrix: Vec<f64>,
    pub type_posteriors: Vec<TypePosterior>,
    pub group_effect_differences: Vec<PairDifference>,
    pub pattern_type_posterior_predictive: Vec<PatternTypePredictive>,
    pub diagnostics: PosteriorDiagnostics,
    pub coregionalization_oracle: CoregionalizationOracle,
    pub correlation_prior: CorrelationPrior,
    pub resources: Resources,
    pub patient_count: usize,
    pub pattern_count: usize,
    pub type_count: usize,
    pub total_node_count: usize,
    pub total_event_count: u64,
    pub statistical_unit: StatisticalUnit,
    pub pattern_unit: String,
    pub likelihood: String,
    pub null_model: NullHypothesis,
    pub correlation_parameterization: String,
    pub assumptions: Vec<String>,
    pub finite_result_policy: String,
    pub claim_status: ClaimStatus,
}

macro_rules! fit_matches {
    ($fit:expr, $expected:expr, $types:expr) => {{
        let (fit, expected, types) = ($fit, $expected, $types);
        let fixed = &expected.source_value["source_request"];
        let sampling = inferred_kernel::sampling(fixed)?;
        let oracle = &fit.coregionalization_oracle;
        fit.backend.matches(expected.backend)
            && fit.jax_version == JAX_VERSION
            && fit.input_sha256 == expected.input_sha256
            && fit.request_sha256 == expected.request_sha256
            && fit.source_request_sha256 == sha256_hex(expected.source_request_bytes)
            && fit.sampling.matches(&sampling)
            && summary_valid(&fit.field_length_scale_um)
            && fit.field_length_scale_um.mean > 0.0
            && field_scales_valid(&fit.type_field_scales, types)
            && correlations_valid(&fit.cross_type_correlations, types)
            && validate_correlation_matrix(&fit.posterior_mean_correlation_matrix, types.len())
                .is_ok()
            && type_posteriors_valid(&fit.type_posteriors, types)
            && pair_differences_valid(&fit.group_effect_differences, types)
            && inferred_kernel::predictive_valid(
                &fit.pattern_type_posterior_predictive,
                fixed,
                sampling.completed_draws(),
            )
            && oracle.target_correlation_matrix.len() == 9
            && oracle.reconstructed_correlation_matrix.len() == 9
            && oracle.maximum_absolute_error.is_finite()
            && oracle.maximum_absolute_error <= 1e-12
            && fit_state_valid(
                fit.fit_state,
                &fit.diagnostics,
                &DiagnosticPolicy::default(),
            )
    }};
}

impl Output {
    pub fn validate_for(&self, expected: &ValidationContext<'_>) -> Result<(), BayesError> {
        let types = type_ids(expected)?;
        let fixed = &expected.source_value["source_request"];
        let rows = |name: &str| fixed[name].as_array().map(Vec::len);
        let event_count = fixed["node_type_counts"]
            .as_array()
            .map(|rows| rows.iter().filter_map(|row| row["count"].as_u64()).sum());
        if self.format != "marklab.correlated_replicated_arbitrary_window_multitype_lgcp"
            || self.version != 1
            || !fit_matches!(self, expected, &types)
            || self.correlation_prior != *expected.correlation_prior
            || self.resources != *expected.resources
            || rows("patients") != Some(self.patient_count)
            || rows("patterns") != Some(self.pattern_count)
            || self.type_count != types.len()
            || rows("nodes") != Some(self.total_node_count)
            || event_count != Some(self.total_event_count)
            || self.statistical_unit != StatisticalUnit::Patient
            || self.pattern_unit != "slide_pattern_nested_in_patient"
            || self.correlation_parameterization
                != "lower_triangular_lkj_cholesky_with_positive_marginal_field_scales"
        {
            return Err(BayesError::WorkerContract(
                "durable correlated multitype LGCP result differs".into(),
            ));
        }
        Ok(())
    }
}

pub fn validate_worker(
    result: &WorkerResult,
    expected: &ValidationContext<'_>,
) -> Result<(), BayesError> {
    let types = type_ids(expected)?;
    if result.format
        != "marklab.numpyro_correlated_replicated_arbitrary_window_multitype_lgcp_result"
        || result.version != 1
        || !fit_matches!(result, expected, &types)
        || result.coregionalization_work != expected.resources.coregionalization_work
    {
        return Err(BayesError::WorkerContract(
            "correlated multitype LGCP backend result differs".into(),
        ));
    }
    Ok(())
}

fn type_ids(expected: &ValidationContext<'_>) -> Result<Vec<String>, BayesError> {
    Ok(expected.source_value["source_request"]["type_ids"]
        .as_array()
        .ok_or_else(|| BayesError::WorkerContract("correlated type identities differ".into()))?
        .iter()
        .filter_map(|value| value.as_str().map(str::to_owned))
        .collect())
}

fn field_scales_valid(rows: &[TypeFieldScale], types: &[String]) -> bool {
    let identities = rows
        .iter()
        .map(|row| row.type_id.as_str())
        .collect::<BTreeSet<_>>();
    rows.len() == types.len()
        && identities.len() == types.len()
        && rows.iter().all(|row| {
            types.contains(&row.type_id) && summary_valid(&row.scale) && row.scale.mean > 0.0
        })
}

fn correlations_valid(rows: &[CrossTypeCorrelation], types: &[String]) -> bool {
    let expected = type_pairs(types);
    rows.len() == expected.len()
        && rows.iter().zip(expected).all(|(row, (left, right))| {
            row.type_a == left
                && row.type_b == right
                && summary_valid(&row.correlation)
                && (-1.0..=1.0).contains(&row.correlation.mean)
                && (-1.0..=1.0).contains(&row.correlation.interval_lower)
                && (-1.0..=1.0).contains(&row.correlation.interval_upper)
        })
}

fn validate_correlation_matrix(matrix: &[f64], dimension: usize) -> Result<(), BayesError> {
    if !(2..=8).contains(&dimension) || matrix.len() != dimension * dimension {
        return Err(BayesError::WorkerContract(
            "correlation matrix dimensions differ".into(),
        ));
    }
    let mut cholesky = vec![0.0; matrix.len()];
    for row in 0..dimension {
        for column in 0..=row {
            let value = matrix[row * dimension + column];
            if !value.is_finite()
                || (matrix[column * dimension + row] - value).abs() > 1e-10
                || (row == column && (value - 1.0).abs() > 1e-10)
            {
                return Err(BayesError::WorkerContract(
                    "correlation matrix is not finite symmetric unit diagonal".into(),
                ));
            }
            let prior = (0..column)
                .map(|index| {
                    cholesky[row * dimension + index] * cholesky[column * dimension + index]
                })
                .sum::<f64>();
            if row == column {
                let diagonal = value - prior;
                if diagonal <= 1e-12 {
                    return Err(BayesError::WorkerContract(
                        "correlation matrix is not positive definite".into(),
                    ));
                }
                cholesky[row * dimension + column] = diagonal.sqrt();
            } else {
                cholesky[row * dimension + column] =
                    (value - prior) / cholesky[column * dimension + column];
            }
        }
    }
    Ok(())
}
