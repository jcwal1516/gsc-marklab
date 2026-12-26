pub use marklab_core::backend::{
    is_worker_timeout, json_sha256, sha256_hex, BackendContract, MAXIMUM_WORKER_TIMEOUT_SECONDS,
};
use serde::{Deserialize, Serialize};

use crate::validation::is_sha256;
use crate::BayesError;
use marklab_core::backend::BackendCapability;
use marklab_core::backend::ModelMaturity;

pub const WORKER_REQUEST_FORMAT: &str = "marklab.pymc_worker_request";
pub const WORKER_REQUEST_VERSION: u32 = 1;
pub const MODEL_FORMAT: &str = "marklab.bayesian_model_ir";
pub const MODEL_VERSION: u32 = 1;

pub(crate) fn pymc_contract(
    environment_lock_sha256: String,
    worker_sha256: String,
) -> BackendContract {
    BackendContract::new(
        "pymc",
        crate::backend_versions::PYMC_VERSION,
        environment_lock_sha256,
        worker_sha256,
    )
}

pub(crate) fn numpyro_contract(
    environment_lock_sha256: String,
    worker_sha256: String,
) -> BackendContract {
    BackendContract::new(
        "numpyro",
        crate::backend_versions::NUMPYRO_VERSION,
        environment_lock_sha256,
        worker_sha256,
    )
}

pub(crate) fn numpyro_refit(
    invalid: &str,
    environment_lock_sha256: String,
    worker_sha256: String,
    source_request: &impl Serialize,
) -> Result<(BackendContract, String), BayesError> {
    if !is_sha256(&environment_lock_sha256) || !is_sha256(&worker_sha256) {
        return Err(BayesError::InvalidSpec(invalid.into()));
    }
    let source_request_sha256 = json_sha256(source_request)?;
    Ok((
        numpyro_contract(environment_lock_sha256, worker_sha256),
        source_request_sha256,
    ))
}

/// Gaussian observations with one unknown mean and a known observation SD.
///
/// The likelihood is `y_i ~ Normal(mu, known_sigma)` independently, with
/// `mu ~ Normal(prior_mean, prior_sd)`. Both scale arguments are standard
/// deviations, not variances. The PyMC worker samples `mu` directly; the same
/// specification also defines the conjugate reference posterior.
#[derive(Clone, Debug, Serialize)]
pub struct NormalMeanSpec {
    pub prior_mean: f64,
    pub prior_sd: f64,
    pub known_sigma: f64,
    pub observations: Vec<f64>,
}

impl NormalMeanSpec {
    pub fn validate(&self) -> Result<(), BayesError> {
        if self.observations.is_empty() {
            return Err(BayesError::InvalidSpec(
                "at least one observation is required".into(),
            ));
        }
        if self.observations.len() > 100_000 {
            return Err(BayesError::InvalidSpec(
                "observation count exceeds 100000".into(),
            ));
        }
        if !self.prior_mean.is_finite() {
            return Err(BayesError::InvalidSpec("prior mean must be finite".into()));
        }
        if !self.prior_sd.is_finite() || self.prior_sd <= 0.0 {
            return Err(BayesError::InvalidSpec(
                "prior standard deviation must be finite and positive".into(),
            ));
        }
        if !self.known_sigma.is_finite() || self.known_sigma <= 0.0 {
            return Err(BayesError::InvalidSpec(
                "known observation standard deviation must be finite and positive".into(),
            ));
        }
        if self.observations.iter().any(|value| !value.is_finite()) {
            return Err(BayesError::InvalidSpec(
                "observations must all be finite".into(),
            ));
        }
        Ok(())
    }

    pub fn model_ir(&self) -> NormalMeanModelIr {
        NormalMeanModelIr {
            format: MODEL_FORMAT,
            version: MODEL_VERSION,
            family: "normal_mean_known_sigma",
            parameter: ParameterIr {
                name: "mu",
                support: "real",
                interpretation: "population_mean",
            },
            prior: NormalPriorIr {
                family: "normal",
                mean: self.prior_mean,
                sd: self.prior_sd,
                rationale: "user_supplied",
            },
            likelihood: NormalLikelihoodIr {
                family: "normal_known_sigma",
                known_sigma: self.known_sigma,
            },
            observation_unit: "scalar_observation",
            generated_quantities: ["posterior_predictive_observation_mean"],
            backend_capability: BackendCapability::Nuts,
            maturity: ModelMaturity::Experimental,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct NormalMeanModelIr {
    pub format: &'static str,
    pub version: u32,
    pub family: &'static str,
    pub parameter: ParameterIr,
    pub prior: NormalPriorIr,
    pub likelihood: NormalLikelihoodIr,
    pub observation_unit: &'static str,
    pub generated_quantities: [&'static str; 1],
    pub backend_capability: BackendCapability,
    pub maturity: ModelMaturity,
}

#[derive(Clone, Debug, Serialize)]
pub struct ParameterIr {
    pub name: &'static str,
    pub support: &'static str,
    pub interpretation: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct NormalPriorIr {
    pub family: &'static str,
    pub mean: f64,
    pub sd: f64,
    pub rationale: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct NormalLikelihoodIr {
    pub family: &'static str,
    pub known_sigma: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NutsSamplingSpec {
    pub chains: u32,
    pub tune_per_chain: u32,
    pub draws_per_chain: u32,
    pub target_accept: f64,
    pub seed: u64,
}

impl NutsSamplingSpec {
    pub fn validate(&self) -> Result<(), BayesError> {
        if !(2..=8).contains(&self.chains) {
            return Err(BayesError::InvalidSpec(
                "NUTS requires between 2 and 8 chains".into(),
            ));
        }
        if !(100..=100_000).contains(&self.tune_per_chain) {
            return Err(BayesError::InvalidSpec(
                "tune iterations per chain must be between 100 and 100000".into(),
            ));
        }
        if !(100..=100_000).contains(&self.draws_per_chain) {
            return Err(BayesError::InvalidSpec(
                "posterior draws per chain must be between 100 and 100000".into(),
            ));
        }
        if !self.target_accept.is_finite() || self.target_accept < 0.5 || self.target_accept >= 1.0
        {
            return Err(BayesError::InvalidSpec(
                "target acceptance must be finite and in [0.5, 1)".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn total_iterations(&self) -> u64 {
        u64::from(self.chains) * (u64::from(self.tune_per_chain) + u64::from(self.draws_per_chain))
    }

    pub(crate) fn completed_draws(&self) -> u64 {
        u64::from(self.chains) * u64::from(self.draws_per_chain)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkerResourceLimits {
    pub maximum_observations: u32,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: u64,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct DiagnosticPolicy {
    pub prior_predictive_draws: u32,
    pub maximum_r_hat: f64,
    pub minimum_bulk_ess: f64,
    pub minimum_tail_ess: f64,
    pub minimum_ebfmi: f64,
    pub maximum_divergences: u64,
    pub maximum_tree_depth_hits: u64,
    pub maximum_tree_depth: u32,
}

impl Default for DiagnosticPolicy {
    fn default() -> Self {
        Self {
            prior_predictive_draws: 500,
            maximum_r_hat: 1.01,
            minimum_bulk_ess: 400.0,
            minimum_tail_ess: 400.0,
            minimum_ebfmi: 0.3,
            maximum_divergences: 0,
            maximum_tree_depth_hits: 0,
            maximum_tree_depth: 10,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct NormalMeanWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub model: NormalMeanModelIr,
    pub observations: Vec<f64>,
    pub sampling: NutsSamplingSpec,
    pub resources: WorkerResourceLimits,
    pub diagnostic_policy: DiagnosticPolicy,
}

impl NormalMeanWorkerRequest {
    pub fn new(
        spec: &NormalMeanSpec,
        sampling: NutsSamplingSpec,
        environment_lock_sha256: String,
        worker_sha256: String,
        timeout_seconds: u64,
    ) -> Result<Self, BayesError> {
        spec.validate()?;
        sampling.validate()?;
        if !is_worker_timeout(timeout_seconds) {
            return Err(BayesError::InvalidSpec(
                "worker timeout must be between 1 and 3600 seconds".into(),
            ));
        }
        let total_iterations = u64::from(sampling.chains)
            .checked_mul(u64::from(
                sampling.tune_per_chain + sampling.draws_per_chain,
            ))
            .ok_or_else(|| BayesError::InvalidSpec("total NUTS iterations overflow".into()))?;
        let maximum_total_iterations = 800_000;
        if total_iterations > maximum_total_iterations {
            return Err(BayesError::InvalidSpec(format!(
                "requested {total_iterations} NUTS iterations exceed the {maximum_total_iterations} limit"
            )));
        }
        Ok(Self {
            format: WORKER_REQUEST_FORMAT,
            version: WORKER_REQUEST_VERSION,
            backend: pymc_contract(environment_lock_sha256, worker_sha256),
            model: spec.model_ir(),
            observations: spec.observations.clone(),
            sampling,
            resources: WorkerResourceLimits {
                maximum_observations: 100_000,
                maximum_total_iterations,
                maximum_output_bytes: 1_048_576,
                timeout_seconds,
            },
            diagnostic_policy: DiagnosticPolicy::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hierarchical::{
        python_json_bytes, GaussianHierarchySpec, GaussianHierarchyWorkerRequest,
        HierarchicalPatientData, PartialPoolingSummary, MAXIMUM_WORKER_RESULT_BYTES,
        RESULT_ENVELOPE_BYTES,
    };
    use crate::meta_analysis::{
        MetaAnalysisSpec, MetaAnalysisWorkerRequest, SiteEffectSummary, SiteEstimate,
    };
    use crate::student_t_hierarchy::{StudentTHierarchySpec, StudentTHierarchyWorkerRequest};
    use crate::validation::is_valid_identifier;

    #[test]
    fn normal_mean_spec_rejects_nonfinite_and_nonpositive_inputs() {
        let invalid = NormalMeanSpec {
            prior_mean: 0.0,
            prior_sd: 0.0,
            known_sigma: 1.0,
            observations: vec![1.0],
        };
        assert!(matches!(
            invalid.validate(),
            Err(BayesError::InvalidSpec(_))
        ));

        let invalid = NormalMeanSpec {
            prior_mean: 0.0,
            prior_sd: 1.0,
            known_sigma: 1.0,
            observations: vec![f64::NAN],
        };
        assert!(matches!(
            invalid.validate(),
            Err(BayesError::InvalidSpec(_))
        ));
    }

    #[test]
    fn normal_mean_ir_exposes_all_scientific_defaults() {
        let spec = NormalMeanSpec {
            prior_mean: 0.0,
            prior_sd: 1.0,
            known_sigma: 2.0,
            observations: vec![1.0, 2.0],
        };
        let value = serde_json::to_value(spec.model_ir()).expect("model IR");
        assert_eq!(value["family"], "normal_mean_known_sigma");
        assert_eq!(value["likelihood"]["known_sigma"], 2.0);
        assert_eq!(value["backend_capability"], "nuts");
        assert_eq!(value["maturity"], "experimental");
    }

    #[test]
    fn output_limits_cover_the_longest_rows_below_the_stdout_cap() {
        let identifier = format!("{}\"", "\u{e9}".repeat(127));
        assert!(is_valid_identifier(&identifier));
        assert!(!is_valid_identifier(&format!("{identifier}x")));
        let number = -f64::MIN_POSITIVE;
        let site = SiteEffectSummary {
            site_id: identifier.clone(),
            observed_effect: number,
            standard_error: number,
            covariate: number,
            posterior_mean: number,
            posterior_sd: number,
            interval_lower: number,
            interval_upper: number,
        };
        let sampling = NutsSamplingSpec {
            chains: 2,
            tune_per_chain: 500,
            draws_per_chain: 1000,
            target_accept: 0.95,
            seed: 17,
        };
        let digest = || "0".repeat(64);
        let sites = |count: usize| {
            (0..count)
                .map(|index| SiteEstimate {
                    site_id: format!("site-{index:05}"),
                    effect: 0.0,
                    standard_error: 1.0,
                    covariate: index as f64,
                })
                .collect::<Vec<_>>()
        };
        let meta = |count| {
            MetaAnalysisWorkerRequest::new(
                MetaAnalysisSpec {
                    covariate_name: "dose".into(),
                    new_site_covariate: 0.0,
                    global_prior_mean: 0.0,
                    global_prior_sd: 1.0,
                    covariate_prior_sd: 1.0,
                    heterogeneity_prior_sd: 1.0,
                    sites: sites(count),
                },
                sampling.clone(),
                digest(),
                digest(),
                60,
            )
        };
        assert!(meta(10_001).is_err());
        let meta = meta(10_000).unwrap().resources.maximum_output_bytes;
        assert!(meta < MAXIMUM_WORKER_RESULT_BYTES);
        assert!(meta >= RESULT_ENVELOPE_BYTES + 10_000 * (python_json_bytes(&site) + 1));

        // Observation counts of 2, IDs of 7 to 11 ASCII bytes, and the longest IDs.
        let shortest = |index: usize| format!("p{index}");
        let longest = |index: usize| format!("{index:05}{}", "\u{e9}".repeat(125));
        assert!(is_valid_identifier(&longest(0)));
        for (count, name, fits) in [
            (3, &shortest as &dyn Fn(usize) -> String, true),
            (44_000, &shortest, true),
            (45_000, &shortest, false),
            (14_000, &longest, true),
            (15_000, &longest, false),
        ] {
            let patients = (0..count)
                .map(|index| HierarchicalPatientData {
                    patient_id: name(index),
                    observations: vec![0.0, 1.0],
                })
                .collect::<Vec<_>>();
            let rows = patients
                .iter()
                .map(|patient| python_json_bytes(&PartialPoolingSummary::longest(patient)) + 1)
                .sum::<u64>();
            let gaussian = GaussianHierarchyWorkerRequest::new(
                GaussianHierarchySpec {
                    global_prior_mean: 0.0,
                    global_prior_sd: 1.0,
                    between_patient_sd_prior: 1.0,
                    known_sigma: 1.0,
                    patients: patients.clone(),
                },
                sampling.clone(),
                digest(),
                digest(),
                60,
            )
            .unwrap();
            let student_t = StudentTHierarchyWorkerRequest::new(
                StudentTHierarchySpec {
                    global_prior_mean: 0.0,
                    global_prior_sd: 1.0,
                    between_patient_sd_prior: 1.0,
                    observation_sd_prior: 1.0,
                    degrees_of_freedom_excess_rate: 0.1,
                    patients,
                },
                sampling.clone(),
                digest(),
                digest(),
                60,
            )
            .unwrap();
            for (check, limit) in [
                (gaussian.check_result_size(), gaussian.resources),
                (student_t.check_result_size(), student_t.resources),
            ] {
                let limit = limit.maximum_output_bytes;
                assert_eq!(check.is_ok(), fits, "{count} patients");
                assert!((15 << 20..=MAXIMUM_WORKER_RESULT_BYTES).contains(&limit));
                assert_eq!(limit >= RESULT_ENVELOPE_BYTES + rows, fits);
            }
        }
    }
}
