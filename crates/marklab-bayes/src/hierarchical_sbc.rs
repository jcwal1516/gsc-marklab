use serde::{Deserialize, Serialize};

use crate::backend_versions::JAX_VERSION;
use crate::hierarchical::{
    GaussianHierarchyModelIr, GaussianHierarchySpec, HierarchicalPatientData,
};
use crate::model::numpyro_contract;
use crate::sbc::{
    numpyro_sbc_reply, sbc_calibration, sbc_claim_status, scalar_sbc_diagnostics, NumpyroSbc,
    SbcDiagnosticSet, SbcReplicateRow, SbcSamplerRow, MAXIMUM_SBC_ITERATIONS,
};
use crate::validation::all_finite as finite;
use crate::{
    BackendContract, BayesError, ClaimStatus, DiagnosticPolicy, FitState,
    GaussianHierarchyWorkerRequest, NutsSamplingSpec, SbcControls, SbcFailure, WorkerBackend,
};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "hierarchical",
    request_format: "marklab.numpyro_hierarchical_sbc_worker_request",
    result_format: "marklab.numpyro_hierarchical_sbc_worker_result",
};
const MAXIMUM_SIMULATED_OBSERVATIONS: u64 = 100_000;

#[derive(Clone, Debug, Serialize)]
pub struct HierarchicalSbcCalibrationPolicy {
    pub replicates: u32,
    pub patient_count: u32,
    pub observations_per_patient: u32,
    pub rank_bins: u32,
    pub interval_probability: f64,
    pub minimum_rank_uniformity_p_value: f64,
    pub minimum_coverage: f64,
    pub maximum_coverage: f64,
}

sbc_calibration!(HierarchicalSbcCalibrationPolicy);

#[derive(Clone, Debug, Serialize)]
pub struct HierarchicalSbcResourceLimits {
    pub maximum_replicates: u32,
    pub maximum_simulated_observations: u64,
    pub maximum_total_iterations: u64,
    pub maximum_output_bytes: u64,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct NumpyroHierarchySbcWorkerRequest {
    pub format: &'static str,
    pub version: u32,
    pub backend: BackendContract,
    pub jax_version: &'static str,
    pub model: GaussianHierarchyModelIr,
    pub sampling: NutsSamplingSpec,
    pub calibration: HierarchicalSbcCalibrationPolicy,
    pub diagnostic_policy: DiagnosticPolicy,
    pub resources: HierarchicalSbcResourceLimits,
}

impl NumpyroHierarchySbcWorkerRequest {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        global_prior_mean: f64,
        global_prior_sd: f64,
        between_patient_sd_prior: f64,
        known_sigma: f64,
        patient_count: u32,
        observations_per_patient: u32,
        controls: SbcControls,
        sampling: NutsSamplingSpec,
        environment_lock_sha256: String,
        worker_sha256: String,
        timeout_seconds: u64,
    ) -> Result<Self, BayesError> {
        if !(3..=32).contains(&patient_count) || !(2..=32).contains(&observations_per_patient) {
            return Err(BayesError::InvalidSpec(
                "hierarchical SBC patient or observation count is invalid".into(),
            ));
        }
        let patients = (0..patient_count)
            .map(|index| HierarchicalPatientData {
                patient_id: format!("sbc-patient-{index:03}"),
                observations: vec![0.0; observations_per_patient as usize],
            })
            .collect();
        let template = GaussianHierarchyWorkerRequest::new(
            GaussianHierarchySpec {
                global_prior_mean,
                global_prior_sd,
                between_patient_sd_prior,
                known_sigma,
                patients,
            },
            sampling.clone(),
            environment_lock_sha256.clone(),
            worker_sha256.clone(),
            timeout_seconds,
        )?;
        SBC.check_request(
            controls,
            &sampling,
            &environment_lock_sha256,
            &worker_sha256,
            timeout_seconds,
            u64::from(patient_count) * u64::from(observations_per_patient),
            MAXIMUM_SIMULATED_OBSERVATIONS,
        )?;
        Ok(Self {
            format: SBC.request_format,
            version: 1,
            backend: numpyro_contract(environment_lock_sha256, worker_sha256),
            jax_version: JAX_VERSION,
            model: template.model,
            sampling,
            calibration: HierarchicalSbcCalibrationPolicy {
                replicates: controls.replicates,
                patient_count,
                observations_per_patient,
                rank_bins: 10,
                interval_probability: 0.9,
                minimum_rank_uniformity_p_value: controls.minimum_rank_uniformity_p_value,
                minimum_coverage: controls.minimum_coverage,
                maximum_coverage: controls.maximum_coverage,
            },
            diagnostic_policy: template.diagnostic_policy,
            resources: HierarchicalSbcResourceLimits {
                maximum_replicates: 100,
                maximum_simulated_observations: MAXIMUM_SIMULATED_OBSERVATIONS,
                maximum_total_iterations: MAXIMUM_SBC_ITERATIONS,
                maximum_output_bytes: 2 * 1_048_576,
                timeout_seconds,
            },
        })
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HierarchicalSbcReplicate {
    pub replicate: u32,
    pub true_global_mean: f64,
    pub true_between_patient_sd: f64,
    pub global_mean_rank: u32,
    pub between_patient_sd_rank: u32,
    pub global_mean_covered: bool,
    pub between_patient_sd_covered: bool,
    pub r_hat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
    pub divergences: u64,
    pub max_tree_depth_hits: u64,
}

impl SbcReplicateRow for HierarchicalSbcReplicate {
    fn replicate(&self) -> u32 {
        self.replicate
    }
    fn ranks(&self) -> Vec<(u32, bool)> {
        vec![
            (self.global_mean_rank, self.global_mean_covered),
            (
                self.between_patient_sd_rank,
                self.between_patient_sd_covered,
            ),
        ]
    }
    fn truths_valid(&self) -> bool {
        finite(&[self.true_global_mean, self.true_between_patient_sd])
            && self.true_between_patient_sd > 0.0
    }
    fn sampler(&self) -> SbcSamplerRow {
        SbcSamplerRow {
            r_hat: self.r_hat,
            ess_bulk: self.ess_bulk,
            ess_tail: self.ess_tail,
            minimum_ebfmi: None,
            divergences: self.divergences,
            max_tree_depth_hits: self.max_tree_depth_hits,
        }
    }
}

scalar_sbc_diagnostics! {
    HierarchicalSbcDiagnostics { global_mean, between_patient_sd, }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumpyroHierarchySbcWorkerResult {
    format: String,
    version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub request_sha256: String,
    pub fit_state: FitState,
    pub replicates: Vec<HierarchicalSbcReplicate>,
    pub failures: Vec<SbcFailure>,
    pub diagnostics: HierarchicalSbcDiagnostics,
}

impl NumpyroHierarchySbcWorkerResult {
    pub fn validate(
        &self,
        request: &NumpyroHierarchySbcWorkerRequest,
        request_sha256: &str,
    ) -> Result<(), BayesError> {
        let reply = numpyro_sbc_reply!(self);
        SBC.check_identity(
            &reply,
            &request.backend,
            request_sha256,
            request.calibration.replicates,
        )?;
        SBC.check_rows(
            &reply,
            &self.diagnostics.summaries(),
            &request.calibration,
            &request.sampling,
            &request.diagnostic_policy,
        )
    }

    pub fn into_result(self, request: NumpyroHierarchySbcWorkerRequest) -> HierarchicalSbcResult {
        HierarchicalSbcResult {
            format: "marklab.bayesian_hierarchical_sbc",
            version: 1,
            backend: self.backend,
            jax_version: self.jax_version,
            model: request.model,
            sampling: request.sampling,
            calibration: request.calibration,
            resources: request.resources,
            fit_state: self.fit_state,
            replicates: self.replicates,
            failures: self.failures,
            diagnostics: self.diagnostics,
            claim_status: sbc_claim_status(self.fit_state),
            request_sha256: self.request_sha256,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct HierarchicalSbcResult {
    pub format: &'static str,
    pub version: u32,
    pub backend: WorkerBackend,
    pub jax_version: String,
    pub model: GaussianHierarchyModelIr,
    pub sampling: NutsSamplingSpec,
    pub calibration: HierarchicalSbcCalibrationPolicy,
    pub resources: HierarchicalSbcResourceLimits,
    pub fit_state: FitState,
    pub replicates: Vec<HierarchicalSbcReplicate>,
    pub failures: Vec<SbcFailure>,
    pub diagnostics: HierarchicalSbcDiagnostics,
    pub claim_status: ClaimStatus,
    pub request_sha256: String,
}
