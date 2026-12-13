use serde::{Deserialize, Serialize};

use crate::sbc::{
    nuts_sampler_row, scalar_sbc_diagnostics, source_sbc_request, source_sbc_result, NumpyroSbc,
    SbcReplicateRow,
};
use crate::{StudentTHierarchyModelIr, StudentTHierarchyWorkerRequest};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "Student-t",
    request_format: "marklab.numpyro_student_t_hierarchy_sbc_worker_request",
    result_format: "marklab.numpyro_student_t_hierarchy_sbc_worker_result",
    maximum_simulated: 10_000_000,
    work_overflow: "Student-t SBC work overflow",
    iterations_overflow: "Student-t SBC iterations overflow",
    over_limit: "Student-t SBC exceeds observation or iteration limits",
};

source_sbc_request! {
    spec: SBC,
    request: NumpyroStudentTSbcWorkerRequest,
    source: StudentTHierarchyWorkerRequest,
    resources: StudentTSbcResourceLimits,
    maximum_simulated_observations: |source| Ok(source.observation_count() as u64),
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StudentTSbcReplicate {
    pub replicate: u32,
    pub true_global_mean: f64,
    pub true_between_patient_sd: f64,
    pub true_observation_sd: f64,
    pub true_degrees_of_freedom: f64,
    pub global_mean_rank: u32,
    pub between_patient_sd_rank: u32,
    pub observation_sd_rank: u32,
    pub degrees_of_freedom_rank: u32,
    pub global_mean_covered: bool,
    pub between_patient_sd_covered: bool,
    pub observation_sd_covered: bool,
    pub degrees_of_freedom_covered: bool,
    pub r_hat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
    pub minimum_ebfmi: f64,
    pub divergences: u64,
    pub max_tree_depth_hits: u64,
}

impl SbcReplicateRow for StudentTSbcReplicate {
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
            (self.observation_sd_rank, self.observation_sd_covered),
            (
                self.degrees_of_freedom_rank,
                self.degrees_of_freedom_covered,
            ),
        ]
    }

    fn truths_valid(&self) -> bool {
        [
            self.true_global_mean,
            self.true_between_patient_sd,
            self.true_observation_sd,
            self.true_degrees_of_freedom,
        ]
        .iter()
        .all(|value| value.is_finite())
            && self.true_between_patient_sd > 0.0
            && self.true_observation_sd > 0.0
            && self.true_degrees_of_freedom > 2.0
    }

    nuts_sampler_row!();
}

scalar_sbc_diagnostics! {
    spec: SBC,
    request: NumpyroStudentTSbcWorkerRequest,
    reply: NumpyroStudentTSbcWorkerResult,
    diagnostics: StudentTSbcDiagnostics {
        global_mean,
        between_patient_sd,
        observation_sd,
        degrees_of_freedom,
    }
}

source_sbc_result! {
    request: NumpyroStudentTSbcWorkerRequest,
    reply: NumpyroStudentTSbcWorkerResult,
    result: StudentTSbcResult,
    format: "marklab.bayesian_student_t_hierarchy_sbc",
    model: StudentTHierarchyModelIr,
    resources: StudentTSbcResourceLimits,
    replicate: StudentTSbcReplicate,
    diagnostics: StudentTSbcDiagnostics,
}
