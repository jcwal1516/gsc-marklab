use crate::sbc::{
    scalar_sbc_diagnostics, scalar_sbc_replicate, source_sbc_request, source_sbc_result, NumpyroSbc,
};
use crate::{SbcCalibrationPolicy, StudentTHierarchyModelIr, StudentTHierarchyWorkerRequest};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "Student-t",
    request_format: "marklab.numpyro_student_t_hierarchy_sbc_worker_request",
    result_format: "marklab.numpyro_student_t_hierarchy_sbc_worker_result",
};

source_sbc_request! {
    spec: SBC,
    request: NumpyroStudentTSbcWorkerRequest,
    source: StudentTHierarchyWorkerRequest,
    calibration: SbcCalibrationPolicy,
    resources: StudentTSbcResourceLimits,
    maximum_simulated_observations: 10_000_000, |source| source.observation_count() as u64,
}

scalar_sbc_replicate! {
    StudentTSbcReplicate {
        true_global_mean, global_mean_rank, global_mean_covered;
        true_between_patient_sd, between_patient_sd_rank, between_patient_sd_covered;
        true_observation_sd, observation_sd_rank, observation_sd_covered;
        true_degrees_of_freedom, degrees_of_freedom_rank, degrees_of_freedom_covered;
    }
    valid: |row| row.true_between_patient_sd > 0.0 && row.true_observation_sd > 0.0 && row.true_degrees_of_freedom > 2.0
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
    source: { model: StudentTHierarchyModelIr },
    calibration: SbcCalibrationPolicy,
    resources: StudentTSbcResourceLimits,
    replicate: StudentTSbcReplicate,
    diagnostics: StudentTSbcDiagnostics,
}
