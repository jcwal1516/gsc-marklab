use serde::Serialize;

use crate::sbc::{
    sbc_calibration, scalar_sbc_diagnostics, scalar_sbc_replicate, source_sbc_request,
    source_sbc_result, NumpyroSbc,
};
use crate::{GriddedLgcpFitModelIr, GriddedLgcpFitWorkerRequest};

const SBC: NumpyroSbc = NumpyroSbc {
    label: "gridded LGCP",
    request_format: "marklab.numpyro_gridded_lgcp_sbc_worker_request",
    result_format: "marklab.numpyro_gridded_lgcp_sbc_worker_result",
};

#[derive(Clone, Debug, Serialize)]
pub struct GriddedLgcpSbcCalibrationPolicy {
    pub replicates: u32,
    pub rank_bins: u32,
    pub interval_probability: f64,
    pub latent_cell_index: u32,
    pub minimum_rank_uniformity_p_value: f64,
    pub minimum_coverage: f64,
    pub maximum_coverage: f64,
}

sbc_calibration!(GriddedLgcpSbcCalibrationPolicy {
    latent_cell_index: 0
});

source_sbc_request! {
    spec: SBC,
    request: NumpyroGriddedLgcpSbcWorkerRequest,
    source: GriddedLgcpFitWorkerRequest,
    calibration: GriddedLgcpSbcCalibrationPolicy,
    resources: GriddedLgcpSbcResourceLimits,
    maximum_simulated_cells: 3_600, |source| source.cells.len() as u64,
}

scalar_sbc_replicate! {
    GriddedLgcpSbcReplicate {
        true_intercept, intercept_rank, intercept_covered;
        true_coefficient, coefficient_rank, coefficient_covered;
        true_latent_cell, latent_cell_rank, latent_cell_covered;
    }
}

scalar_sbc_diagnostics! {
    spec: SBC,
    request: NumpyroGriddedLgcpSbcWorkerRequest,
    reply: NumpyroGriddedLgcpSbcWorkerResult,
    diagnostics: GriddedLgcpSbcDiagnostics {
        intercept,
        coefficient,
        latent_cell,
    }
}

source_sbc_result! {
    request: NumpyroGriddedLgcpSbcWorkerRequest,
    reply: NumpyroGriddedLgcpSbcWorkerResult,
    result: GriddedLgcpSbcResult,
    format: "marklab.bayesian_gridded_lgcp_sbc",
    source: { model: GriddedLgcpFitModelIr, covariance_sha256: String },
    calibration: GriddedLgcpSbcCalibrationPolicy,
    resources: GriddedLgcpSbcResourceLimits,
    replicate: GriddedLgcpSbcReplicate,
    diagnostics: GriddedLgcpSbcDiagnostics,
}
