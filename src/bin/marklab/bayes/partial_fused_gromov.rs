use marklab_transport::{
    FgwPlanEntry, PartialFusedGromovWassersteinSpec, PartialFusedGromovWassersteinWorkerRequest,
    PartialFusedGromovWassersteinWorkerResult,
};
use serde::Serialize;

use super::cli_schema::PartialFgwArgs;
use super::worker_identity;
use super::{embedding_spatial, fused_gromov::Input, CliError, Prepared};

pub(super) fn run(args: PartialFgwArgs) -> Result<(), CliError> {
    let PartialFgwArgs {
        input,
        transported_mass,
        alpha,
        epsilon,
        feature_scale,
        structure_scale,
        tolerance,
        maximum_iterations,
        timeout_seconds,
        out,
    } = args;
    let input_bytes = embedding_spatial::read(&input)?;
    let input: Input = serde_json::from_slice(&input_bytes)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let worker_name = "marklab_pot_partial_fgw_worker.py";
    let identity = worker_identity(repository, worker_name)?;
    let request = PartialFusedGromovWassersteinWorkerRequest::new(
        PartialFusedGromovWassersteinSpec {
            source: input.source,
            target: input.target,
            source_structure_row_major: input.source_structure_row_major,
            target_structure_row_major: input.target_structure_row_major,
            transported_mass,
            alpha,
            epsilon,
            feature_scale,
            structure_scale,
            tolerance,
            maximum_iterations,
            timeout_seconds,
        },
        identity.environment_lock_sha256,
        identity.worker_sha256,
    )?;
    Prepared::new(request, (), timeout_seconds)?.publish_fit(
        repository,
        worker_name,
        &out,
        PartialFusedGromovWassersteinWorkerResult::validate,
        |result, _, ()| Output {
            format: "marklab.partial_fused_gromov_wasserstein",
            version: 1,
            input_sha256: marklab_bayes::sha256_hex(&input_bytes),
            backend: result.backend,
            request_sha256: result.request_sha256,
            fit_state: result.fit_state,
            transported_mass_control: transported_mass,
            alpha,
            feature_weight: alpha,
            structure_weight: 1.0 - alpha,
            epsilon,
            feature_scale,
            structure_scale,
            tolerance,
            maximum_iterations,
            best_initialization: result.best_initialization,
            best_plan: result.best_plan,
            source_marginals: result.source_marginals,
            target_marginals: result.target_marginals,
            transported_mass: result.transported_mass,
            unmatched_source_mass: result.unmatched_source_mass,
            unmatched_target_mass: result.unmatched_target_mass,
            initialization_sensitivity: result.initialization_sensitivity,
            parameter_sensitivity: result.parameter_sensitivity,
            unbalanced_fgw_status: "available_as_bayes_unbalanced_fused_gromov_wasserstein",
            claim_status: "ensemble_descriptive_alignment_not_correspondence",
        },
    )
}

#[derive(Serialize)]
struct Output {
    format: &'static str,
    version: u32,
    input_sha256: String,
    backend: marklab_bayes::WorkerBackend,
    request_sha256: String,
    fit_state: marklab_bayes::FitState,
    transported_mass_control: f64,
    alpha: f64,
    feature_weight: f64,
    structure_weight: f64,
    epsilon: f64,
    feature_scale: f64,
    structure_scale: f64,
    tolerance: f64,
    maximum_iterations: u32,
    best_initialization: String,
    best_plan: Vec<FgwPlanEntry>,
    source_marginals: Vec<f64>,
    target_marginals: Vec<f64>,
    transported_mass: f64,
    unmatched_source_mass: Vec<f64>,
    unmatched_target_mass: Vec<f64>,
    initialization_sensitivity: Vec<marklab_transport::PartialFgwFit>,
    parameter_sensitivity: Vec<marklab_transport::PartialFgwFit>,
    unbalanced_fgw_status: &'static str,
    claim_status: &'static str,
}
