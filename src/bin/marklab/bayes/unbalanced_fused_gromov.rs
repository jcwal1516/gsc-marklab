use marklab_transport::{
    FgwPlanEntry, UnbalancedFgwFit, UnbalancedFgwObjective, UnbalancedFusedGromovWassersteinSpec,
    UnbalancedFusedGromovWassersteinWorkerRequest, UnbalancedFusedGromovWassersteinWorkerResult,
};
use serde::Serialize;

use super::cli_schema::UnbalancedFgwArgs;
use super::worker_identity;
use super::{embedding_spatial, fused_gromov::Input, CliError, Prepared};

const WORKER: &str = "marklab_pot_unbalanced_fgw_worker.py";

pub(super) fn run(args: UnbalancedFgwArgs) -> Result<(), CliError> {
    let UnbalancedFgwArgs {
        input,
        linear_weight,
        marginal_relaxation,
        epsilon,
        feature_scale,
        structure_scale,
        tolerance,
        maximum_iterations,
        inner_tolerance,
        maximum_inner_iterations,
        timeout_seconds,
        out,
    } = args;
    let input_bytes = embedding_spatial::read(&input)?;
    let input: Input = serde_json::from_slice(&input_bytes)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = UnbalancedFusedGromovWassersteinWorkerRequest::new(
        UnbalancedFusedGromovWassersteinSpec {
            source: input.source,
            target: input.target,
            source_structure_row_major: input.source_structure_row_major,
            target_structure_row_major: input.target_structure_row_major,
            linear_weight,
            marginal_relaxation,
            epsilon,
            feature_scale,
            structure_scale,
            tolerance,
            inner_tolerance,
            maximum_iterations,
            maximum_inner_iterations,
            timeout_seconds,
        },
        identity.environment_lock_sha256,
        identity.worker_sha256,
    )?;
    Prepared::new(request, (), timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        UnbalancedFusedGromovWassersteinWorkerResult::validate,
        |result, _, ()| {
            let best = result.best().clone();
            Output {
                format: "marklab.unbalanced_fused_gromov_wasserstein",
                version: 1,
                input_sha256: marklab_bayes::sha256_hex(&input_bytes),
                objective: "pot_fused_unbalanced_gromov_wasserstein_lower_bound_kl_marginals",
                solver: if epsilon == 0.0 {
                    "kl_majorization_minimization"
                } else {
                    "log_domain_sinkhorn"
                },
                backend: result.backend,
                request_sha256: result.request_sha256,
                fit_state: result.fit_state,
                linear_weight,
                marginal_relaxation,
                epsilon,
                feature_scale,
                structure_scale,
                tolerance,
                maximum_iterations,
                inner_tolerance,
                maximum_inner_iterations,
                best_initialization: result.best_initialization,
                best_plan: best.plan,
                source_marginals: best.source_marginals,
                target_marginals: best.target_marginals,
                transported_mass: best.transported_mass,
                source_marginal_minus_mass: best.source_marginal_minus_mass,
                target_marginal_minus_mass: best.target_marginal_minus_mass,
                coupling_difference_maximum: best.coupling_difference_maximum,
                best_objective: best.objective,
                objective_spread_across_starts: result.objective_spread,
                initialization_sensitivity: result.initialization_sensitivity,
                claim_status: "ensemble_descriptive_alignment_not_correspondence",
            }
        },
    )
}

#[derive(Serialize)]
struct Output {
    format: &'static str,
    version: u32,
    input_sha256: String,
    objective: &'static str,
    solver: &'static str,
    backend: marklab_bayes::WorkerBackend,
    request_sha256: String,
    fit_state: marklab_bayes::FitState,
    linear_weight: f64,
    marginal_relaxation: f64,
    epsilon: f64,
    feature_scale: f64,
    structure_scale: f64,
    tolerance: f64,
    maximum_iterations: u32,
    inner_tolerance: f64,
    maximum_inner_iterations: u32,
    best_initialization: String,
    best_plan: Vec<FgwPlanEntry>,
    source_marginals: Vec<f64>,
    target_marginals: Vec<f64>,
    transported_mass: f64,
    source_marginal_minus_mass: Vec<f64>,
    target_marginal_minus_mass: Vec<f64>,
    coupling_difference_maximum: f64,
    best_objective: UnbalancedFgwObjective,
    objective_spread_across_starts: f64,
    initialization_sensitivity: Vec<UnbalancedFgwFit>,
    claim_status: &'static str,
}
