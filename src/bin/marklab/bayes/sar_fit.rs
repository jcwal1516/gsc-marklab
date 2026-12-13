use marklab_bayes::{
    json_sha256, SarFitInputIdentity, SarFitSpec, SarFitWorkerRequest, SarFitWorkerResult,
};

use super::cli_schema::SarFitArgs;
use super::worker_identity;
use super::{sar, CliError, Prepared};

const WORKER: &str = "marklab_pymc_sar_worker.py";

pub(super) fn run(args: SarFitArgs) -> Result<(), CliError> {
    let SarFitArgs {
        regions: region_path,
        edges: edge_path,
        data: data_path,
        model,
        interpretation,
        intercept_prior_mean,
        intercept_prior_sd,
        coefficient_prior_sd,
        rho_bound,
        sigma_prior_sd,
        timeout_seconds,
        out,
        nuts,
    } = args;
    let sampling = nuts.spec();
    let _interpretation = match interpretation {
        sar::CliSarInterpretation::Descriptive => "descriptive",
    };
    let input = sar::read_input(&region_path, &edge_path, &data_path)?;
    let dimension = input.weights.region_ids.len();
    let mut dense_weights = vec![0.0; dimension * dimension];
    for edge in &input.weights.weights {
        dense_weights[edge.source_index * dimension + edge.target_index] = edge.weight;
    }
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let data_sha256 = json_sha256(&serde_json::json!({
        "region_ids": input.weights.region_ids,
        "response": input.response,
        "design": input.design,
        "predictor_names": input.predictor_names,
    }))?;
    let request = SarFitWorkerRequest::new(
        SarFitSpec {
            model_type: model.into(),
            region_ids: input.weights.region_ids,
            weights: dense_weights,
            weights_digest_sha256: input.weights.digest_sha256,
            response: input.response,
            design: input.design,
            predictor_names: input.predictor_names,
            intercept_prior_mean,
            intercept_prior_sd,
            coefficient_prior_sd,
            rho_bound,
            sigma_prior_sd,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let identity = SarFitInputIdentity {
        regions_path: region_path.display().to_string(),
        edges_path: edge_path.display().to_string(),
        data_path: data_path.display().to_string(),
        weights_digest_sha256: request.weights_digest_sha256.clone(),
        data_sha256,
    };
    Prepared::new(request, identity, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        SarFitWorkerResult::validate,
        SarFitWorkerResult::into_fit,
    )
}
