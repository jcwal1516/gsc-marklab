use marklab_bayes::{Bym2FitSpec, Bym2FitWorkerRequest, Bym2FitWorkerResult, Bym2InputIdentity};

use super::cli_schema::Bym2FitArgs;
use super::worker_identity;
use super::{bym, CliError, Prepared};

const WORKER: &str = "marklab_pymc_bym2_worker.py";

pub(super) fn run(args: Bym2FitArgs) -> Result<(), CliError> {
    let Bym2FitArgs {
        regions: region_path,
        edges: edge_path,
        data: data_path,
        intercept_prior_mean,
        intercept_prior_sd,
        coefficient_prior_sd,
        total_sd_prior,
        phi_alpha,
        phi_beta,
        timeout_seconds,
        out,
        nuts,
    } = args;
    let sampling = nuts.spec();
    let input = bym::read_input(&region_path, &edge_path, &data_path)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let data_sha256 = input.data_digest()?;
    let plan = input.plan;
    let data = input.data;
    let weights = data.weights;
    let (counts, expected) = data.response;
    let request = Bym2FitWorkerRequest::new(
        Bym2FitSpec {
            region_ids: weights.region_ids,
            weights_digest_sha256: weights.digest_sha256,
            scaled_icar_transform: plan.scaled_transform,
            rank_deficiency: plan.rank_deficiency,
            components: plan.components,
            original_typical_marginal_variance: plan.typical_marginal_variance,
            scaled_typical_marginal_variance: plan.scaled_typical_marginal_variance,
            counts,
            expected,
            design: data.design,
            predictor_names: data.predictor_names,
            intercept_prior_mean,
            intercept_prior_sd,
            coefficient_prior_sd,
            total_sd_prior,
            phi_alpha,
            phi_beta,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let identity = Bym2InputIdentity {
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
        Bym2FitWorkerResult::validate,
        Bym2FitWorkerResult::into_fit,
    )
}
