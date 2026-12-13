use marklab_bayes::{
    json_sha256, MetaAnalysisInputIdentity, MetaAnalysisSpec, MetaAnalysisWorkerRequest,
    MetaAnalysisWorkerResult, SiteEstimate,
};
use serde::Deserialize;

use super::cli_schema::MetaAnalysisArgs;
use super::worker_identity;
use super::{CliError, Prepared};

const WORKER: &str = "marklab_pymc_meta_analysis_worker.py";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SiteRow {
    site_id: String,
    effect: f64,
    standard_error: f64,
    covariate: f64,
}

pub(super) fn run(args: MetaAnalysisArgs) -> Result<(), CliError> {
    let MetaAnalysisArgs {
        input: input_path,
        covariate_name,
        new_site_covariate,
        global_prior_mean,
        global_prior_sd,
        covariate_prior_sd,
        heterogeneity_prior_sd,
        timeout_seconds,
        out,
        nuts,
    } = args;
    let sampling = nuts.spec();
    let sites = read_sites(&input_path)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let request = MetaAnalysisWorkerRequest::new(
        MetaAnalysisSpec {
            covariate_name,
            new_site_covariate,
            global_prior_mean,
            global_prior_sd,
            covariate_prior_sd,
            heterogeneity_prior_sd,
            sites,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let input = MetaAnalysisInputIdentity {
        path: input_path.display().to_string(),
        sites: request.sites.len(),
        site_data_sha256: json_sha256(&request.sites)?,
    };
    Prepared::new(request, input, timeout_seconds)?.publish_fit(
        repository,
        WORKER,
        &out,
        MetaAnalysisWorkerResult::validate,
        MetaAnalysisWorkerResult::into_fit,
    )
}

fn read_sites(path: &std::path::Path) -> Result<Vec<SiteEstimate>, CliError> {
    super::read_exact_csv(
        path,
        Some("meta-analysis input must be a regular file within the 16 MiB limit"),
        &["site_id", "effect", "standard_error", "covariate"],
        "meta-analysis CSV headers must be exactly: site_id,effect,standard_error,covariate",
        Some((10_000, "site count exceeds 10000")),
        |row: SiteRow| SiteEstimate {
            site_id: row.site_id,
            effect: row.effect,
            standard_error: row.standard_error,
            covariate: row.covariate,
        },
    )
}
