use std::path::Path;

use marklab_bayes::{
    build_icar_plan, json_sha256, BayesError, BymFitSpec, BymFitWorkerRequest, BymFitWorkerResult,
    BymInputIdentity, IcarPlan,
};

use super::cli_schema::BymFitArgs;
use super::regional::{RegionalCsv, RegionalData};
use super::weights::WeightSource;
use super::{worker_identity, CliError, Prepared};

const WORKER: &str = "marklab_pymc_bym_worker.py";

pub(super) fn run(args: BymFitArgs) -> Result<(), CliError> {
    let BymFitArgs {
        regions: region_path,
        edges: edge_path,
        data: data_path,
        intercept_prior_mean,
        intercept_prior_sd,
        coefficient_prior_sd,
        structured_sd_prior,
        unstructured_sd_prior,
        timeout_seconds,
        out,
        nuts,
    } = args;
    let sampling = nuts.spec();
    let input = read_input(&region_path, &edge_path, &data_path)?;
    let repository = &marklab::backend::python_backend_assets_root()?;
    let identity = worker_identity(repository, WORKER)?;
    let data_sha256 = input.data_digest()?;
    let plan = input.plan;
    let data = input.data;
    let weights = data.weights;
    let (counts, expected) = data.response;
    let request = BymFitWorkerRequest::new(
        BymFitSpec {
            region_ids: weights.region_ids,
            weights_digest_sha256: weights.digest_sha256,
            icar_transform: plan.transform,
            rank_deficiency: plan.rank_deficiency,
            components: plan.components,
            counts,
            expected,
            design: data.design,
            predictor_names: data.predictor_names,
            intercept_prior_mean,
            intercept_prior_sd,
            coefficient_prior_sd,
            structured_sd_prior,
            unstructured_sd_prior,
        },
        sampling,
        identity.environment_lock_sha256,
        identity.worker_sha256,
        timeout_seconds,
    )?;
    let identity = BymInputIdentity {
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
        BymFitWorkerResult::validate,
        BymFitWorkerResult::into_fit,
    )
}

pub(super) struct BymInput {
    pub plan: IcarPlan,
    pub data: RegionalData<(Vec<u64>, Vec<f64>)>,
}

impl BymInput {
    pub(super) fn data_digest(&self) -> Result<String, BayesError> {
        let (counts, expected) = &self.data.response;
        json_sha256(&serde_json::json!({
            "region_ids": self.data.weights.region_ids,
            "counts": counts,
            "expected": expected,
            "design": self.data.design,
            "predictor_names": self.data.predictor_names,
        }))
    }
}

pub(super) fn read_input(regions: &Path, edges: &Path, data: &Path) -> Result<BymInput, CliError> {
    let weights = WeightSource::Bym.read(regions, edges)?;
    let plan = build_icar_plan(&weights).map_err(|error| CliError::Input(error.to_string()))?;
    let csv = RegionalCsv {
        model: "BYM",
        file_error: WeightSource::Bym.file_error(),
        leading_columns: &["region_id", "count", "expected"],
        maximum_predictors: 16,
        invalid_row: "BYM rows require unique regions, positive expected, and finite design",
        invalid_number: "BYM expected/design values must be finite numbers",
    };
    let data = csv.read(data, weights, |record| {
        let count = record[1]
            .parse::<u64>()
            .map_err(|_| CliError::Input("BYM counts must be nonnegative integers".into()))?;
        let (expected, predictors) = csv.values(record)?;
        if expected <= 0.0 {
            return Err(CliError::Input(csv.invalid_row.into()));
        }
        Ok(((count, expected), predictors))
    })?;
    Ok(BymInput { plan, data })
}
