use super::cli_schema::RetrieveAnalogousRegionsArgs;
use super::{embedding_spatial, publish_json, CliError};
use crate::codecs::read_feature_rows;
use marklab_bayes::sha256_hex;
use marklab_prediction::{
    build_region_retrieval_index, retrieve_analogous_regions, QueryRegion, RegionRetrievalError,
    RegionRetrievalResult, RetrievalLeakagePolicy, TrainingRegion,
};
use serde::Serialize;
use std::path::Path;

pub(crate) struct PreparedRegionRetrievalInputs {
    pub training_sha256: String,
    pub query_sha256: String,
    pub training: Vec<TrainingRegion>,
    pub feature_names: Vec<String>,
    pub query: QueryRegion,
}

pub(super) fn run(args: RetrieveAnalogousRegionsArgs) -> Result<(), CliError> {
    let RetrieveAnalogousRegionsArgs {
        training,
        query,
        k,
        leakage_policy,
        maximum_component_candidate_visits,
        out,
    } = args;
    let policy = leakage_policy;
    let max = maximum_component_candidate_visits;
    let prepared = prepare_inputs(&training, &query)?;
    let index = build_region_retrieval_index(prepared.training, prepared.feature_names, max)
        .map_err(map)?;
    let result = retrieve_analogous_regions(
        index,
        prepared.query,
        k,
        RetrievalLeakagePolicy::parse(&policy).map_err(map)?,
    )
    .map_err(map)?;
    publish_json(
        &out,
        &Output {
            training_sha256: prepared.training_sha256,
            query_sha256: prepared.query_sha256,
            result,
        },
    )
}

pub(crate) fn prepare_inputs(
    training: &Path,
    query: &Path,
) -> Result<PreparedRegionRetrievalInputs, CliError> {
    let training_bytes = embedding_spatial::read(training)?;
    let query_bytes = embedding_spatial::read(query)?;
    let (training_rows, feature_names) = training_rows(&training_bytes)?;
    let query_row = query_row(&query_bytes, &feature_names)?;
    Ok(PreparedRegionRetrievalInputs {
        training_sha256: sha256_hex(&training_bytes),
        query_sha256: sha256_hex(&query_bytes),
        training: training_rows,
        feature_names,
        query: query_row,
    })
}

fn training_rows(bytes: &[u8]) -> Result<(Vec<TrainingRegion>, Vec<String>), CliError> {
    read_feature_rows(
        bytes,
        &[
            "region_id",
            "patient_id",
            "site_id",
            "split",
            "domain",
            "provenance_sha256",
        ],
        2,
        "training retrieval headers differ",
        "training embedding",
        |row| {
            Ok(TrainingRegion {
                region_id: row.text(0),
                patient_id: row.text(1),
                site_id: row.text(2),
                split: row.text(3),
                domain: row.text(4),
                provenance_sha256: row.text(5),
                embedding: row.features()?,
            })
        },
    )
}

fn query_row(bytes: &[u8], feature_names: &[String]) -> Result<QueryRegion, CliError> {
    let (rows, query_names) = read_feature_rows(
        bytes,
        &[
            "region_id",
            "patient_id",
            "site_id",
            "domain",
            "provenance_sha256",
        ],
        2,
        "query retrieval headers differ",
        "query embedding",
        |row| {
            Ok(QueryRegion {
                region_id: row.text(0),
                patient_id: row.text(1),
                site_id: row.text(2),
                domain: row.text(3),
                provenance_sha256: row.text(4),
                embedding: row.features()?,
            })
        },
    )?;
    if query_names != feature_names {
        return Err(CliError::Input(
            "query embedding columns must equal the training columns in order".into(),
        ));
    }
    <[QueryRegion; 1]>::try_from(rows)
        .map(|[row]| row)
        .map_err(|_| CliError::Input("query must contain one row".into()))
}

fn map(e: RegionRetrievalError) -> CliError {
    CliError::Input(e.to_string())
}
#[derive(Serialize)]
struct Output {
    training_sha256: String,
    query_sha256: String,
    #[serde(flatten)]
    result: RegionRetrievalResult,
}
