use std::{collections::BTreeMap, path::PathBuf};

use super::regional::{RegionalCsv, RegionalData};
use super::weights::WeightSource;
use clap::ValueEnum;
use marklab_bayes::{sar_gaussian_log_likelihood, SarError, SarModelType, SarSpec};
use serde::{Deserialize, Serialize};

use super::cli_schema::SarLikelihoodArgs;
use super::{publish_json, CliError};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(super) enum CliSarModel {
    Lag,
    Error,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(super) enum CliSarInterpretation {
    Descriptive,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CoefficientRow {
    predictor: String,
    coefficient: f64,
}

impl From<CliSarModel> for SarModelType {
    fn from(model: CliSarModel) -> Self {
        match model {
            CliSarModel::Lag => Self::Lag,
            CliSarModel::Error => Self::Error,
        }
    }
}

pub(super) fn run(args: SarLikelihoodArgs) -> Result<(), CliError> {
    let SarLikelihoodArgs {
        regions,
        edges,
        data,
        coefficients,
        model,
        rho,
        sigma,
        interpretation,
        out,
    } = args;
    let region_path = regions;
    let edge_path = edges;
    let data_path = data;
    let coefficient_path = coefficients;
    let output_path = out;
    let input = read_input(&region_path, &edge_path, &data_path)?;
    let weights = input.weights;
    let region_count = weights.region_ids.len();
    let weights_digest_sha256 = weights.digest_sha256.clone();
    let predictor_names = input.predictor_names;
    let response = input.response;
    let design = input.design;
    let (intercept, coefficients) = read_coefficients(&coefficient_path, &predictor_names)?;
    let result = sar_gaussian_log_likelihood(SarSpec {
        model_type: model.into(),
        response,
        design,
        predictor_names: predictor_names.clone(),
        intercept,
        coefficients: coefficients.clone(),
        rho,
        sigma,
        weights,
    })
    .map_err(map_error)?;
    let coefficients = predictor_names
        .into_iter()
        .zip(coefficients)
        .map(|(predictor, coefficient)| CoefficientOutput {
            predictor,
            coefficient,
        })
        .collect();
    let impacts = result
        .impacts
        .into_iter()
        .map(|impact| ImpactOutput {
            predictor: impact.predictor,
            direct: impact.direct,
            indirect: impact.indirect,
            total: impact.total,
        })
        .collect();
    publish_json(
        &output_path,
        &SarOutput {
            format: "marklab.sar_likelihood",
            version: 1,
            regions_path: region_path,
            edges_path: edge_path,
            data_path,
            coefficients_path: coefficient_path,
            model_type: match model {
                CliSarModel::Lag => "lag",
                CliSarModel::Error => "error",
            },
            interpretation: match interpretation {
                CliSarInterpretation::Descriptive => "descriptive",
            },
            region_count,
            weights_digest_sha256,
            rho,
            sigma,
            intercept,
            coefficients,
            log_abs_determinant: result.log_abs_determinant,
            residual_sum_squares: result.residual_sum_squares,
            log_likelihood: result.log_likelihood,
            impacts,
            claim_status: "experimental_fixed_parameter_likelihood",
        },
    )
}

pub(super) fn read_input(
    regions: &std::path::Path,
    edges: &std::path::Path,
    data: &std::path::Path,
) -> Result<RegionalData<Vec<f64>>, CliError> {
    let weights = WeightSource::Sar.read(regions, edges)?;
    let csv = RegionalCsv {
        model: "SAR",
        file_error: WeightSource::Sar.file_error(),
        leading_columns: &["region_id", "y"],
        maximum_predictors: 32,
        invalid_number: "SAR response and predictors must be finite numbers",
        invalid_row: "SAR data require unique regions and finite values",
    };
    csv.read(data, weights, |record| csv.values(record))
}

fn read_coefficients(
    path: &std::path::Path,
    predictor_names: &[String],
) -> Result<(f64, Vec<f64>), CliError> {
    super::read_csv_input(path, Some(WeightSource::Sar.file_error()), |reader| {
        if !reader.headers()?.iter().eq(["predictor", "coefficient"]) {
            return Err(CliError::Input(
                "SAR coefficient headers must be exactly: predictor,coefficient".into(),
            ));
        }
        let mut values = BTreeMap::new();
        for row in reader.deserialize::<CoefficientRow>() {
            let row = row?;
            if row.predictor.is_empty()
                || row.predictor.trim() != row.predictor
                || !row.coefficient.is_finite()
                || values.insert(row.predictor, row.coefficient).is_some()
            {
                return Err(CliError::Input(
                    "SAR coefficients require exact unique names and finite values".into(),
                ));
            }
        }
        if values.len() != predictor_names.len() + 1 {
            return Err(CliError::Input(
                "SAR coefficients must contain exactly intercept and every predictor".into(),
            ));
        }
        let intercept = values
            .remove("intercept")
            .ok_or_else(|| CliError::Input("SAR intercept coefficient is missing".into()))?;
        let coefficients = predictor_names
            .iter()
            .map(|predictor| {
                values.remove(predictor).ok_or_else(|| {
                    CliError::Input(format!("missing SAR coefficient for {predictor}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((intercept, coefficients))
    })
}

fn map_error(error: SarError) -> CliError {
    match error {
        SarError::InvalidInput(message) => CliError::Input(message),
        SarError::Numerical(message) => CliError::Backend(message),
    }
}

#[derive(Debug, Serialize)]
struct CoefficientOutput {
    predictor: String,
    coefficient: f64,
}

#[derive(Debug, Serialize)]
struct ImpactOutput {
    predictor: String,
    direct: f64,
    indirect: f64,
    total: f64,
}

#[derive(Debug, Serialize)]
struct SarOutput {
    format: &'static str,
    version: u32,
    regions_path: PathBuf,
    edges_path: PathBuf,
    data_path: PathBuf,
    coefficients_path: PathBuf,
    model_type: &'static str,
    interpretation: &'static str,
    region_count: usize,
    weights_digest_sha256: String,
    rho: f64,
    sigma: f64,
    intercept: f64,
    coefficients: Vec<CoefficientOutput>,
    log_abs_determinant: f64,
    residual_sum_squares: f64,
    log_likelihood: f64,
    impacts: Vec<ImpactOutput>,
    claim_status: &'static str,
}
