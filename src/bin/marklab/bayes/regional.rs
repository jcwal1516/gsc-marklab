//! Regional regression CSVs share a design matrix in the validated weights' region order.
use std::{collections::BTreeMap, path::Path};

use marklab_bayes::ValidatedSpatialWeights;

use super::CliError;
use crate::cli_error::require_identifier;

pub(super) struct RegionalData<Response> {
    pub weights: ValidatedSpatialWeights,
    pub predictor_names: Vec<String>,
    pub response: Response,
    pub design: Vec<f64>,
}

pub(super) struct RegionalCsv {
    pub model: &'static str,
    pub file_error: &'static str,
    pub leading_columns: &'static [&'static str],
    pub maximum_predictors: usize,
    pub invalid_number: &'static str,
    pub invalid_row: &'static str,
}

impl RegionalCsv {
    /// Decode a model's response and predictors together, then reorder them exactly once.
    /// SAR collects one response vector. BYM collects the count and expected-value vectors.
    pub(super) fn read<Row, Response: FromIterator<Row>>(
        &self,
        path: &Path,
        weights: ValidatedSpatialWeights,
        parse: impl Fn(&csv::StringRecord) -> Result<(Row, Vec<f64>), CliError>,
    ) -> Result<RegionalData<Response>, CliError> {
        super::read_csv_input(path, Some(self.file_error), |reader| {
            let model = self.model;
            let headers = reader.headers()?;
            let start = self.leading_columns.len();
            if headers.len() <= start
                || headers.len() > start + self.maximum_predictors
                || !headers
                    .iter()
                    .take(start)
                    .eq(self.leading_columns.iter().copied())
            {
                return Err(CliError::Input(format!(
                    "{model} data must have {} followed by 1-{} predictors",
                    self.leading_columns.join(","),
                    self.maximum_predictors
                )));
            }
            let predictor_names = headers
                .iter()
                .skip(start)
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let label = format!("{model} predictor name");
            for name in &predictor_names {
                require_identifier(&label, name)?;
            }
            if predictor_names
                .iter()
                .enumerate()
                .any(|(i, name)| name == "intercept" || predictor_names[..i].contains(name))
            {
                return Err(CliError::Input(format!(
                    "{model} predictor names must be exact, unique, and not intercept"
                )));
            }
            let mut rows = BTreeMap::new();
            for record in reader.records() {
                let record = record?;
                let row = parse(&record)?;
                if rows.insert(record[0].to_owned(), row).is_some() {
                    return Err(CliError::Input(self.invalid_row.into()));
                }
            }
            if rows.len() != weights.region_ids.len() {
                return Err(CliError::Input(format!(
                    "{model} data must contain exactly one row per region"
                )));
            }
            let mut design = Vec::with_capacity(weights.region_ids.len() * predictor_names.len());
            let response = weights
                .region_ids
                .iter()
                .map(|id| {
                    let (response, predictors) = rows
                        .remove(id)
                        .ok_or_else(|| CliError::Input(format!("missing {model} region {id}")))?;
                    design.extend_from_slice(&predictors);
                    Ok(response)
                })
                .collect::<Result<Response, CliError>>()?;
            Ok(RegionalData {
                weights,
                predictor_names,
                response,
                design,
            })
        })
    }

    /// The final leading column is the scalar response or expected count.
    pub(super) fn values(&self, row: &csv::StringRecord) -> Result<(f64, Vec<f64>), CliError> {
        let start = self.leading_columns.len() - 1;
        let parse = |value: &str| {
            value
                .parse::<f64>()
                .map_err(|_| CliError::Input(self.invalid_number.into()))
        };
        let value = parse(&row[start])?;
        let predictors = row
            .iter()
            .skip(start + 1)
            .map(parse)
            .collect::<Result<Vec<_>, _>>()?;
        if !value.is_finite() || predictors.iter().any(|v| !v.is_finite()) {
            return Err(CliError::Input(self.invalid_row.into()));
        }
        Ok((value, predictors))
    }
}
