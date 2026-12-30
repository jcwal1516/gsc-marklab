pub(crate) mod embedding_envelope;
pub(crate) mod graph_signal;
pub(crate) mod hierarchical_max_t;

pub(crate) mod embedding_kernel;
pub(crate) mod fingerprints;
pub(crate) mod multiscale_kernel;
pub(crate) mod patient_vectors;

use crate::cli_error::CliError;

/// One row of `read_feature_rows`.
pub(crate) struct FeatureRow<'a> {
    headers: &'a csv::StringRecord,
    record: &'a csv::StringRecord,
    prefix_length: usize,
    value_label: &'a str,
}

impl FeatureRow<'_> {
    pub(crate) fn text(&self, column: usize) -> String {
        self.record[column].to_owned()
    }

    pub(crate) fn number(&self, column: usize) -> Result<f64, CliError> {
        self.record[column].parse().map_err(|_| {
            CliError::Input(format!(
                "{} {} is invalid",
                self.value_label, &self.headers[column]
            ))
        })
    }

    pub(crate) fn features(&self) -> Result<Vec<f64>, CliError> {
        (self.prefix_length..self.record.len())
            .map(|column| self.number(column))
            .collect()
    }
}

/// Read a CSV of the exact leading columns `prefix` and at least `minimum_features` numeric
/// columns. Return the converted rows and the feature names.
pub(crate) fn read_feature_rows<T>(
    bytes: &[u8],
    prefix: &[&str],
    minimum_features: usize,
    header_error: &str,
    value_label: &str,
    convert: impl Fn(&FeatureRow) -> Result<T, CliError>,
) -> Result<(Vec<T>, Vec<String>), CliError> {
    let mut reader = csv::Reader::from_reader(bytes);
    let headers = reader.headers()?.clone();
    if headers.len() < prefix.len() + minimum_features
        || !headers.iter().take(prefix.len()).eq(prefix.iter().copied())
    {
        return Err(CliError::Input(header_error.into()));
    }
    let mut rows = Vec::new();
    for record in reader.records() {
        rows.push(convert(&FeatureRow {
            headers: &headers,
            record: &record?,
            prefix_length: prefix.len(),
            value_label,
        })?);
    }
    let names = headers.iter().skip(prefix.len()).map(str::to_owned);
    Ok((rows, names.collect()))
}
