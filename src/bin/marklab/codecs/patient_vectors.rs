use std::{collections::BTreeMap, io::Read};

use marklab_cohort::PatientExchangeabilityBlock;
use serde::Deserialize;

use crate::cli_error::CliError;

#[derive(Debug, Deserialize)]
struct CsvRow {
    patient_id: String,
    group: String,
    #[serde(alias = "endpoint", alias = "feature")]
    name: String,
    value: f64,
    #[serde(default)]
    block: Option<String>,
}

pub(crate) struct PatientVector {
    pub(crate) patient_id: String,
    pub(crate) group: String,
    pub(crate) names: Vec<String>,
    pub(crate) values: Vec<f64>,
}

pub(crate) struct PatientVectors {
    pub(crate) patients: Vec<PatientVector>,
    pub(crate) blocks: Option<Vec<PatientExchangeabilityBlock>>,
}

pub(crate) fn read_patient_vectors(
    source: impl Read,
    name_column: &str,
    block_kind: &str,
) -> Result<PatientVectors, CliError> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(source);
    let headers = reader.headers()?.clone();
    let columns = ["patient_id", "group", name_column, "value", "block"];
    let blocked = headers.iter().eq(columns);
    if !blocked && !headers.iter().eq(columns[..4].iter().copied()) {
        let columns = columns[..4].join(",");
        return Err(CliError::Input(format!(
            "CSV header must be exactly {columns} or {columns},block"
        )));
    }
    let mut grouped = BTreeMap::<String, (String, Option<String>, BTreeMap<String, f64>)>::new();
    for decoded in reader.deserialize::<CsvRow>() {
        let row = decoded.map_err(|error| CliError::Input(error.to_string()))?;
        if blocked && row.block.is_none() {
            return Err(CliError::Input(format!(
                "patient {} is missing its {block_kind} block",
                row.patient_id
            )));
        }
        let entry = grouped
            .entry(row.patient_id.clone())
            .or_insert_with(|| (row.group.clone(), row.block.clone(), BTreeMap::new()));
        if entry.0 != row.group {
            return Err(CliError::Input(format!(
                "patient {} has conflicting group labels",
                row.patient_id
            )));
        }
        if entry.1 != row.block {
            return Err(CliError::Input(format!(
                "patient {} has conflicting {block_kind} blocks",
                row.patient_id
            )));
        }
        if entry.2.insert(row.name.clone(), row.value).is_some() {
            return Err(CliError::Input(format!(
                "patient {} has duplicate {name_column} {:?}",
                row.patient_id, row.name
            )));
        }
    }
    let mut patients = Vec::with_capacity(grouped.len());
    let mut blocks = blocked.then(|| Vec::with_capacity(grouped.len()));
    for (patient_id, (group, block, values)) in grouped {
        if let Some(assignments) = &mut blocks {
            assignments.push(
                PatientExchangeabilityBlock::new(patient_id.clone(), block.unwrap_or_default())
                    .map_err(|error| CliError::Input(error.to_string()))?,
            );
        }
        patients.push(PatientVector {
            patient_id,
            group,
            values: values.values().copied().collect(),
            names: values.into_keys().collect(),
        });
    }
    Ok(PatientVectors { patients, blocks })
}
