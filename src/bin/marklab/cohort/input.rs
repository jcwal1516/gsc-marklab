use crate::codecs::{fingerprints::FingerprintInput, patient_vectors::read_patient_vectors};

use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

use marklab_cohort::{
    FunctionalCurve, PairedPatientEndpoint, PairedPatientEndpointVector, PatientEndpoint,
    PatientEndpointVector, PatientExchangeabilityBlock,
};
use serde::{de::DeserializeOwned, Deserialize};

use super::CohortError;
use crate::bounded_file::{self, BoundedFileError, BoundedReader};
use crate::cli_error::CliError;

const MAXIMUM_INPUT_MIB: u64 = 512;
const MAXIMUM_INPUT_BYTES: u64 = MAXIMUM_INPUT_MIB * 1024 * 1024;

#[derive(Debug, Deserialize)]
struct CsvRecord {
    patient_id: String,
    group: String,
    endpoint: f64,
    #[serde(default)]
    block: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PairedCsvRecord {
    patient_id: String,
    condition: String,
    endpoint: f64,
}

#[derive(Debug, Deserialize)]
struct PairedMaxTCsvRecord {
    patient_id: String,
    condition: String,
    endpoint: String,
    value: f64,
}

#[derive(Debug, Deserialize)]
struct FunctionalCsvRecord {
    patient_id: String,
    group: String,
    axis: f64,
    value: f64,
    #[serde(default)]
    block: Option<String>,
}

pub(super) struct FunctionalInput {
    pub(super) curves: Vec<FunctionalCurve>,
    pub(super) blocks: Option<Vec<PatientExchangeabilityBlock>>,
}

pub(crate) struct MaxTInput {
    pub(crate) patients: Vec<PatientEndpointVector>,
    pub(crate) blocks: Option<Vec<PatientExchangeabilityBlock>>,
}

fn csv_error(error: csv::Error) -> CohortError {
    CohortError::Input(error.to_string())
}

fn csv_reader<S: Read>(source: S) -> Result<(csv::Reader<S>, csv::StringRecord), CohortError> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(source);
    let headers = reader.headers().map_err(csv_error)?.clone();
    Ok((reader, headers))
}

/// Rows are lazy, so the first error in the file is reported.
pub(super) fn csv_rows<Row: DeserializeOwned>(
    source: impl Read,
    columns: &[&str],
) -> Result<impl Iterator<Item = Result<Row, CohortError>>, CohortError> {
    let (reader, headers) = csv_reader(source)?;
    if !headers.iter().eq(columns.iter().copied()) {
        return Err(CohortError::Input(format!(
            "CSV header must be exactly {}",
            columns.join(",")
        )));
    }
    Ok(reader.into_deserialize().map(|row| row.map_err(csv_error)))
}

pub(super) fn csv_rows_with_optional_block<Row: DeserializeOwned>(
    source: impl Read,
    columns: &[&str],
    header_message: &str,
) -> Result<(bool, impl Iterator<Item = Result<Row, CohortError>>), CohortError> {
    let (reader, headers) = csv_reader(source)?;
    let blocked = headers.iter().eq(columns.iter().copied());
    let unblocked = &columns[..columns.len() - 1];
    if !blocked && !headers.iter().eq(unblocked.iter().copied()) {
        return Err(CohortError::Input(header_message.into()));
    }
    let rows = reader.into_deserialize().map(|row| row.map_err(csv_error));
    Ok((blocked, rows))
}

type GroupedCovariates<Fixed> = BTreeMap<String, (Fixed, BTreeMap<String, f64>)>;

/// `split` returns the patient, the fields that every row of a patient must repeat, the covariate
/// and its value.
pub(super) fn group_covariates<Row, Fixed: PartialEq>(
    rows: impl Iterator<Item = Result<Row, CohortError>>,
    fixed_fields: &str,
    split: impl Fn(Row) -> (String, Fixed, String, f64),
) -> Result<GroupedCovariates<Fixed>, CohortError> {
    let mut grouped = GroupedCovariates::<Fixed>::new();
    for row in rows {
        let (patient_id, fixed, covariate, value) = split(row?);
        if grouped
            .get(&patient_id)
            .is_some_and(|(known, _)| *known != fixed)
        {
            return Err(CohortError::Input(format!(
                "patient {patient_id} has conflicting {fixed_fields} values"
            )));
        }
        let (_, covariates) = grouped
            .entry(patient_id.clone())
            .or_insert_with(|| (fixed, BTreeMap::new()));
        if covariates.insert(covariate.clone(), value).is_some() {
            return Err(CohortError::Input(format!(
                "patient {patient_id} has duplicate covariate {covariate:?}"
            )));
        }
    }
    Ok(grouped)
}

pub(super) fn read_records(path: &Path) -> Result<Vec<PatientEndpoint>, CohortError> {
    let (_, rows) = csv_rows_with_optional_block::<CsvRecord>(
        open_input_file(path, None)?,
        &["patient_id", "group", "endpoint", "block"],
        "CSV header must be exactly patient_id,group,endpoint with optional trailing block",
    )?;
    rows.map(|row| {
        let row = row?;
        Ok(PatientEndpoint {
            patient_id: row.patient_id,
            group: row.group,
            endpoint: row.endpoint,
            block: row.block.filter(|block| !block.is_empty()),
        })
    })
    .collect()
}

pub(super) fn read_paired_records(path: &Path) -> Result<Vec<PairedPatientEndpoint>, CohortError> {
    csv_rows::<PairedCsvRecord>(
        open_input_file(path, None)?,
        &["patient_id", "condition", "endpoint"],
    )?
    .map(|row| {
        let row = row?;
        Ok(PairedPatientEndpoint {
            patient_id: row.patient_id,
            condition: row.condition,
            endpoint: row.endpoint,
        })
    })
    .collect()
}

pub(super) fn read_paired_max_t_records(
    path: &Path,
) -> Result<Vec<PairedPatientEndpointVector>, CohortError> {
    let rows = csv_rows::<PairedMaxTCsvRecord>(
        open_input_file(path, None)?,
        &["patient_id", "condition", "endpoint", "value"],
    )?;
    let mut grouped = BTreeMap::<(String, String), BTreeMap<String, f64>>::new();
    for row in rows {
        let row = row?;
        let key = (row.patient_id.clone(), row.condition.clone());
        if grouped
            .entry(key)
            .or_default()
            .insert(row.endpoint.clone(), row.value)
            .is_some()
        {
            return Err(CohortError::Input(format!(
                "patient {} condition {} has duplicate endpoint {:?}",
                row.patient_id, row.condition, row.endpoint
            )));
        }
    }
    Ok(grouped
        .into_iter()
        .map(
            |((patient_id, condition), endpoints)| PairedPatientEndpointVector {
                patient_id,
                condition,
                values: endpoints.values().copied().collect(),
                endpoints: endpoints.into_keys().collect(),
            },
        )
        .collect())
}

pub(super) fn read_functional_curves(path: &Path) -> Result<FunctionalInput, CohortError> {
    let (blocked, rows) = csv_rows_with_optional_block::<FunctionalCsvRecord>(
        open_input_file(path, None)?,
        &["patient_id", "group", "axis", "value", "block"],
        "CSV header must be exactly patient_id,group,axis,value or patient_id,group,axis,value,block",
    )?;
    let mut grouped = BTreeMap::<String, (String, Option<String>, Vec<(f64, f64)>)>::new();
    for row in rows {
        let row = row?;
        if !row.axis.is_finite() || !row.value.is_finite() {
            return Err(CohortError::Input(
                "functional CSV axis and value fields must be finite".into(),
            ));
        }
        if blocked && row.block.is_none() {
            return Err(CohortError::Input(format!(
                "patient {} is missing its functional block",
                row.patient_id
            )));
        }
        let entry = grouped
            .entry(row.patient_id.clone())
            .or_insert_with(|| (row.group.clone(), row.block.clone(), Vec::new()));
        if entry.0 != row.group {
            return Err(CohortError::Input(format!(
                "patient {} has conflicting group labels",
                row.patient_id
            )));
        }
        if entry.1 != row.block {
            return Err(CohortError::Input(format!(
                "patient {} has conflicting functional blocks",
                row.patient_id
            )));
        }
        entry.2.push((row.axis, row.value));
    }
    let mut curves = Vec::with_capacity(grouped.len());
    let mut blocks = blocked.then(|| Vec::with_capacity(grouped.len()));
    for (patient_id, (group, block, mut points)) in grouped {
        points.sort_by(|left, right| left.0.total_cmp(&right.0));
        if points.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(CohortError::Input(format!(
                "patient {patient_id} has duplicate or non-increasing axis rows"
            )));
        }
        if let Some(assignments) = &mut blocks {
            assignments.push(
                PatientExchangeabilityBlock::new(patient_id.clone(), block.unwrap_or_default())
                    .map_err(|error| CohortError::Input(error.to_string()))?,
            );
        }
        let (axis, values): (Vec<_>, Vec<_>) = points.into_iter().unzip();
        curves.push(FunctionalCurve {
            patient_id,
            group,
            axis,
            values,
        });
    }
    Ok(FunctionalInput { curves, blocks })
}

pub(super) fn read_max_t_patients(path: &Path) -> Result<MaxTInput, CohortError> {
    decode_max_t_patients(open_input_file(path, None)?).map_err(cohort_input_error)
}

pub(crate) fn decode_max_t_patients(source: impl Read) -> Result<MaxTInput, CliError> {
    let input = read_patient_vectors(source, "endpoint", "Max-T")?;
    Ok(MaxTInput {
        patients: input
            .patients
            .into_iter()
            .map(|patient| PatientEndpointVector {
                patient_id: patient.patient_id,
                group: patient.group,
                endpoints: patient.names,
                values: patient.values,
            })
            .collect(),
        blocks: input.blocks,
    })
}

pub(super) fn read_fingerprints(path: &Path) -> Result<FingerprintInput, CohortError> {
    let file = open_input_file(path, None)?;
    crate::codecs::fingerprints::read_fingerprints(file).map_err(cohort_input_error)
}

pub(super) fn cohort_input_error(error: CliError) -> CohortError {
    match error {
        CliError::Input(message) => CohortError::Input(message),
        CliError::Csv(error) => CohortError::Input(error.to_string()),
        error => CohortError::Input(error.to_string()),
    }
}

pub(crate) fn readable_decoder_error(error: CliError) -> CliError {
    match error {
        CliError::Csv(error) => CliError::Input(error.to_string()),
        error => error,
    }
}

pub(super) fn open_input_file(
    path: &Path,
    subject: Option<&'static str>,
) -> Result<BoundedReader<File>, CohortError> {
    bounded_file::open_stream(path, MAXIMUM_INPUT_BYTES)
        .map_err(|error| input_error(path, subject, error))
}

pub(super) fn read_input_file(
    path: &Path,
    subject: Option<&'static str>,
) -> Result<Vec<u8>, CohortError> {
    bounded_file::read(path, MAXIMUM_INPUT_BYTES).map_err(|error| input_error(path, subject, error))
}

pub(super) fn input_error(
    path: &Path,
    subject: Option<&'static str>,
    error: BoundedFileError,
) -> CohortError {
    match (error, subject) {
        (BoundedFileError::NotRegular | BoundedFileError::TooLarge { .. }, Some(subject)) => {
            CohortError::Input(format!(
                "{subject} must be a regular file within {MAXIMUM_INPUT_MIB} MiB"
            ))
        }
        (BoundedFileError::NotRegular, None) => {
            CohortError::Input(format!("input must be a regular file: {}", path.display()))
        }
        (BoundedFileError::TooLarge { limit }, None) => {
            CohortError::Input(format!("input exceeds the {limit}-byte limit"))
        }
        (BoundedFileError::Io(source), _) => CohortError::Output {
            path: path.to_owned(),
            source,
        },
    }
}
