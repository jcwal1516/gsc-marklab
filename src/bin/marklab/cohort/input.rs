use crate::codecs::fingerprints::FingerprintInput;

use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

use marklab_cohort::{
    FunctionalCurve, PairedPatientEndpoint, PairedPatientEndpointVector, PatientEndpoint,
    PatientEndpointVector, PatientExchangeabilityBlock,
};
use serde::Deserialize;

use super::CohortError;
use crate::bounded_file::{self, BoundedFileError, BoundedReader};
use crate::cli_error::CliError;

/// Size limit of one cohort table, in MiB; [`MAXIMUM_INPUT_BYTES`] and the messages derive from it.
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

#[derive(Debug, Deserialize)]
struct MaxTCsvRecord {
    patient_id: String,
    group: String,
    endpoint: String,
    value: f64,
    #[serde(default)]
    block: Option<String>,
}

pub(crate) struct MaxTInput {
    pub(crate) patients: Vec<PatientEndpointVector>,
    pub(crate) blocks: Option<Vec<PatientExchangeabilityBlock>>,
}

pub(super) fn read_records(path: &Path) -> Result<Vec<PatientEndpoint>, CohortError> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(open_input_file(path, None)?);
    let headers = reader
        .headers()
        .map_err(|error| CohortError::Input(error.to_string()))?
        .clone();
    let valid_headers = headers.iter().eq(["patient_id", "group", "endpoint"])
        || headers
            .iter()
            .eq(["patient_id", "group", "endpoint", "block"]);
    if !valid_headers {
        return Err(CohortError::Input(
            "CSV header must be exactly patient_id,group,endpoint with optional trailing block"
                .into(),
        ));
    }
    reader
        .deserialize::<CsvRecord>()
        .map(|decoded| {
            let row = decoded.map_err(|error| CohortError::Input(error.to_string()))?;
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
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(open_input_file(path, None)?);
    let headers = reader
        .headers()
        .map_err(|error| CohortError::Input(error.to_string()))?
        .clone();
    if !headers.iter().eq(["patient_id", "condition", "endpoint"]) {
        return Err(CohortError::Input(
            "CSV header must be exactly patient_id,condition,endpoint".into(),
        ));
    }
    reader
        .deserialize::<PairedCsvRecord>()
        .map(|decoded| {
            let row = decoded.map_err(|error| CohortError::Input(error.to_string()))?;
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
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(open_input_file(path, None)?);
    let headers = reader
        .headers()
        .map_err(|error| CohortError::Input(error.to_string()))?
        .clone();
    if !headers
        .iter()
        .eq(["patient_id", "condition", "endpoint", "value"])
    {
        return Err(CohortError::Input(
            "CSV header must be exactly patient_id,condition,endpoint,value".into(),
        ));
    }
    let mut grouped = BTreeMap::<(String, String), BTreeMap<String, f64>>::new();
    for decoded in reader.deserialize::<PairedMaxTCsvRecord>() {
        let row = decoded.map_err(|error| CohortError::Input(error.to_string()))?;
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
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(open_input_file(path, None)?);
    let headers = reader
        .headers()
        .map_err(|error| CohortError::Input(error.to_string()))?
        .clone();
    let blocked = headers
        .iter()
        .eq(["patient_id", "group", "axis", "value", "block"]);
    if !blocked && !headers.iter().eq(["patient_id", "group", "axis", "value"]) {
        return Err(CohortError::Input(
            "CSV header must be exactly patient_id,group,axis,value or patient_id,group,axis,value,block".into(),
        ));
    }
    let mut grouped = BTreeMap::<String, (String, Option<String>, Vec<(f64, f64)>)>::new();
    for decoded in reader.deserialize::<FunctionalCsvRecord>() {
        let row = decoded.map_err(|error| CohortError::Input(error.to_string()))?;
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

/// Decode a Max-T patient endpoint-vector table, header `patient_id,group,endpoint,value` with
/// an optional trailing `block`, for both the direct and the project command. A header that
/// cannot be read is [`CliError::Csv`]; every other rejection is [`CliError::Input`].
pub(crate) fn decode_max_t_patients(source: impl Read) -> Result<MaxTInput, CliError> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(source);
    let headers = reader.headers()?.clone();
    let blocked = headers
        .iter()
        .eq(["patient_id", "group", "endpoint", "value", "block"]);
    if !blocked
        && !headers
            .iter()
            .eq(["patient_id", "group", "endpoint", "value"])
    {
        return Err(CliError::Input(
            "CSV header must be exactly patient_id,group,endpoint,value or patient_id,group,endpoint,value,block".into(),
        ));
    }
    let mut grouped = BTreeMap::<String, (String, Option<String>, BTreeMap<String, f64>)>::new();
    for decoded in reader.deserialize::<MaxTCsvRecord>() {
        let row = decoded.map_err(|error| CliError::Input(error.to_string()))?;
        if blocked && row.block.is_none() {
            return Err(CliError::Input(format!(
                "patient {} is missing its Max-T block",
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
                "patient {} has conflicting Max-T blocks",
                row.patient_id
            )));
        }
        if entry.2.insert(row.endpoint.clone(), row.value).is_some() {
            return Err(CliError::Input(format!(
                "patient {} has duplicate endpoint {:?}",
                row.patient_id, row.endpoint
            )));
        }
    }
    let mut patients = Vec::with_capacity(grouped.len());
    let mut blocks = blocked.then(|| Vec::with_capacity(grouped.len()));
    for (patient_id, (group, block, endpoints)) in grouped {
        if let Some(assignments) = &mut blocks {
            assignments.push(
                PatientExchangeabilityBlock::new(patient_id.clone(), block.unwrap_or_default())
                    .map_err(|error| CliError::Input(error.to_string()))?,
            );
        }
        patients.push(PatientEndpointVector {
            patient_id,
            group,
            values: endpoints.values().copied().collect(),
            endpoints: endpoints.into_keys().collect(),
        });
    }
    Ok(MaxTInput { patients, blocks })
}

pub(super) fn read_fingerprints(path: &Path) -> Result<FingerprintInput, CohortError> {
    let file = open_input_file(path, None)?;
    crate::codecs::fingerprints::read_fingerprints(file).map_err(cohort_input_error)
}

/// Report a shared decoder's [`CliError`] as the cohort family's input error, keeping the
/// decoder's message without the `CliError` prefix.
pub(super) fn cohort_input_error(error: CliError) -> CohortError {
    match error {
        CliError::Input(message) => CohortError::Input(message),
        CliError::Csv(error) => CohortError::Input(error.to_string()),
        error => CohortError::Input(error.to_string()),
    }
}

/// Report a shared decoder's rejection in a project command as the direct command reports it:
/// an unreadable CSV becomes an input error carrying the CSV reader's message.
pub(crate) fn readable_decoder_error(error: CliError) -> CliError {
    match error {
        CliError::Csv(error) => CliError::Input(error.to_string()),
        error => error,
    }
}

/// Open a cohort table for streaming: a regular file of at most [`MAXIMUM_INPUT_BYTES`], read
/// through a reader that fails once more arrive. `subject`, when given, names the input in one
/// regular-file and size message, `"{subject} must be a regular file within N MiB"` with N
/// [`MAXIMUM_INPUT_MIB`], in place of the default messages.
pub(super) fn open_input_file(
    path: &Path,
    subject: Option<&'static str>,
) -> Result<BoundedReader<File>, CohortError> {
    bounded_file::open_stream(path, MAXIMUM_INPUT_BYTES)
        .map_err(|error| input_error(path, subject, error))
}

/// Read a whole cohort table of at most [`MAXIMUM_INPUT_BYTES`]; see [`open_input_file`].
pub(super) fn read_input_file(
    path: &Path,
    subject: Option<&'static str>,
) -> Result<Vec<u8>, CohortError> {
    bounded_file::read(path, MAXIMUM_INPUT_BYTES).map_err(|error| input_error(path, subject, error))
}

/// Report a failed bounded open or read as the cohort family's input error; a `subject` is
/// only given for a cohort table read within [`MAXIMUM_INPUT_BYTES`].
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
