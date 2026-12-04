use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

use marklab_bayes::{
    gmrf_log_density, GmrfConstraint, GmrfDensityError, GmrfDensityResult, GmrfSpec,
};
use marklab_core::IDENTIFIER_RULE;
use serde::{Deserialize, Serialize};

use super::cli_schema::GmrfDensityArgs;
use super::{publish_json, CliError};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RegionRow {
    region_id: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrecisionRow {
    source_region: String,
    target_region: String,
    value: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FieldRow {
    region_id: String,
    value: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConstraintRow {
    constraint_id: String,
    region_id: String,
    coefficient: f64,
}

pub(super) fn run(args: GmrfDensityArgs) -> Result<(), CliError> {
    let GmrfDensityArgs {
        regions,
        precision,
        field,
        constraints,
        constraint_tolerance,
        out,
    } = args;
    let region_path = regions;
    let precision_path = precision;
    let field_path = field;
    let constraint_path = constraints;
    let output_path = out;
    let region_ids = read_regions(&region_path)?;
    let (precision, precision_entries) = read_precision(&precision_path, &region_ids)?;
    let field = read_field(&field_path, &region_ids)?;
    let constraints = read_constraints(&constraint_path, &region_ids)?;
    let result = gmrf_log_density(GmrfSpec {
        dimension: region_ids.len(),
        precision,
        field,
        constraints,
        constraint_tolerance,
    })
    .map_err(map_error)?;
    publish_json(
        &output_path,
        &GmrfOutput::new(
            region_path,
            precision_path,
            field_path,
            constraint_path,
            precision_entries,
            constraint_tolerance,
            result,
        ),
    )
}

fn read_regions(path: &std::path::Path) -> Result<Vec<String>, CliError> {
    super::read_csv_input(path, Some(INPUT_FILE_MESSAGE), |reader| {
        if !reader.headers()?.iter().eq(["region_id"]) {
            return Err(CliError::Input(
                "GMRF region headers must be exactly: region_id".into(),
            ));
        }
        let mut region_ids = reader
            .deserialize::<RegionRow>()
            .map(|row| row.map(|row| row.region_id).map_err(CliError::from))
            .collect::<Result<Vec<_>, _>>()?;
        if !region_ids
            .iter()
            .all(|region_id| marklab_core::is_valid_identifier(region_id))
        {
            return Err(CliError::Input(format!("GMRF region_id {IDENTIFIER_RULE}")));
        }
        region_ids.sort();
        if region_ids.len() < 2
            || region_ids.len() > 256
            || region_ids
                .iter()
                .enumerate()
                .any(|(index, region_id)| index > 0 && region_ids[index - 1] == *region_id)
        {
            return Err(CliError::Input(
                "GMRF requires 2-256 exact unique region IDs".into(),
            ));
        }
        Ok(region_ids)
    })
}

fn region_index(region_ids: &[String]) -> BTreeMap<&str, usize> {
    region_ids
        .iter()
        .enumerate()
        .map(|(index, region_id)| (region_id.as_str(), index))
        .collect()
}

fn read_precision(
    path: &std::path::Path,
    region_ids: &[String],
) -> Result<(Vec<f64>, usize), CliError> {
    super::read_csv_input(path, Some(INPUT_FILE_MESSAGE), |reader| {
        if !reader
            .headers()?
            .iter()
            .eq(["source_region", "target_region", "value"])
        {
            return Err(CliError::Input(
                "GMRF precision headers must be exactly: source_region,target_region,value".into(),
            ));
        }
        let indices = region_index(region_ids);
        let dimension = region_ids.len();
        let mut precision = vec![0.0; dimension * dimension];
        let mut stored = BTreeSet::new();
        let mut diagonal = vec![false; dimension];
        for row in reader.deserialize::<PrecisionRow>() {
            let row = row?;
            let source = *indices.get(row.source_region.as_str()).ok_or_else(|| {
                CliError::Input(format!(
                    "unknown precision source region {}",
                    row.source_region
                ))
            })?;
            let target = *indices.get(row.target_region.as_str()).ok_or_else(|| {
                CliError::Input(format!(
                    "unknown precision target region {}",
                    row.target_region
                ))
            })?;
            if !row.value.is_finite() || !stored.insert((source, target)) {
                return Err(CliError::Input(
                    "GMRF precision entries must be unique and finite".into(),
                ));
            }
            if stored.len() > 65_536 {
                return Err(CliError::Input(
                    "GMRF precision accepts at most 65536 stored entries".into(),
                ));
            }
            precision[source * dimension + target] = row.value;
            if source == target {
                diagonal[source] = true;
            }
        }
        if diagonal.iter().any(|present| !present) {
            return Err(CliError::Input(
                "GMRF precision requires every diagonal entry explicitly".into(),
            ));
        }
        Ok((precision, stored.len()))
    })
}

fn read_field(path: &std::path::Path, region_ids: &[String]) -> Result<Vec<f64>, CliError> {
    super::read_csv_input(path, Some(INPUT_FILE_MESSAGE), |reader| {
        if !reader.headers()?.iter().eq(["region_id", "value"]) {
            return Err(CliError::Input(
                "GMRF field headers must be exactly: region_id,value".into(),
            ));
        }
        let mut values = BTreeMap::new();
        for row in reader.deserialize::<FieldRow>() {
            let row = row?;
            if !row.value.is_finite() || values.insert(row.region_id, row.value).is_some() {
                return Err(CliError::Input(
                    "GMRF field region IDs must be unique with finite values".into(),
                ));
            }
        }
        if values.len() != region_ids.len() {
            return Err(CliError::Input(
                "GMRF field must contain exactly one row per region".into(),
            ));
        }
        region_ids
            .iter()
            .map(|region_id| {
                values.remove(region_id).ok_or_else(|| {
                    CliError::Input(format!("missing GMRF field region {region_id}"))
                })
            })
            .collect()
    })
}

fn read_constraints(
    path: &std::path::Path,
    region_ids: &[String],
) -> Result<Vec<GmrfConstraint>, CliError> {
    super::read_csv_input(path, Some(INPUT_FILE_MESSAGE), |reader| {
        if !reader
            .headers()?
            .iter()
            .eq(["constraint_id", "region_id", "coefficient"])
        {
            return Err(CliError::Input(
                "GMRF constraint headers must be exactly: constraint_id,region_id,coefficient"
                    .into(),
            ));
        }
        let indices = region_index(region_ids);
        let mut rows = BTreeMap::<String, Vec<f64>>::new();
        let mut stored = BTreeSet::new();
        for row in reader.deserialize::<ConstraintRow>() {
            let row = row?;
            let index = *indices.get(row.region_id.as_str()).ok_or_else(|| {
                CliError::Input(format!("unknown constraint region {}", row.region_id))
            })?;
            if !marklab_core::is_valid_identifier(&row.constraint_id) {
                return Err(CliError::Input(format!(
                    "GMRF constraint_id {IDENTIFIER_RULE}"
                )));
            }
            if !row.coefficient.is_finite() || !stored.insert((row.constraint_id.clone(), index)) {
                return Err(CliError::Input(
                "GMRF constraint entries require exact names, unique regions, and finite coefficients"
                    .into(),
            ));
            }
            let coefficients = rows
                .entry(row.constraint_id)
                .or_insert_with(|| vec![0.0; region_ids.len()]);
            coefficients[index] = row.coefficient;
            if rows.len() >= region_ids.len() || rows.len() > 255 {
                return Err(CliError::Input(
                    "GMRF constraint count must be below dimension and at most 255".into(),
                ));
            }
        }
        Ok(rows
            .into_iter()
            .map(|(name, coefficients)| GmrfConstraint { name, coefficients })
            .collect())
    })
}

const INPUT_FILE_MESSAGE: &str = "GMRF input must be a regular file within the 16 MiB limit";

fn map_error(error: GmrfDensityError) -> CliError {
    match error {
        GmrfDensityError::InvalidInput(message) => CliError::Input(message),
        GmrfDensityError::Numerical(message) => CliError::Backend(message),
    }
}

#[derive(Debug, Serialize)]
struct GmrfOutput {
    format: &'static str,
    version: u32,
    regions_path: PathBuf,
    precision_path: PathBuf,
    field_path: PathBuf,
    constraints_path: PathBuf,
    dimension: usize,
    precision_entries: usize,
    constrained_dimension: usize,
    rank_deficiency: usize,
    constraint_tolerance: f64,
    constraints: Vec<String>,
    log_determinant: f64,
    quadratic: f64,
    log_density: f64,
    claim_status: &'static str,
}

impl GmrfOutput {
    fn new(
        regions_path: PathBuf,
        precision_path: PathBuf,
        field_path: PathBuf,
        constraints_path: PathBuf,
        precision_entries: usize,
        constraint_tolerance: f64,
        result: GmrfDensityResult,
    ) -> Self {
        Self {
            format: "marklab.gmrf_density",
            version: 1,
            regions_path,
            precision_path,
            field_path,
            constraints_path,
            dimension: result.constrained_dimension + result.rank_deficiency,
            precision_entries,
            constrained_dimension: result.constrained_dimension,
            rank_deficiency: result.rank_deficiency,
            constraint_tolerance,
            constraints: result.constraint_names,
            log_determinant: result.log_determinant,
            quadratic: result.quadratic,
            log_density: result.log_density,
            claim_status: "experimental_field_density_diagnostic",
        }
    }
}
