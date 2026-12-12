use super::weights::WeightSource;
use clap::ValueEnum;
use marklab_bayes::{
    car_density, CarDensityError, CarMode, CarSpec, IslandPolicy, RegionFieldValue,
};
use serde::{Deserialize, Serialize};

use super::cli_schema::CarDensityArgs;
use super::{publish_json, CliError};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(super) enum CliCarMode {
    Proper,
    Intrinsic,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(super) enum CliIslandPolicy {
    Reject,
    Exclude,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FieldRow {
    region_id: String,
    value: f64,
}

pub(super) fn run(args: CarDensityArgs) -> Result<(), CliError> {
    let CarDensityArgs {
        regions,
        edges,
        field,
        mode,
        tau,
        rho,
        constraint_tolerance,
        island_policy,
        out,
    } = args;
    let weights = WeightSource::Car.read(&regions, &edges)?;
    let weights_digest = weights.digest_sha256.clone();
    let region_ids = weights.region_ids.clone();
    let result = car_density(CarSpec {
        mode: match mode {
            CliCarMode::Proper => CarMode::Proper,
            CliCarMode::Intrinsic => CarMode::Intrinsic,
        },
        tau,
        rho,
        constraint_tolerance,
        island_policy: match island_policy {
            CliIslandPolicy::Reject => IslandPolicy::Reject,
            CliIslandPolicy::Exclude => IslandPolicy::Exclude,
        },
        weights,
        field: read_field(&field)?,
    })
    .map_err(map_error)?;
    let constraints = result
        .constraints
        .iter()
        .map(|component| {
            format!(
                "sum_to_zero:{}",
                component
                    .iter()
                    .map(|&index| region_ids[index].as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect::<Vec<_>>();
    let output = CarOutput {
        format: "marklab.car_density",
        version: 1,
        mode: match mode {
            CliCarMode::Proper => "proper",
            CliCarMode::Intrinsic => "intrinsic",
        },
        tau,
        rho,
        constraint_tolerance,
        island_policy: match island_policy {
            CliIslandPolicy::Reject => "reject",
            CliIslandPolicy::Exclude => "exclude",
        },
        weights_digest_sha256: weights_digest,
        log_density: result.log_density,
        rank_deficiency: result.rank_deficiency,
        constraints,
        excluded_islands: result
            .excluded_islands
            .iter()
            .map(|&index| region_ids[index].clone())
            .collect(),
        claim_status: "experimental_field_density_diagnostic",
    };
    publish_json(&out, &output)
}

fn read_field(path: &std::path::Path) -> Result<Vec<RegionFieldValue>, CliError> {
    super::read_exact_csv(
        path,
        Some(WeightSource::Car.file_error()),
        &["region_id", "value"],
        "CAR field headers must be exactly: region_id,value",
        None,
        |row: FieldRow| RegionFieldValue {
            region_id: row.region_id,
            value: row.value,
        },
    )
}

fn map_error(error: CarDensityError) -> CliError {
    match error {
        CarDensityError::InvalidInput(message) => CliError::Input(message),
        CarDensityError::Numerical(message) => CliError::Backend(message),
    }
}

#[derive(Debug, Serialize)]
struct CarOutput {
    format: &'static str,
    version: u32,
    mode: &'static str,
    tau: f64,
    rho: f64,
    constraint_tolerance: f64,
    island_policy: &'static str,
    weights_digest_sha256: String,
    log_density: f64,
    rank_deficiency: usize,
    constraints: Vec<String>,
    excluded_islands: Vec<String>,
    claim_status: &'static str,
}
