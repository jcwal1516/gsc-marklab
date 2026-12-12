use std::{collections::BTreeMap, path::Path};

use clap::ValueEnum;
use marklab_bayes::{
    validate_spatial_weights, DiagonalPolicy, NormalizationPolicy, SpatialEdge,
    SpatialWeightsError, SpatialWeightsPolicy, SymmetryPolicy, ValidatedSpatialWeights,
};
use serde::{Deserialize, Serialize};

use super::cli_schema::ValidateWeightsArgs;
use super::{publish_json, CliError};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(super) enum CliSymmetry {
    Required,
    NotRequired,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(super) enum CliDiagonal {
    Zero,
    Allow,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(super) enum CliNormalization {
    Preserve,
    RowStandardize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RegionRow {
    region_id: String,
}

#[derive(Clone, Copy)]
pub(super) enum WeightSource {
    Validation(SpatialWeightsPolicy),
    Car,
    Bym,
    Sar,
}

impl WeightSource {
    pub(super) fn file_error(self) -> &'static str {
        match self {
            Self::Validation(_) => {
                "spatial-weights input must be a regular file within the 16 MiB limit"
            }
            Self::Car => "CAR input must be a regular file within the 16 MiB limit",
            Self::Bym => "BYM input must be a regular file within the 16 MiB limit",
            Self::Sar => "SAR input must be a regular file within the 16 MiB limit",
        }
    }

    fn policy(self) -> SpatialWeightsPolicy {
        match self {
            Self::Validation(policy) => policy,
            Self::Car | Self::Bym => SpatialWeightsPolicy {
                symmetry: SymmetryPolicy::Required,
                diagonal: DiagonalPolicy::Zero,
                normalization: NormalizationPolicy::Preserve,
            },
            Self::Sar => SpatialWeightsPolicy {
                symmetry: SymmetryPolicy::NotRequired,
                diagonal: DiagonalPolicy::Zero,
                normalization: NormalizationPolicy::RowStandardize,
            },
        }
    }

    pub(super) fn read(
        self,
        regions: &Path,
        edges: &Path,
    ) -> Result<ValidatedSpatialWeights, CliError> {
        let prefix = match self {
            Self::Validation(_) => "",
            Self::Car => "CAR ",
            Self::Bym => "BYM ",
            Self::Sar => "SAR ",
        };
        // Only validate-weights enforces row limits while reading each file.
        let capped = matches!(self, Self::Validation(_));
        let region_ids = read_regions(
            regions,
            self.file_error(),
            prefix,
            capped.then_some((100_000, "region count exceeds 100000")),
        )?;
        let edges = super::read_exact_csv(
            edges,
            Some(self.file_error()),
            &["source_region", "target_region", "weight"],
            &format!("{prefix}edge headers must be exactly: source_region,target_region,weight"),
            capped.then_some((2_000_000, "edge count exceeds 2000000")),
            std::convert::identity::<SpatialEdge>,
        )?;
        validate_spatial_weights(region_ids, edges, self.policy()).map_err(|error| {
            match (self, error) {
                (Self::Validation(_), SpatialWeightsError::InvalidInput(message)) => {
                    CliError::Input(message)
                }
                (_, error) => CliError::Input(error.to_string()),
            }
        })
    }
}

pub(super) fn read_regions(
    path: &Path,
    file_error: &str,
    prefix: &str,
    limit: Option<(usize, &str)>,
) -> Result<Vec<String>, CliError> {
    super::read_exact_csv(
        path,
        Some(file_error),
        &["region_id"],
        &format!("{prefix}region headers must be exactly: region_id"),
        limit,
        |row: RegionRow| row.region_id,
    )
}

pub(super) fn run(args: ValidateWeightsArgs) -> Result<(), CliError> {
    let ValidateWeightsArgs {
        regions,
        edges,
        symmetry,
        diagonal,
        normalization,
        out,
    } = args;
    let policy = SpatialWeightsPolicy {
        symmetry: match symmetry {
            CliSymmetry::Required => SymmetryPolicy::Required,
            CliSymmetry::NotRequired => SymmetryPolicy::NotRequired,
        },
        diagonal: match diagonal {
            CliDiagonal::Zero => DiagonalPolicy::Zero,
            CliDiagonal::Allow => DiagonalPolicy::Allow,
        },
        normalization: match normalization {
            CliNormalization::Preserve => NormalizationPolicy::Preserve,
            CliNormalization::RowStandardize => NormalizationPolicy::RowStandardize,
        },
    };
    let validated = WeightSource::Validation(policy).read(&regions, &edges)?;
    let row_sums = validated
        .region_ids
        .iter()
        .cloned()
        .zip(validated.row_sums())
        .collect::<BTreeMap<_, _>>();
    let result = WeightsOutput {
        format: "marklab.validated_spatial_weights",
        version: 1,
        region_path: regions.display().to_string(),
        edge_path: edges.display().to_string(),
        regions: validated.region_ids.len(),
        edges: validated.weights.len(),
        symmetry: validated.policy.symmetry,
        diagonal: validated.policy.diagonal,
        normalization: validated.policy.normalization,
        components: validated.components.len(),
        islands: validated
            .islands
            .iter()
            .map(|&index| validated.region_ids[index].clone())
            .collect(),
        row_sums,
        digest_sha256: validated.digest_sha256,
        claim_status: "foundational_graph_contract",
    };
    publish_json(&out, &result)
}

#[derive(Debug, Serialize)]
struct WeightsOutput {
    format: &'static str,
    version: u32,
    region_path: String,
    edge_path: String,
    regions: usize,
    edges: usize,
    symmetry: SymmetryPolicy,
    diagonal: DiagonalPolicy,
    normalization: NormalizationPolicy,
    components: usize,
    islands: Vec<String>,
    row_sums: BTreeMap<String, f64>,
    digest_sha256: String,
    claim_status: &'static str,
}
