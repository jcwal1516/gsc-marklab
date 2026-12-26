use crate::codecs::embedding_kernel::{map_error, read_rows};

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    io,
};

use marklab_embeddings::analysis::{
    kernel_mark_correlation, kernel_pair_visits, validate_kernel_input, EmbeddingDistanceBin,
    EmbeddingKernelKind, EmbeddingKernelSpec, KernelMarkCorrelationSpec, KernelPairVisits,
};
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;
use serde::{Deserialize, Serialize};

use super::cli_schema::{EmbeddingPairLimits, KernelMarkCorrelationProjectArgs};
use super::{
    bayes,
    durable::{self, Codec, NodeContract, Source, SourceNode},
    result_check::invalid,
    CliError,
};
use crate::cli_error::memory_budget;

const INPUT_KIND: &str = "application/vnd.marklab.source.kernel-embedding-points-csv;version=1";
const BINS_KIND: &str = "application/vnd.marklab.source.distance-bins-csv;version=1";
const OUTPUT_KIND: &str = "application/vnd.marklab.kernel-mark-correlation+json;version=1";
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-kernel-mark-correlation-node-v1";

pub(super) fn run(args: KernelMarkCorrelationProjectArgs) -> Result<(), CliError> {
    let KernelMarkCorrelationProjectArgs {
        project: project_path,
        input: input_path,
        bins: bins_path,
        kernel,
        global_reference_tolerance,
        limits,
        out: output_path,
    } = args;
    let EmbeddingPairLimits {
        maximum_points,
        maximum_dimension,
        maximum_pair_visits,
        memory_budget_mib,
    } = limits;
    const LABEL: &str = "kernel mark-correlation sources";
    let memory_bytes = memory_budget(memory_budget_mib)?;
    if memory_bytes == 0 {
        return Err(CliError::Input("memory budget must be positive".into()));
    }
    if maximum_points == 0 || maximum_dimension == 0 || maximum_pair_visits == 0 {
        return Err(CliError::Input(
            "kernel mark-correlation point, dimension, and pair-work limits must be positive"
                .into(),
        ));
    }
    if !global_reference_tolerance.is_finite() || global_reference_tolerance < 0.0 {
        return Err(CliError::Input(
            "global reference tolerance must be finite and nonnegative".into(),
        ));
    }
    let kernel_kind = EmbeddingKernelKind::parse(&kernel).map_err(map_error)?;
    let input_bytes = super::read_bounded(&input_path, memory_bytes, "kernel source")?;
    let bins_bytes = super::read_bounded(&bins_path, memory_bytes, "kernel source")?;
    let source_bytes = input_bytes
        .len()
        .checked_add(bins_bytes.len())
        .ok_or_else(|| CliError::Input("kernel source-byte total overflowed".into()))?;
    if source_bytes > memory_bytes {
        return Err(CliError::Input(
            "kernel source files exceed the retained-memory budget".into(),
        ));
    }
    let sources = vec![
        Source::from_bytes(input_path, INPUT_KIND, &input_bytes)?,
        Source::from_bytes(bins_path, BINS_KIND, &bins_bytes)?,
    ];
    let (rows, feature_names) = read_rows(&input_bytes)?;
    let bins = bayes::embedding_spatial::read_bins(&bins_bytes)?;
    let analysis = KernelMarkCorrelationSpec {
        kernel_spec: EmbeddingKernelSpec {
            rows,
            feature_names,
            kind: kernel_kind,
        },
        bins,
        global_reference_tolerance,
        maximum_pair_visits,
    };
    let pair_visits = preflight(&analysis, maximum_points, maximum_dimension)?;
    let retained = retained_bytes(
        source_bytes,
        analysis.kernel_spec.rows.len(),
        analysis.kernel_spec.feature_names.len(),
        analysis.bins.len(),
        pair_visits.scale_fit,
    )?;
    super::require_within_budget("kernel mark-correlation", retained, memory_bytes)?;
    Source::ensure_all_unchanged(&sources, LABEL)?;

    let input_sha256 = sources[0].artifact().digest().to_string();
    let bins_sha256 = sources[1].artifact().digest().to_string();
    let (analysis, contract) = KernelMarkCorrelation::new(
        analysis,
        pair_visits,
        input_sha256,
        bins_sha256,
        kernel,
        limits,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        sources,
        analysis,
        KernelMarkCorrelation::execute,
        |analysis, output| analysis.validate(output).map_err(NodeError::decode),
    )?;

    durable::run_node(
        "kernel-mark-correlation",
        &project_path,
        &node,
        ("marklab.kernel_mark_correlation", 1),
        &output_path,
    )
}

fn preflight(
    analysis: &KernelMarkCorrelationSpec,
    maximum_points: usize,
    maximum_dimension: usize,
) -> Result<KernelPairVisits, CliError> {
    let spec = &analysis.kernel_spec;
    if spec.rows.len() > maximum_points {
        return Err(CliError::Input(format!(
            "point count exceeds maximum_points {maximum_points}"
        )));
    }
    let dimension = spec.feature_names.len();
    if dimension > maximum_dimension {
        return Err(CliError::Input(format!(
            "embedding dimension exceeds maximum_dimension {maximum_dimension}"
        )));
    }
    validate_kernel_input(spec).map_err(map_error)?;
    validate_bins(&analysis.bins)?;
    let pair_visits = kernel_pair_visits(spec).map_err(map_error)?;
    if pair_visits.total > analysis.maximum_pair_visits {
        return Err(CliError::Input(format!(
            "{} kernel pair visits exceed maximum_pair_visits {}",
            pair_visits.total, analysis.maximum_pair_visits
        )));
    }
    let work = pair_visits.total * dimension as u64;
    if work > 250_000_000 {
        return Err(CliError::Input(format!(
            "{work} kernel element operations exceed the fixed ceiling 250000000"
        )));
    }
    Ok(pair_visits)
}

pub(super) fn validate_bins(bins: &[EmbeddingDistanceBin]) -> Result<(), CliError> {
    if !(1..=256).contains(&bins.len()) {
        return Err(CliError::Input("distance bin count is invalid".into()));
    }
    let mut identifiers = HashSet::new();
    for (index, bin) in bins.iter().enumerate() {
        if bin.bin_id.is_empty()
            || !identifiers.insert(bin.bin_id.as_str())
            || !bin.lower_um.is_finite()
            || !bin.upper_um.is_finite()
            || bin.lower_um < 0.0
            || bin.lower_um >= bin.upper_um
            || (index > 0 && bin.lower_um.to_bits() != bins[index - 1].upper_um.to_bits())
        {
            return Err(CliError::Input(
                "distance bins must be unique, contiguous, and increasing".into(),
            ));
        }
    }
    Ok(())
}

fn retained_bytes(
    source_bytes: usize,
    points: usize,
    dimension: usize,
    bins: usize,
    scale_fit_pairs: u64,
) -> Result<usize, CliError> {
    let embedding_bytes = points
        .checked_mul(dimension)
        .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| CliError::Input("kernel embedding memory overflowed".into()))?;
    // Radial scale fitting retains all training-pair distances, and stable sorting can retain
    // scratch storage. Three f64 slots per pair conservatively cover both allocations.
    let scale_fit_bytes = usize::try_from(scale_fit_pairs)
        .ok()
        .and_then(|pairs| pairs.checked_mul(3 * std::mem::size_of::<f64>()))
        .ok_or_else(|| CliError::Input("kernel scale-fit memory overflowed".into()))?;
    source_bytes
        .checked_add(embedding_bytes.saturating_mul(2))
        .and_then(|value| value.checked_add(points.saturating_mul(256)))
        .and_then(|value| value.checked_add(dimension.saturating_mul(128)))
        .and_then(|value| value.checked_add(bins.saturating_mul(512)))
        .and_then(|value| value.checked_add(scale_fit_bytes))
        .ok_or_else(|| CliError::Input("kernel retained-memory estimate overflowed".into()))
}

struct KernelMarkCorrelation {
    analysis: KernelMarkCorrelationSpec,
    pair_visits: KernelPairVisits,
    input_sha256: String,
    bins_sha256: String,
}

impl KernelMarkCorrelation {
    fn new(
        analysis: KernelMarkCorrelationSpec,
        pair_visits: KernelPairVisits,
        input_sha256: String,
        bins_sha256: String,
        kernel: String,
        limits: EmbeddingPairLimits,
    ) -> Result<(Self, NodeContract), CliError> {
        let EmbeddingPairLimits {
            maximum_points,
            maximum_dimension,
            memory_budget_mib,
            ..
        } = limits;
        let tolerance_bits = analysis.global_reference_tolerance.to_bits().to_string();
        let configuration_digest = ContentDigest::from_framed([
            b"marklab-kernel-mark-correlation-configuration-v1".as_slice(),
            kernel.as_bytes(),
            tolerance_bits.as_bytes(),
            maximum_points.to_string().as_bytes(),
            maximum_dimension.to_string().as_bytes(),
            analysis.maximum_pair_visits.to_string().as_bytes(),
            memory_budget_mib.to_string().as_bytes(),
        ]);
        let execution_policy = format!(
            "serial;training-only-kernel-fit;split-and-biological-unit-isolated-curves;physical-distance-bins;kernel={kernel};global_reference_tolerance_bits={tolerance_bits};maximum_points={maximum_points};maximum_dimension={maximum_dimension};maximum_pair_visits={};memory_budget_mib={memory_budget_mib}",
            analysis.maximum_pair_visits
        )
        .into_bytes();
        Ok((
            Self {
                analysis,
                pair_visits,
                input_sha256,
                bins_sha256,
            },
            NodeContract {
                id: "kernel-mark-correlation",
                kind: "kernel_mark_correlation",
                version: 1,
                configuration_digest,
                execution_policy: Cow::Owned(execution_policy),
                implementation_identity: IMPLEMENTATION_IDENTITY,
                output_kind: OUTPUT_KIND,
                codec: Codec::ExactFloatJson,
            },
        ))
    }

    fn validate(&self, output: &Output) -> io::Result<()> {
        let expected_kind = self.analysis.kernel_spec.kind.as_str();
        let expected_units = {
            let mut units = self
                .analysis
                .kernel_spec
                .rows
                .iter()
                .filter(|row| row.split == "train")
                .map(|row| row.biological_unit.clone())
                .collect::<Vec<_>>();
            units.sort();
            units.dedup();
            units
        };
        let radial = matches!(expected_kind, "rbf" | "laplacian");
        if output.input_sha256 != self.input_sha256
            || output.bins_sha256 != self.bins_sha256
            || output.format != "marklab.kernel_mark_correlation"
            || output.version != 1
            || output.coordinate_unit != "micrometer"
            || output.kernel.kind != expected_kind
            || output.kernel.fit_split != "train"
            || output.kernel.training_biological_units != expected_units
            || output.kernel.feature_names != self.analysis.kernel_spec.feature_names
            || output.kernel.center.len() != self.analysis.kernel_spec.feature_names.len()
            || output.kernel.center.iter().any(|value| !value.is_finite())
            || output.kernel.scale.is_some() != radial
            || output
                .kernel
                .scale
                .is_some_and(|value| !value.is_finite() || value <= 0.0)
            || !output.kernel.positive_semidefinite
            || output.kernel.preprocessing != "training_only_feature_centering"
        {
            return Err(invalid("decoded kernel mark-correlation identity differs"));
        }
        let (selection, formula) = match expected_kind {
            "linear" => ("not_applicable", "centered_dot_product"),
            "cosine" => ("not_applicable", "centered_cosine_similarity"),
            "rbf" => (
                "median_positive_training_pair_euclidean_distance",
                "exp_negative_squared_distance_over_two_bandwidth_squared",
            ),
            "laplacian" => (
                "median_positive_training_pair_l1_distance",
                "exp_negative_l1_distance_over_scale",
            ),
            _ => return Err(invalid("decoded kernel kind is invalid")),
        };
        if output.kernel.scale_selection != selection || output.kernel.formula != formula {
            return Err(invalid("decoded kernel formula identity differs"));
        }
        let expected_splits = ["train", "validation", "test"]
            .into_iter()
            .filter_map(|split| {
                let count = self
                    .analysis
                    .kernel_spec
                    .rows
                    .iter()
                    .filter(|row| row.split == split)
                    .count();
                (count > 0).then_some((split, count))
            })
            .collect::<Vec<_>>();
        if output.curves.len() != expected_splits.len() {
            return Err(invalid("decoded kernel split count differs"));
        }
        for (curve, (split, count)) in output.curves.iter().zip(expected_splits) {
            let mut unit_counts = HashMap::<&str, u64>::new();
            for row in self
                .analysis
                .kernel_spec
                .rows
                .iter()
                .filter(|row| row.split == split)
            {
                *unit_counts.entry(&row.biological_unit).or_default() += 1;
            }
            let pairs = unit_counts
                .values()
                .map(|count| count * (count - 1) / 2)
                .sum::<u64>();
            if curve.split != split
                || curve.object_count as usize != count
                || curve.pair_visits != pairs
                || !curve.global_reference.is_finite()
                || curve.rows.len() != self.analysis.bins.len()
            {
                return Err(invalid("decoded kernel curve identity differs"));
            }
            let normalizable = curve.global_reference > self.analysis.global_reference_tolerance;
            let mut assigned_pairs = 0_u64;
            for (index, (row, bin)) in curve.rows.iter().zip(&self.analysis.bins).enumerate() {
                if row.bin_id != bin.bin_id
                    || row.lower_um.to_bits() != bin.lower_um.to_bits()
                    || row.upper_um.to_bits() != bin.upper_um.to_bits()
                    || row.upper_inclusive != (index + 1 == self.analysis.bins.len())
                    || row.raw_similarity.is_some() != (row.pair_count > 0)
                    || row.raw_similarity.is_some_and(|value| !value.is_finite())
                    || row.normalized_similarity.is_some() != (row.pair_count > 0 && normalizable)
                    || row
                        .normalized_similarity
                        .is_some_and(|value| !value.is_finite())
                    || row.normalization_status
                        != if normalizable {
                            "available"
                        } else {
                            "zero_global_kernel_reference"
                        }
                {
                    return Err(invalid("decoded kernel bin identity differs"));
                }
                if let (Some(raw), Some(normalized)) =
                    (row.raw_similarity, row.normalized_similarity)
                {
                    if normalized.to_bits() != (raw / curve.global_reference).to_bits() {
                        return Err(invalid("decoded kernel normalization differs"));
                    }
                }
                assigned_pairs = assigned_pairs
                    .checked_add(row.pair_count)
                    .ok_or_else(|| invalid("decoded kernel bin counts overflowed"))?;
            }
            if assigned_pairs > pairs {
                return Err(invalid("decoded kernel bin counts exceed split pairs"));
            }
        }
        if self.pair_visits.total > self.analysis.maximum_pair_visits {
            return Err(invalid("decoded kernel result exceeds declared pair work"));
        }
        Ok(())
    }

    fn execute(&self) -> Result<Output, NodeError> {
        let result =
            kernel_mark_correlation(self.analysis.clone()).map_err(NodeError::execution)?;
        Ok(Output::from_result(
            self.input_sha256.clone(),
            self.bins_sha256.clone(),
            result,
        ))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Output {
    input_sha256: String,
    bins_sha256: String,
    format: String,
    version: u32,
    coordinate_unit: String,
    kernel: KernelArtifact,
    curves: Vec<Curve>,
}

impl Output {
    fn from_result(
        input_sha256: String,
        bins_sha256: String,
        result: marklab_embeddings::analysis::KernelMarkCorrelationResult,
    ) -> Self {
        Self {
            input_sha256,
            bins_sha256,
            format: result.format.into(),
            version: result.version,
            coordinate_unit: result.coordinate_unit.into(),
            kernel: KernelArtifact {
                kind: result.kernel.kind.as_str().into(),
                fit_split: result.kernel.fit_split.into(),
                training_biological_units: result.kernel.training_biological_units,
                feature_names: result.kernel.feature_names,
                center: result.kernel.center,
                scale: result.kernel.scale,
                scale_selection: result.kernel.scale_selection.into(),
                formula: result.kernel.formula.into(),
                positive_semidefinite: result.kernel.positive_semidefinite,
                preprocessing: result.kernel.preprocessing.into(),
            },
            curves: result
                .curves
                .into_iter()
                .map(|curve| Curve {
                    split: curve.split,
                    object_count: curve.object_count,
                    pair_visits: curve.pair_visits,
                    global_reference: curve.global_reference,
                    rows: curve
                        .rows
                        .into_iter()
                        .map(|row| CurveRow {
                            bin_id: row.bin_id,
                            lower_um: row.lower_um,
                            upper_um: row.upper_um,
                            upper_inclusive: row.upper_inclusive,
                            pair_count: row.pair_count,
                            raw_similarity: row.raw_similarity,
                            normalized_similarity: row.normalized_similarity,
                            normalization_status: row.normalization_status.into(),
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct KernelArtifact {
    kind: String,
    fit_split: String,
    training_biological_units: Vec<String>,
    feature_names: Vec<String>,
    center: Vec<f64>,
    scale: Option<f64>,
    scale_selection: String,
    formula: String,
    positive_semidefinite: bool,
    preprocessing: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Curve {
    split: String,
    object_count: u32,
    pair_visits: u64,
    global_reference: f64,
    rows: Vec<CurveRow>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CurveRow {
    bin_id: String,
    lower_um: f64,
    upper_um: f64,
    upper_inclusive: bool,
    pair_count: u64,
    raw_similarity: Option<f64>,
    normalized_similarity: Option<f64>,
    normalization_status: String,
}
