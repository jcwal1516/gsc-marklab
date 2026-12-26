use crate::codecs::embedding_envelope::{map_error, read_rows};

use std::{borrow::Cow, io};

use marklab_embeddings::analysis::{
    envelope_bin_counts, envelope_work, test_embedding_spatial_dependence, validate_envelope_input,
    EmbeddingDistanceBin, EmbeddingEnvelopeWork, EmbeddingSpatialCurveFunction,
    EmbeddingSpatialDependenceResult, EmbeddingSpatialDependenceSpec,
};
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;
use serde::{Deserialize, Serialize};

use super::cli_schema::{EmbeddingPairLimits, EmbeddingSpatialDependenceEnvelopeProjectArgs};
use super::{
    bayes,
    durable::{self, Codec, NodeContract, Source, SourceNode},
    kernel_mark_correlation::validate_bins,
    result_check::{invalid, positive_unit_interval},
    CliError,
};
use crate::cli_error::memory_budget;

const INPUT_KIND: &str = "application/vnd.marklab.source.embedding-envelope-rows-csv;version=1";
const BINS_KIND: &str = "application/vnd.marklab.source.distance-bins-csv;version=1";
const OUTPUT_KIND: &str =
    "application/vnd.marklab.embedding-spatial-dependence-envelope+json;version=1";
const IMPLEMENTATION_IDENTITY: &str =
    "marklab-project-embedding-spatial-dependence-envelope-node-v1";

pub(super) fn run(args: EmbeddingSpatialDependenceEnvelopeProjectArgs) -> Result<(), CliError> {
    let EmbeddingSpatialDependenceEnvelopeProjectArgs {
        project: project_path,
        input: input_path,
        bins: bins_path,
        curve,
        permutations,
        alpha,
        seed,
        limits,
        out: output_path,
    } = args;
    let EmbeddingPairLimits {
        maximum_points,
        maximum_dimension,
        maximum_pair_visits,
        memory_budget_mib,
    } = limits;
    const LABEL: &str = "embedding envelope sources";
    let memory_bytes = memory_budget(memory_budget_mib)?;
    if maximum_points == 0
        || maximum_dimension == 0
        || maximum_pair_visits == 0
        || memory_bytes == 0
    {
        return Err(CliError::Input(
            "embedding envelope point, dimension, pair-work, and memory limits must be positive"
                .into(),
        ));
    }
    let curve_function = EmbeddingSpatialCurveFunction::parse(&curve).map_err(map_error)?;
    let input_bytes = super::read_bounded(&input_path, memory_bytes, "embedding envelope source")?;
    let bins_bytes = super::read_bounded(&bins_path, memory_bytes, "embedding envelope source")?;
    let source_bytes = input_bytes
        .len()
        .checked_add(bins_bytes.len())
        .ok_or_else(|| CliError::Input("embedding envelope source-byte total overflowed".into()))?;
    if source_bytes > memory_bytes {
        return Err(CliError::Input(
            "embedding envelope source files exceed the retained-memory budget".into(),
        ));
    }
    let sources = vec![
        Source::from_bytes(input_path, INPUT_KIND, &input_bytes)?,
        Source::from_bytes(bins_path, BINS_KIND, &bins_bytes)?,
    ];
    let (rows, feature_names) = read_rows(&input_bytes)?;
    let bins = bayes::embedding_spatial::read_bins(&bins_bytes)?;
    let mut analysis = EmbeddingSpatialDependenceSpec {
        rows,
        feature_names,
        bins,
        curve_function,
        permutations,
        alpha,
        seed,
        maximum_pair_visits,
    };
    let requirements = preflight(&mut analysis, maximum_points, maximum_dimension)?;
    let retained = retained_bytes(source_bytes, &analysis, requirements.work.unordered_pairs)?;
    super::require_within_budget("embedding envelope", retained, memory_bytes)?;
    Source::ensure_all_unchanged(&sources, LABEL)?;
    drop(input_bytes);
    drop(bins_bytes);

    let input_sha256 = sources[0].artifact().digest().to_string();
    let bins_sha256 = sources[1].artifact().digest().to_string();
    let (analysis, contract) = EmbeddingSpatialEnvelope::new(
        analysis,
        requirements,
        input_sha256,
        bins_sha256,
        curve,
        limits,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        sources,
        analysis,
        EmbeddingSpatialEnvelope::execute,
        |analysis, output| analysis.validate(output).map_err(NodeError::decode),
    )?;

    durable::run_node(
        "embedding-spatial-dependence-envelope",
        &project_path,
        &node,
        ("marklab.embedding_spatial_dependence_envelope", 1),
        &output_path,
    )
}

struct Requirements {
    work: EmbeddingEnvelopeWork,
    bin_counts: Vec<u64>,
}

fn preflight(
    analysis: &mut EmbeddingSpatialDependenceSpec,
    maximum_points: usize,
    maximum_dimension: usize,
) -> Result<Requirements, CliError> {
    if analysis.rows.len() > maximum_points {
        return Err(CliError::Input(format!(
            "point count exceeds maximum_points {maximum_points}"
        )));
    }
    if analysis.feature_names.len() > maximum_dimension {
        return Err(CliError::Input(format!(
            "embedding dimension exceeds maximum_dimension {maximum_dimension}"
        )));
    }
    validate_envelope_input(analysis).map_err(map_error)?;
    close_validated_bins(&mut analysis.bins)?;
    let work = envelope_work(analysis);
    if work.pair_visits > analysis.maximum_pair_visits {
        return Err(CliError::Input(format!(
            "{} observed/permuted pair visits exceed maximum_pair_visits {}",
            work.pair_visits, analysis.maximum_pair_visits
        )));
    }
    if work.component_operations > 250_000_000 {
        return Err(CliError::Input(format!(
            "{} embedding component operations exceed the fixed ceiling 250000000",
            work.component_operations
        )));
    }
    Ok(Requirements {
        work,
        bin_counts: envelope_bin_counts(analysis).map_err(map_error)?,
    })
}

fn close_validated_bins(bins: &mut [EmbeddingDistanceBin]) -> Result<(), CliError> {
    validate_bins(bins)?;
    let final_bin = bins.len() - 1;
    for (index, bin) in bins.iter_mut().enumerate() {
        bin.upper_inclusive = index == final_bin;
    }
    Ok(())
}

fn retained_bytes(
    source_bytes: usize,
    spec: &EmbeddingSpatialDependenceSpec,
    unordered_pairs: u64,
) -> Result<usize, CliError> {
    let points = spec.rows.len();
    let dimension = spec.feature_names.len();
    let bins = spec.bins.len();
    let pairs = usize::try_from(unordered_pairs)
        .map_err(|_| CliError::Input("embedding envelope pair memory exceeds usize".into()))?;
    let curve_count = usize::try_from(spec.permutations)
        .ok()
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| CliError::Input("embedding envelope curve count overflowed".into()))?;
    let curve_cells = curve_count
        .checked_mul(bins)
        .ok_or_else(|| CliError::Input("embedding envelope curve memory overflowed".into()))?;

    // The node owns one parsed analysis and execution clones it. The algorithm additionally
    // retains every pair plan, index maps, all null curves, and the ERL curve/rank workspaces.
    let analysis = source_bytes
        .checked_add(points.saturating_mul(dimension).saturating_mul(8))
        .and_then(|value| value.checked_add(points.saturating_mul(256)))
        .and_then(|value| value.checked_add(dimension.saturating_mul(128)))
        .and_then(|value| value.checked_add(bins.saturating_mul(512)))
        .ok_or_else(|| CliError::Input("embedding envelope analysis memory overflowed".into()))?;
    let pair_plans = pairs
        .checked_mul(3 * std::mem::size_of::<usize>())
        .ok_or_else(|| CliError::Input("embedding envelope pair-plan memory overflowed".into()))?;
    let index_workspaces = points
        .checked_mul(6 * std::mem::size_of::<usize>())
        .and_then(|value| {
            value.checked_add(curve_count.saturating_mul(8 * std::mem::size_of::<usize>()))
        })
        .ok_or_else(|| CliError::Input("embedding envelope index memory overflowed".into()))?;
    let curve_workspaces = curve_cells
        .checked_mul(6 * std::mem::size_of::<f64>())
        .and_then(|value| {
            value.checked_add(
                curve_count
                    .saturating_mul(4)
                    .saturating_mul(std::mem::size_of::<Vec<f64>>()),
            )
        })
        .and_then(|value| value.checked_add(bins.saturating_mul(16 * 8)))
        .ok_or_else(|| CliError::Input("embedding envelope ERL memory overflowed".into()))?;
    analysis
        .checked_mul(2)
        .and_then(|value| value.checked_add(pair_plans))
        .and_then(|value| value.checked_add(index_workspaces))
        .and_then(|value| value.checked_add(curve_workspaces))
        .ok_or_else(|| {
            CliError::Input("embedding envelope retained-memory estimate overflowed".into())
        })
}

struct EmbeddingSpatialEnvelope {
    analysis: EmbeddingSpatialDependenceSpec,
    requirements: Requirements,
    input_sha256: String,
    bins_sha256: String,
}

impl EmbeddingSpatialEnvelope {
    fn new(
        analysis: EmbeddingSpatialDependenceSpec,
        requirements: Requirements,
        input_sha256: String,
        bins_sha256: String,
        curve: String,
        limits: EmbeddingPairLimits,
    ) -> Result<(Self, NodeContract), CliError> {
        let EmbeddingPairLimits {
            maximum_points,
            maximum_dimension,
            memory_budget_mib,
            ..
        } = limits;
        let alpha_bits = analysis.alpha.to_bits().to_string();
        let configuration_digest = ContentDigest::from_framed([
            b"marklab-embedding-spatial-envelope-configuration-v1".as_slice(),
            curve.as_bytes(),
            alpha_bits.as_bytes(),
            analysis.permutations.to_string().as_bytes(),
            analysis.seed.to_string().as_bytes(),
            maximum_points.to_string().as_bytes(),
            maximum_dimension.to_string().as_bytes(),
            analysis.maximum_pair_visits.to_string().as_bytes(),
            memory_budget_mib.to_string().as_bytes(),
        ]);
        let execution_policy = format!(
            "serial;complete-vector-within-stratum-random-labeling;physical-distance-bins;canonical-erl;curve={curve};permutations={};alpha_bits={alpha_bits};seed={};maximum_points={maximum_points};maximum_dimension={maximum_dimension};maximum_pair_visits={};memory_budget_mib={memory_budget_mib}",
            analysis.permutations, analysis.seed, analysis.maximum_pair_visits
        )
        .into_bytes();
        Ok((
            Self {
                analysis,
                requirements,
                input_sha256,
                bins_sha256,
            },
            NodeContract {
                id: "embedding-spatial-dependence-envelope",
                kind: "embedding_spatial_dependence_envelope",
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
        if output.input_sha256 != self.input_sha256
            || output.bins_sha256 != self.bins_sha256
            || output.format != "marklab.embedding_spatial_dependence_envelope"
            || output.version != 1
            || output.coordinate_unit != "micrometer"
            || output.curve_function != curve_name(self.analysis.curve_function)
            || output.permutation_policy != "complete_embedding_rows_within_declared_strata"
            || output.feature_names != self.analysis.feature_names
            || output.object_count as usize != self.analysis.rows.len()
            || output.stratum_count as usize != self.requirements.work.stratum_count
            || output.permutations != self.analysis.permutations
            || output.alpha.to_bits() != self.analysis.alpha.to_bits()
            || output.seed != self.analysis.seed
            || output.pair_visits != self.requirements.work.pair_visits
            || output.pair_visits > self.analysis.maximum_pair_visits
            || self.requirements.work.component_operations > 250_000_000
            || output.curve.len() != self.analysis.bins.len()
            || !positive_unit_interval(output.p_global)
            || !positive_unit_interval(output.erl_depth)
            || !positive_unit_interval(output.critical_depth)
        {
            return Err(invalid("decoded embedding envelope identity differs"));
        }
        let scaled_p = output.p_global * (f64::from(output.permutations) + 1.0);
        if !scaled_p.is_finite()
            || scaled_p < 1.0 - 1e-9
            || (scaled_p - scaled_p.round()).abs() > 1e-9
        {
            return Err(invalid("decoded embedding envelope global p-value differs"));
        }
        for (index, ((row, bin), expected_count)) in output
            .curve
            .iter()
            .zip(&self.analysis.bins)
            .zip(&self.requirements.bin_counts)
            .enumerate()
        {
            let eligible = *expected_count > 0;
            if row.bin_id != bin.bin_id
                || row.lower_um.to_bits() != bin.lower_um.to_bits()
                || row.upper_um.to_bits() != bin.upper_um.to_bits()
                || row.upper_inclusive != (index + 1 == self.analysis.bins.len())
                || row.pair_count != *expected_count
                || row.inference_eligible != eligible
                || row.observed.is_some() != eligible
                || row.lower.is_some() != eligible
                || row.upper.is_some() != eligible
                || row
                    .observed
                    .is_some_and(|value| !value.is_finite() || value < 0.0)
                || row
                    .lower
                    .is_some_and(|value| !value.is_finite() || value < 0.0)
                || row
                    .upper
                    .is_some_and(|value| !value.is_finite() || value < 0.0)
                || matches!((row.lower, row.upper), (Some(lower), Some(upper)) if lower > upper)
            {
                return Err(invalid("decoded embedding envelope bin differs"));
            }
        }
        Ok(())
    }

    fn execute(&self) -> Result<Output, NodeError> {
        let result = test_embedding_spatial_dependence(self.analysis.clone())
            .map_err(NodeError::execution)?;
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
    curve_function: String,
    permutation_policy: String,
    feature_names: Vec<String>,
    object_count: u32,
    stratum_count: u32,
    permutations: u32,
    alpha: f64,
    seed: u64,
    pair_visits: u64,
    p_global: f64,
    erl_depth: f64,
    critical_depth: f64,
    curve: Vec<CurveRow>,
}

impl Output {
    fn from_result(
        input_sha256: String,
        bins_sha256: String,
        result: EmbeddingSpatialDependenceResult,
    ) -> Self {
        Self {
            input_sha256,
            bins_sha256,
            format: result.format.into(),
            version: result.version,
            coordinate_unit: result.coordinate_unit.into(),
            curve_function: curve_name(result.curve_function).into(),
            permutation_policy: result.permutation_policy.into(),
            feature_names: result.feature_names,
            object_count: result.object_count,
            stratum_count: result.stratum_count,
            permutations: result.permutations,
            alpha: result.alpha,
            seed: result.seed,
            pair_visits: result.pair_visits,
            p_global: result.p_global,
            erl_depth: result.erl_depth,
            critical_depth: result.critical_depth,
            curve: result
                .curve
                .into_iter()
                .map(|row| CurveRow {
                    bin_id: row.bin_id,
                    lower_um: row.lower_um,
                    upper_um: row.upper_um,
                    upper_inclusive: row.upper_inclusive,
                    pair_count: row.pair_count,
                    observed: row.observed,
                    lower: row.lower,
                    upper: row.upper,
                    inference_eligible: row.inference_eligible,
                })
                .collect(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CurveRow {
    bin_id: String,
    lower_um: f64,
    upper_um: f64,
    upper_inclusive: bool,
    pair_count: u64,
    observed: Option<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
    inference_eligible: bool,
}

fn curve_name(curve: EmbeddingSpatialCurveFunction) -> &'static str {
    match curve {
        EmbeddingSpatialCurveFunction::VectorSemivariogram => "vector_semivariogram",
    }
}
