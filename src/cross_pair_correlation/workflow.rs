use crate::result_vocabulary::{EdgeCorrection, MarkNullModel, MarkPermutationUnit};
use crate::workflow_codec::{invalid, invalid_owned};
use crate::workflow_node::{
    adapter_identity, json_artifact, nonnegative_finite, NodeAnalysis, NodeKind, TypedNode,
};
use std::io;

use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    common::level_code,
    marked_workflow::pattern_artifact,
    marks::{DeclaredScalarPatternInput, ScalarMarkId},
    scalar_mark::COMPARTMENT_MARK_ID,
    spatial::{ClassicalWindowSummary, PairCorrelationKernel, PairCorrelationPointStatus},
    MeasurementStatus, ObservationWindow2D,
};

use super::{
    categorical_cross_pair_correlation, configuration_digest,
    CategoricalCrossPairCorrelationConfig, CategoricalCrossPairCorrelationInference,
    CategoricalCrossPairCorrelationResult,
};

const NODE_KIND: &str = "categorical_cross_pair_correlation";
const WINDOW_KIND: &str = "application/vnd.marklab.observation-window-ref;version=1";
const CONFIG_KIND: &str = "application/vnd.marklab.categorical-cross-g-config+json;version=1";
const RESULT_KIND: &str = "application/vnd.marklab.categorical-cross-g-result+json;version=2";
const POLICY: &[u8] = b"serial;retained-directed-pairs;epanechnikov;explicit-bandwidth;standard-border-radius-plus-bandwidth;complete-row-random-labeling;erl";

pub struct CategoricalCrossPairCorrelationAnalysisNode<'a> {
    node: TypedNode<CategoricalCrossPairCorrelationAnalysis<'a>>,
}

struct CategoricalCrossPairCorrelationAnalysis<'a> {
    input: &'a DeclaredScalarPatternInput<'a>,
    window: &'a ObservationWindow2D,
    config: &'a CategoricalCrossPairCorrelationConfig,
}

impl<'a> CategoricalCrossPairCorrelationAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a CategoricalCrossPairCorrelationConfig,
    ) -> Result<Self, NodeError> {
        input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let inputs = input_artifacts(input, window, config_artifact(config)?)?;
        let configuration_digest = inputs[3].digest();
        let analysis = CategoricalCrossPairCorrelationAnalysis {
            input,
            window,
            config,
        };
        let node = TypedNode::register(
            project,
            id,
            NodeKind::fixed(NODE_KIND, 1, POLICY),
            analysis,
            inputs,
            configuration_digest,
            adapter_identity("categorical-cross-g-node-v4"),
        )?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl NodeAnalysis for CategoricalCrossPairCorrelationAnalysis<'_> {
    type Output = CategoricalCrossPairCorrelationResult;
    type Inputs = [ArtifactRef; 4];

    fn semantic_input_artifacts(&self) -> &[marklab_project::ArtifactId] {
        self.input.semantic_artifact_ids()
    }
    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        let current = input_artifacts(self.input, self.window, config_artifact(self.config)?)?;
        crate::workflow_node::verify_inputs(inputs, current)
    }
    fn execute(&self) -> Result<Self::Output, NodeError> {
        categorical_cross_pair_correlation(self.input, self.window, self.config)
            .map_err(NodeError::execution)
    }
    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        encode_result(output, self.input, self.window, self.config).map_err(NodeError::encoding)
    }
    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let output = serde_json::from_slice(bytes).map_err(NodeError::decode)?;
        validate(&output, self.input, self.window, self.config).map_err(NodeError::decode)?;
        Ok(output)
    }
    fn output_kind(&self) -> &'static str {
        RESULT_KIND
    }
}

crate::workflow_node::impl_workflow_node!(CategoricalCrossPairCorrelationAnalysisNode<'_> => CategoricalCrossPairCorrelationResult);

pub(crate) fn encode_result(
    output: &CategoricalCrossPairCorrelationResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &CategoricalCrossPairCorrelationConfig,
) -> io::Result<Box<[u8]>> {
    validate(output, input, window, config)?;
    serde_json::to_vec_pretty(output)
        .map(Vec::into_boxed_slice)
        .map_err(io::Error::other)
}

pub(crate) fn input_artifacts(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: ArtifactRef,
) -> Result<[ArtifactRef; 4], NodeError> {
    Ok([
        pattern_artifact(input.pattern())?,
        input.declared_artifact_ref().map_err(NodeError::input)?,
        window_artifact(window)?,
        config,
    ])
}

#[derive(Serialize)]
struct WindowArtifact {
    digest: String,
    frame: String,
}

fn window_artifact(window: &ObservationWindow2D) -> Result<ArtifactRef, NodeError> {
    let frame = window
        .coordinate_frame_id()
        .ok_or_else(|| NodeError::input(invalid("window has no frame")))?;
    json_artifact(
        WINDOW_KIND,
        &WindowArtifact {
            digest: window.descriptor().logical_digest.to_string(),
            frame: frame.as_str().into(),
        },
    )
}

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    radii_um: &'a [f64],
    bandwidth_um: f64,
    source_level: &'a str,
    target_level: &'a str,
    permutations: usize,
    seed: u64,
    alpha: f64,
    limits: [usize; 5],
    logical_digest: String,
}

fn config_artifact(
    config: &CategoricalCrossPairCorrelationConfig,
) -> Result<ArtifactRef, NodeError> {
    json_artifact(
        CONFIG_KIND,
        &ConfigArtifact {
            radii_um: &config.radii_um,
            bandwidth_um: config.bandwidth_um,
            source_level: &config.source_level,
            target_level: &config.target_level,
            permutations: config.permutations,
            seed: config.seed,
            alpha: config.alpha,
            limits: [
                config.limits.maximum_points,
                config.limits.maximum_radii,
                config.limits.maximum_directed_pairs,
                config.limits.maximum_permutation_pair_evaluations,
                config.limits.maximum_retained_bytes,
            ],
            logical_digest: configuration_digest(config).to_string(),
        },
    )
}

fn validate(
    result: &CategoricalCrossPairCorrelationResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &CategoricalCrossPairCorrelationConfig,
) -> io::Result<()> {
    let messages = [
        "cross-g result does not match its cache-bound request",
        "cross-g curve is inconsistent or non-finite",
    ];
    validate_shared(
        SharedFields {
            mark_id: &result.mark_id,
            measurement_status: result.measurement_status,
            coordinate_frame_id: &result.coordinate_frame_id,
            window: &result.window,
            source_level: &result.source_level,
            target_level: &result.target_level,
            source_count: result.source_count,
            target_count: result.target_count,
            kernel: result.kernel,
            bandwidth_um: result.bandwidth_um,
            directed_pair_count: result.directed_pair_count,
            inference: &result.inference,
        },
        result.curve.iter().map(|point| SharedPoint {
            radius_um: point.radius_um,
            status: point.status,
            directed_pairs: point.directed_source_target_pairs_in_support,
            weighted_sum: point.kernel_weight_sum,
            cross_g: point.cross_g,
            theoretical_cross_g: point.theoretical_cross_g,
            inference_eligible: point.inference_eligible,
            bounds: [point.lower_cross_g, point.upper_cross_g],
        }),
        (input, window, config),
        messages,
    )?;
    if result.edge_correction != EdgeCorrection::StandardBorderRadiusPlusBandwidth
        || result.configuration_digest != configuration_digest(config).to_string()
        || result.estimated_storage_bytes > config.limits.maximum_retained_bytes
    {
        return Err(invalid(messages[0]));
    }
    if result
        .curve
        .iter()
        .any(|point| point.cross_g.is_some() && point.eligible_source_centers == 0)
    {
        return Err(invalid(messages[1]));
    }
    Ok(())
}

/// The result fields that every edge correction reports.
pub(super) struct SharedFields<'a> {
    pub(super) mark_id: &'a str,
    pub(super) measurement_status: MeasurementStatus,
    pub(super) coordinate_frame_id: &'a str,
    pub(super) window: &'a ClassicalWindowSummary,
    pub(super) source_level: &'a str,
    pub(super) target_level: &'a str,
    pub(super) source_count: usize,
    pub(super) target_count: usize,
    pub(super) kernel: PairCorrelationKernel,
    pub(super) bandwidth_um: f64,
    pub(super) directed_pair_count: usize,
    pub(super) inference: &'a CategoricalCrossPairCorrelationInference,
}

pub(super) struct SharedPoint {
    pub(super) radius_um: f64,
    pub(super) status: PairCorrelationPointStatus,
    pub(super) directed_pairs: usize,
    pub(super) weighted_sum: f64,
    pub(super) cross_g: Option<f64>,
    pub(super) theoretical_cross_g: f64,
    pub(super) inference_eligible: bool,
    pub(super) bounds: [Option<f64>; 2],
}

/// Check a result of any edge correction against its request. `messages` name a wrong identity and
/// a wrong curve.
pub(super) fn validate_shared(
    result: SharedFields<'_>,
    curve: impl ExactSizeIterator<Item = SharedPoint>,
    (input, window, config): (
        &DeclaredScalarPatternInput<'_>,
        &ObservationWindow2D,
        &CategoricalCrossPairCorrelationConfig,
    ),
    messages: [&str; 2],
) -> io::Result<()> {
    let mark_id = ScalarMarkId::new(COMPARTMENT_MARK_ID).map_err(invalid_owned)?;
    let table = input
        .mark_table()
        .ok_or_else(|| invalid("typed MarkTable is absent"))?;
    let levels = table
        .categorical_levels(&mark_id)
        .ok_or_else(|| invalid("categorical levels are absent"))?;
    let codes = table
        .categorical_values(&mark_id)
        .ok_or_else(|| invalid("categorical values are absent"))?;
    let source_code = level_code(levels, &config.source_level)
        .ok_or_else(|| invalid("source level is absent"))?;
    let target_code = level_code(levels, &config.target_level)
        .ok_or_else(|| invalid("target level is absent"))?;
    let expected_status = table
        .measurement_status(&mark_id)
        .ok_or_else(|| invalid("measurement status is absent"))?;
    let inference = result.inference;
    if result.mark_id != COMPARTMENT_MARK_ID
        || result.measurement_status != expected_status
        || result.coordinate_frame_id != input.coordinate_frame_id().as_str()
        || result.window.logical_digest != window.descriptor().logical_digest.to_string()
        || result.source_level != config.source_level
        || result.target_level != config.target_level
        || result.kernel != PairCorrelationKernel::Epanechnikov
        || result.bandwidth_um.to_bits() != config.bandwidth_um.to_bits()
        || result.source_count != codes.iter().filter(|code| **code == source_code).count()
        || result.target_count != codes.iter().filter(|code| **code == target_code).count()
        || curve.len() != config.radii_um.len()
        || inference.null_model != MarkNullModel::RandomLabeling
        || inference.permutation_unit != MarkPermutationUnit::CompleteCategoricalRow
        || inference.permutations_completed != config.permutations
        || inference.seed != config.seed
        || inference.alpha.to_bits() != config.alpha.to_bits()
        || inference.permutation_pair_evaluations
            != result
                .directed_pair_count
                .checked_mul(config.permutations)
                .ok_or_else(|| invalid("permutation work overflow"))?
    {
        return Err(invalid(messages[0]));
    }
    let mut eligible_radii = 0;
    for (point, radius) in curve.zip(&config.radii_um) {
        let zero_estimate = point.status == PairCorrelationPointStatus::NoPairsInKernelSupport
            && point.directed_pairs == 0
            && point.weighted_sum == 0.0
            && point.cross_g == Some(0.0);
        let [lower, upper] = point.bounds;
        if point.radius_um.to_bits() != radius.to_bits()
            || !nonnegative_finite(point.weighted_sum)
            || point.cross_g.is_some()
                != (point.status == PairCorrelationPointStatus::Available || zero_estimate)
            || [point.cross_g, lower, upper]
                .iter()
                .flatten()
                .any(|value| !value.is_finite())
            || point.theoretical_cross_g.to_bits() != 1.0_f64.to_bits()
            || point.inference_eligible != (lower.is_some() && upper.is_some())
        {
            return Err(invalid(messages[1]));
        }
        eligible_radii += usize::from(point.inference_eligible);
    }
    let summary = [
        inference.p_global,
        inference.erl_depth,
        inference.critical_depth,
    ];
    if summary.iter().flatten().any(|value| !value.is_finite())
        || summary.iter().any(Option::is_some) != summary.iter().all(Option::is_some)
        || inference.eligible_radius_count != eligible_radii
    {
        return Err(invalid("cross-g inference is inconsistent or non-finite"));
    }
    Ok(())
}
