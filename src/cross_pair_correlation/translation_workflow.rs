use crate::result_vocabulary::EdgeCorrection;
use crate::workflow_codec::invalid;
use crate::workflow_node::{
    adapter_identity, json_artifact, nonnegative_finite, NodeAnalysis, NodeKind, TypedNode,
};
use std::io;

use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{marks::DeclaredScalarPatternInput, ObservationWindow2D};

use super::{
    translation::{configuration_digest, TranslationCategoricalCrossPairCorrelationConfig},
    translation_categorical_cross_pair_correlation,
    workflow::{input_artifacts, validate_shared, SharedFields, SharedPoint},
    TranslationCategoricalCrossPairCorrelationResult,
};

const CONFIG_KIND: &str =
    "application/vnd.marklab.translation-categorical-cross-g-config+json;version=1";
const RESULT_KIND: &str =
    "application/vnd.marklab.translation-categorical-cross-g-result+json;version=1";
const POLICY: &[u8] = b"serial;retained-directed-pairs;exact-polygon-translation-overlap;epanechnikov;complete-row-random-labeling;erl";

pub struct TranslationCategoricalCrossPairCorrelationAnalysisNode<'a> {
    node: TypedNode<TranslationCategoricalCrossPairCorrelationAnalysis<'a>>,
}

struct TranslationCategoricalCrossPairCorrelationAnalysis<'a> {
    input: &'a DeclaredScalarPatternInput<'a>,
    window: &'a ObservationWindow2D,
    config: &'a TranslationCategoricalCrossPairCorrelationConfig,
}

impl<'a> TranslationCategoricalCrossPairCorrelationAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a TranslationCategoricalCrossPairCorrelationConfig,
    ) -> Result<Self, NodeError> {
        Self::new_with_implementation_identity(
            project,
            id,
            input,
            window,
            config,
            adapter_identity(&format!(
                "translation-categorical-cross-g-node-v4;{}",
                crate::common::GEO_IDENTITY
            )),
            Vec::new(),
        )
    }

    pub(crate) fn new_with_implementation_identity(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a TranslationCategoricalCrossPairCorrelationConfig,
        implementation_identity: String,
        source_artifacts: Vec<ArtifactRef>,
    ) -> Result<Self, NodeError> {
        input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let mut inputs = input_artifacts(input, window, config_artifact(config)?)?.to_vec();
        let configuration_digest = inputs[3].digest();
        inputs.extend(source_artifacts);
        let analysis = TranslationCategoricalCrossPairCorrelationAnalysis {
            input,
            window,
            config,
        };
        let node = TypedNode::register(
            project,
            id,
            NodeKind::fixed("translation_categorical_cross_pair_correlation", 1, POLICY),
            analysis,
            inputs,
            configuration_digest,
            implementation_identity,
        )?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl NodeAnalysis for TranslationCategoricalCrossPairCorrelationAnalysis<'_> {
    type Output = TranslationCategoricalCrossPairCorrelationResult;
    type Inputs = Vec<ArtifactRef>;

    fn semantic_input_artifacts(&self) -> &[marklab_project::ArtifactId] {
        self.input.semantic_artifact_ids()
    }
    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        let current = input_artifacts(self.input, self.window, config_artifact(self.config)?)?;
        crate::workflow_node::verify_inputs(&inputs[..4], current)
    }
    fn execute(&self) -> Result<Self::Output, NodeError> {
        translation_categorical_cross_pair_correlation(self.input, self.window, self.config)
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

crate::workflow_node::impl_workflow_node!(TranslationCategoricalCrossPairCorrelationAnalysisNode<'_> => TranslationCategoricalCrossPairCorrelationResult);

pub(crate) fn encode_result(
    output: &TranslationCategoricalCrossPairCorrelationResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &TranslationCategoricalCrossPairCorrelationConfig,
) -> io::Result<Box<[u8]>> {
    validate(output, input, window, config)?;
    serde_json::to_vec_pretty(output)
        .map(Vec::into_boxed_slice)
        .map_err(io::Error::other)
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
    categorical_limits: [usize; 5],
    translation_limits: crate::spatial::TranslationSpatialLimits,
    logical_digest: String,
}

fn config_artifact(
    config: &TranslationCategoricalCrossPairCorrelationConfig,
) -> Result<ArtifactRef, NodeError> {
    let base = config.base();
    json_artifact(
        CONFIG_KIND,
        &ConfigArtifact {
            radii_um: base.radii_um(),
            bandwidth_um: base.bandwidth_um(),
            source_level: base.source_level(),
            target_level: base.target_level(),
            permutations: base.permutations(),
            seed: base.seed(),
            alpha: base.alpha(),
            categorical_limits: [
                base.limits().maximum_points,
                base.limits().maximum_radii,
                base.limits().maximum_directed_pairs,
                base.limits().maximum_permutation_pair_evaluations,
                base.limits().maximum_retained_bytes,
            ],
            translation_limits: config.translation_limits(),
            logical_digest: configuration_digest(config).to_string(),
        },
    )
}

fn validate(
    result: &TranslationCategoricalCrossPairCorrelationResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &TranslationCategoricalCrossPairCorrelationConfig,
) -> io::Result<()> {
    let messages = [
        "translation cross-g identity differs",
        "translation cross-g curve differs",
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
            directed_pair_count: result.retained_directed_pair_count,
            inference: &result.inference,
        },
        result.curve.iter().map(|point| SharedPoint {
            radius_um: point.radius_um,
            status: point.status,
            directed_pairs: point.directed_source_target_pairs_in_support,
            weighted_sum: point.translation_weighted_kernel_sum,
            cross_g: point.cross_g,
            theoretical_cross_g: point.theoretical_cross_g,
            inference_eligible: point.inference_eligible,
            bounds: [point.lower_cross_g, point.upper_cross_g],
        }),
        (input, window, config.base()),
        messages,
    )?;
    if result.edge_correction != EdgeCorrection::Translation
        || result.configuration_digest != configuration_digest(config).to_string()
        || result.estimated_storage_bytes > config.translation_limits().maximum_retained_bytes
    {
        return Err(invalid(messages[0]));
    }
    if result.curve.iter().any(|point| {
        point.overlap_evaluations != point.directed_source_target_pairs_in_support
            || !nonnegative_finite(point.translation_overlap_area_sum_um2)
    }) {
        return Err(invalid(messages[1]));
    }
    Ok(())
}
