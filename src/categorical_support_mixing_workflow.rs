use crate::workflow_codec::{invalid, invalid_owned};
use crate::workflow_node::{
    adapter_identity, declared_window_artifacts, json_artifact, verify_inputs, NodeAnalysis,
    NodeKind, TypedNode,
};
use std::io;

use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    categorical_support_mixing::{configuration_digest, CATEGORICAL_SUPPORT_SEMANTICS},
    marks::{
        CategoricalSupportMixingConfig, CategoricalSupportMixingResult, DeclaredScalarPatternInput,
        ScalarMarkId,
    },
    measurement_status_wire::name as measurement_status_name,
    ObservationWindow2D,
};

const NODE_KIND: &str = "categorical_support_mixing";
const CONFIG_KIND: &str =
    "application/vnd.marklab.categorical-support-mixing-config+json;version=1";
const RESULT_KIND: &str = "application/vnd.marklab.categorical-support-mixing+json;version=1";
const POLICY: &[u8] = b"serial;exact-physical-radius-graph;fixed-hard-labels;winner-type-pixel-support-product-sensitivity;not-class-posterior";

pub struct CategoricalSupportMixingAnalysisNode<'a> {
    node: TypedNode<CategoricalSupportMixingAnalysis<'a>>,
}

struct CategoricalSupportMixingAnalysis<'a> {
    input: &'a DeclaredScalarPatternInput<'a>,
    window: &'a ObservationWindow2D,
    categorical_mark_id: &'a ScalarMarkId,
    support_mark_id: &'a ScalarMarkId,
    config: &'a CategoricalSupportMixingConfig,
}

impl<'a> CategoricalSupportMixingAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        categorical_mark_id: &'a ScalarMarkId,
        support_mark_id: &'a ScalarMarkId,
        config: &'a CategoricalSupportMixingConfig,
    ) -> Result<Self, NodeError> {
        input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let analysis = CategoricalSupportMixingAnalysis {
            input,
            window,
            categorical_mark_id,
            support_mark_id,
            config,
        };
        let inputs = analysis.input_artifacts()?;
        let configuration_digest = inputs[3].digest();
        let node = TypedNode::register(
            project,
            id,
            NodeKind::fixed(NODE_KIND, 1, POLICY),
            analysis,
            inputs,
            configuration_digest,
            adapter_identity("categorical-support-mixing-node-v1"),
        )?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl CategoricalSupportMixingAnalysis<'_> {
    fn input_artifacts(&self) -> Result<[ArtifactRef; 4], NodeError> {
        declared_window_artifacts(self.input, self.window, |_| {
            config_artifact(
                self.input,
                self.window,
                self.categorical_mark_id,
                self.support_mark_id,
                self.config,
            )
        })
    }
}

impl NodeAnalysis for CategoricalSupportMixingAnalysis<'_> {
    type Output = CategoricalSupportMixingResult;
    type Inputs = [ArtifactRef; 4];

    fn semantic_input_artifacts(&self) -> &[marklab_project::ArtifactId] {
        self.input.semantic_artifact_ids()
    }

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        verify_inputs(inputs, self.input_artifacts()?)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        crate::marks::categorical_support_mixing(
            self.input,
            self.window,
            self.categorical_mark_id,
            self.support_mark_id,
            self.config,
        )
        .map_err(NodeError::execution)
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        validate(
            output,
            self.input,
            self.window,
            self.categorical_mark_id,
            self.support_mark_id,
            self.config,
        )
        .map_err(NodeError::encoding)?;
        crate::exact_float_json::encode(output).map_err(NodeError::encoding)
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let output = crate::exact_float_json::decode(bytes).map_err(NodeError::decode)?;
        validate(
            &output,
            self.input,
            self.window,
            self.categorical_mark_id,
            self.support_mark_id,
            self.config,
        )
        .map_err(NodeError::decode)?;
        Ok(output)
    }

    fn output_kind(&self) -> &'static str {
        RESULT_KIND
    }
}

crate::workflow_node::impl_workflow_node!(CategoricalSupportMixingAnalysisNode<'_> => CategoricalSupportMixingResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    categorical_mark_id: &'a str,
    support_mark_id: &'a str,
    radius_um: f64,
    limits: crate::marks::CategoricalSupportMixingLimits,
    logical_digest: String,
}

fn config_artifact(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    categorical_mark_id: &ScalarMarkId,
    support_mark_id: &ScalarMarkId,
    config: &CategoricalSupportMixingConfig,
) -> Result<ArtifactRef, NodeError> {
    let digest = configuration_digest(input, window, categorical_mark_id, support_mark_id, config)
        .map_err(NodeError::input)?;
    json_artifact(
        CONFIG_KIND,
        &ConfigArtifact {
            categorical_mark_id: categorical_mark_id.as_str(),
            support_mark_id: support_mark_id.as_str(),
            radius_um: config.radius_um(),
            limits: config.limits(),
            logical_digest: digest.to_string(),
        },
    )
}

fn validate(
    result: &CategoricalSupportMixingResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    categorical_mark_id: &ScalarMarkId,
    support_mark_id: &ScalarMarkId,
    config: &CategoricalSupportMixingConfig,
) -> io::Result<()> {
    let table = input
        .mark_table()
        .ok_or_else(|| invalid("typed MarkTable is absent"))?;
    let levels = table
        .categorical_levels(categorical_mark_id)
        .ok_or_else(|| invalid("categorical levels are absent"))?;
    let categorical_status = table
        .measurement_status(categorical_mark_id)
        .ok_or_else(|| invalid("categorical measurement status is absent"))?;
    let support_status = table
        .measurement_status(support_mark_id)
        .ok_or_else(|| invalid("support measurement status is absent"))?;
    let expected =
        configuration_digest(input, window, categorical_mark_id, support_mark_id, config)
            .map_err(invalid_owned)?;
    let matrix_len = levels
        .len()
        .checked_mul(levels.len())
        .ok_or_else(|| invalid("matrix size overflow"))?;
    if result.case_id != input.pattern().meta.case_id
        || result.timepoint != input.pattern().meta.timepoint
        || result.categorical_mark_id != categorical_mark_id.as_str()
        || result.support_mark_id != support_mark_id.as_str()
        || result.categorical_measurement_status != measurement_status_name(categorical_status)
        || result.support_measurement_status != measurement_status_name(support_status)
        || result.coordinate_frame_id != input.coordinate_frame_id().as_str()
        || result.window_digest != window.descriptor().logical_digest.to_string()
        || result.radius_um.to_bits() != config.radius_um().to_bits()
        || result.class_ids != levels
        || result.support_semantics != CATEGORICAL_SUPPORT_SEMANTICS
        || result.configuration_digest != expected.to_string()
        || !marklab_core::backend::is_sha256(&result.graph_digest)
        || result.point_count != input.pattern().len()
        || result.directed_pair_visits == 0
        || result.directed_pair_visits > config.limits().maximum_pair_visits
        || result.matrix.len() != matrix_len
        || !result.total_support_weighted_pair_mass.is_finite()
        || result.total_support_weighted_pair_mass < 0.0
        || result.total_support_weighted_pair_mass > result.directed_pair_visits as f64
        || result.total_support_retention_fraction.to_bits()
            != (result.total_support_weighted_pair_mass / result.directed_pair_visits as f64)
                .to_bits()
        || result.total_support_retention_fraction > 1.0
        || result.estimated_storage_bytes > config.limits().maximum_retained_bytes
        || result.limits != config.limits()
    {
        return Err(invalid(
            "categorical support mixing does not match its request",
        ));
    }
    let mut hard_count = 0_usize;
    let mut support_mass = marklab_numerics::summation::NeumaierSum::new();
    for (index, cell) in result.matrix.iter().enumerate() {
        let source = index / levels.len();
        let target = index % levels.len();
        let expected_mean = (cell.hard_directed_pair_count > 0)
            .then_some(cell.support_weighted_pair_mass / cell.hard_directed_pair_count as f64);
        if cell.source_class_index != source
            || cell.target_class_index != target
            || cell.source_class_id != levels[source]
            || cell.target_class_id != levels[target]
            || cell.hard_directed_pair_count > result.directed_pair_visits
            || cell.hard_directed_pair_fraction.to_bits()
                != (cell.hard_directed_pair_count as f64 / result.directed_pair_visits as f64)
                    .to_bits()
            || !cell.support_weighted_pair_mass.is_finite()
            || cell.support_weighted_pair_mass < 0.0
            || cell.support_weighted_pair_mass > cell.hard_directed_pair_count as f64
            || cell.support_weighted_pair_fraction.to_bits()
                != (cell.support_weighted_pair_mass / result.directed_pair_visits as f64).to_bits()
            || cell.mean_pair_support.map(f64::to_bits) != expected_mean.map(f64::to_bits)
        {
            return Err(invalid("categorical support-mixing matrix cell is invalid"));
        }
        hard_count = hard_count
            .checked_add(cell.hard_directed_pair_count)
            .ok_or_else(|| invalid("hard pair-count sum overflow"))?;
        support_mass.add(cell.support_weighted_pair_mass);
    }
    if hard_count != result.directed_pair_visits
        || support_mass.total().to_bits() != result.total_support_weighted_pair_mass.to_bits()
    {
        return Err(invalid(
            "categorical support-mixing matrix totals are invalid",
        ));
    }
    Ok(())
}
