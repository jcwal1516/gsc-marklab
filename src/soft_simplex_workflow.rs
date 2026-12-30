use std::io;

use marklab_project::{ArtifactId, ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{NodeError, NodeId};
use serde::{de::DeserializeOwned, Serialize};

use crate::{
    marks::{DeclaredScalarPatternInput, ScalarMarkId},
    workflow_node::{
        adapter_identity, declared_window_artifacts, pretty_json, verify_inputs, NodeAnalysis,
        NodeKind, TypedNode,
    },
    ObservationWindow2D,
};

pub(crate) trait SoftSimplexEstimator {
    type Output: Serialize + DeserializeOwned;
    const KIND: NodeKind;
    const IMPLEMENTATION: &'static str;
    const RESULT_KIND: &'static str;

    fn config_artifact(
        &self,
        declared_digest: ContentDigest,
        window: &ObservationWindow2D,
        mark_id: &ScalarMarkId,
    ) -> Result<ArtifactRef, NodeError>;
    fn analyze(
        &self,
        input: &DeclaredScalarPatternInput<'_>,
        window: &ObservationWindow2D,
        mark_id: &ScalarMarkId,
    ) -> Result<Self::Output, NodeError>;
    fn validate(
        &self,
        result: &Self::Output,
        input: &DeclaredScalarPatternInput<'_>,
        window: &ObservationWindow2D,
        mark_id: &ScalarMarkId,
    ) -> io::Result<()>;
}

pub(crate) struct SoftSimplexAnalysis<'a, C> {
    pub(crate) input: &'a DeclaredScalarPatternInput<'a>,
    pub(crate) window: &'a ObservationWindow2D,
    pub(crate) mark_id: &'a ScalarMarkId,
    pub(crate) config: &'a C,
}

impl<C: SoftSimplexEstimator> SoftSimplexAnalysis<'_, C> {
    pub(crate) fn register(
        self,
        project: &mut MarklabProject,
        id: NodeId,
    ) -> Result<TypedNode<Self>, NodeError> {
        self.input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let inputs = self.input_artifacts()?;
        let configuration_digest = inputs[3].digest();
        TypedNode::register(
            project,
            id,
            C::KIND,
            self,
            inputs,
            configuration_digest,
            adapter_identity(C::IMPLEMENTATION),
        )
    }

    fn input_artifacts(&self) -> Result<[ArtifactRef; 4], NodeError> {
        declared_window_artifacts(self.input, self.window, |declared| {
            self.config
                .config_artifact(declared, self.window, self.mark_id)
        })
    }
}

impl<C: SoftSimplexEstimator> NodeAnalysis for SoftSimplexAnalysis<'_, C> {
    type Output = C::Output;
    type Inputs = [ArtifactRef; 4];

    fn semantic_input_artifacts(&self) -> &[ArtifactId] {
        self.input.semantic_artifact_ids()
    }

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        verify_inputs(inputs, self.input_artifacts()?)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        self.config.analyze(self.input, self.window, self.mark_id)
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        self.config
            .validate(output, self.input, self.window, self.mark_id)
            .map_err(NodeError::encoding)?;
        pretty_json(output)
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let output = serde_json::from_slice(bytes).map_err(NodeError::decode)?;
        self.config
            .validate(&output, self.input, self.window, self.mark_id)
            .map_err(NodeError::decode)?;
        Ok(output)
    }

    fn output_kind(&self) -> &'static str {
        C::RESULT_KIND
    }
}
