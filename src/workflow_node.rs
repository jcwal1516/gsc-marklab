//! Shared lifecycle for the crate's typed scientific workflow adapters.

use std::borrow::Cow;

use marklab_project::{ArtifactId, ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{CacheKeyMaterial, NodeError, NodeId, NodeSpec, WorkflowNode};

use crate::{
    geom::window::ObservationWindow2D,
    mark_curve_wire::Stored,
    marked_workflow::pattern_artifact,
    observation_window_artifact::{frame_bound_window_artifact, full_window_artifact},
    scalar_mark::{DeclaredScalarPatternInput, MarkTable},
    Pattern,
};

/// Model-specific work; codecs and input validation remain with the analysis.
pub(crate) trait NodeAnalysis {
    type Output;
    type Inputs: AsRef<[ArtifactRef]>;

    fn semantic_input_artifacts(&self) -> &[ArtifactId] {
        &[]
    }

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError>;
    fn execute(&self) -> Result<Self::Output, NodeError>;
    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError>;
    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError>;
    fn output_kind(&self) -> &'static str;
}

/// Own the ordered references and exact cache identity without imposing codec bounds.
pub(crate) struct TypedNode<A: NodeAnalysis> {
    pub(crate) spec: NodeSpec,
    pub(crate) analysis: A,
    pub(crate) inputs: A::Inputs,
    pub(crate) configuration_digest: ContentDigest,
    pub(crate) execution_policy: Cow<'static, [u8]>,
    pub(crate) implementation_identity: String,
}

/// Graph kind, graph version and execution policy of one node kind.
pub(crate) struct NodeKind {
    pub(crate) kind: &'static str,
    pub(crate) version: u32,
    pub(crate) execution_policy: Cow<'static, [u8]>,
}

impl NodeKind {
    /// A node kind whose execution policy is fixed when the crate is built.
    pub(crate) const fn fixed(kind: &'static str, version: u32, policy: &'static [u8]) -> Self {
        Self {
            kind,
            version,
            execution_policy: Cow::Borrowed(policy),
        }
    }
}

impl<A: NodeAnalysis> TypedNode<A> {
    /// Register the ordered inputs with the project, then bind the analysis as a node of `kind`.
    pub(crate) fn register(
        project: &mut MarklabProject,
        id: NodeId,
        kind: NodeKind,
        analysis: A,
        inputs: A::Inputs,
        configuration_digest: ContentDigest,
        implementation_identity: String,
    ) -> Result<Self, NodeError> {
        for artifact in inputs.as_ref() {
            project
                .register_reference(artifact.clone())
                .map_err(NodeError::input)?;
        }
        let spec =
            NodeSpec::new(id, kind.kind, kind.version, Vec::new()).map_err(NodeError::input)?;
        Ok(Self {
            spec,
            analysis,
            inputs,
            configuration_digest,
            execution_policy: kind.execution_policy,
            implementation_identity,
        })
    }

    pub(crate) fn spec(&self) -> &NodeSpec {
        &self.spec
    }
}

/// Implementation identity of one adapter revision in this crate version.
pub(crate) fn adapter_identity(revision: &str) -> String {
    format!("marklab/{};adapter={revision}", env!("CARGO_PKG_VERSION"))
}

impl<A: NodeAnalysis> WorkflowNode for TypedNode<A> {
    type Output = A::Output;

    fn spec(&self) -> &NodeSpec {
        &self.spec
    }

    fn input_artifacts(&self) -> &[ArtifactRef] {
        self.inputs.as_ref()
    }

    fn semantic_input_artifacts(&self) -> &[ArtifactId] {
        self.analysis.semantic_input_artifacts()
    }

    fn verify_input_content(&self) -> Result<(), NodeError> {
        self.analysis.verify_input_content(self.inputs.as_ref())
    }

    fn cache_key_material(&self) -> CacheKeyMaterial<'_> {
        CacheKeyMaterial {
            configuration_digest: self.configuration_digest,
            execution_policy: &self.execution_policy,
            implementation_identity: &self.implementation_identity,
        }
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        self.analysis.execute()
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        self.analysis.encode_output(output)
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        self.analysis.decode_output(bytes)
    }

    fn output_kind(&self) -> &'static str {
        self.analysis.output_kind()
    }
}

/// Check one recomputed reference at the analysis's existing verification point.
pub(crate) fn verify_input(
    inputs: &[ArtifactRef],
    index: usize,
    current: &ArtifactRef,
) -> Result<(), NodeError> {
    inputs[index]
        .verify_identity(current.digest(), current.byte_len())
        .map_err(NodeError::input)
}

/// Preserve the adapters that recompute a complete input group before checking it.
pub(crate) fn verify_inputs(
    inputs: &[ArtifactRef],
    current: impl IntoIterator<Item = ArtifactRef>,
) -> Result<(), NodeError> {
    for (index, (_, current)) in inputs.iter().zip(current).enumerate() {
        verify_input(inputs, index, &current)?;
    }
    Ok(())
}

/// Recompute and check the pattern, declared marks, frame-bound window and configuration of a
/// declared-input node one at a time, in that order.
pub(crate) fn verify_declared_window_inputs(
    inputs: &[ArtifactRef],
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: impl FnOnce() -> Result<ArtifactRef, NodeError>,
) -> Result<(), NodeError> {
    verify_input(inputs, 0, &pattern_artifact(input.pattern())?)?;
    let declared = input.declared_artifact_ref().map_err(NodeError::input)?;
    verify_input(inputs, 1, &declared)?;
    verify_input(inputs, 2, &frame_bound_window_artifact(window)?)?;
    verify_input(inputs, 3, &config()?)
}

/// Recompute the declared marks, the configuration bound to their digest, the pattern and the
/// frame-bound window of a declared-input node, then check them as one group.
pub(crate) fn verify_declared_window_group(
    inputs: &[ArtifactRef],
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: impl FnOnce(ContentDigest) -> Result<ArtifactRef, NodeError>,
) -> Result<(), NodeError> {
    let declared = input.declared_artifact_ref().map_err(NodeError::input)?;
    let config = config(declared.digest())?;
    let current = [
        pattern_artifact(input.pattern())?,
        declared,
        frame_bound_window_artifact(window)?,
        config,
    ];
    verify_inputs(inputs, current)
}

/// Pretty JSON bytes of a node output that has already been validated.
pub(crate) fn pretty_json(output: &impl serde::Serialize) -> Result<Box<[u8]>, NodeError> {
    serde_json::to_vec_pretty(output)
        .map(Vec::into_boxed_slice)
        .map_err(NodeError::encoding)
}

/// Four random-labeling curves share the same inputs and stored-result protocol.
/// Each estimator checks its decoded curve against the original marks and controls.
pub(crate) trait MarkCurveEstimator {
    type Curve: Stored<Wire: serde::Serialize + serde::de::DeserializeOwned>;
    const KIND: NodeKind;
    const IMPLEMENTATION: &'static str;
    const RESULT_KIND: &'static str;

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError>;
    fn analyze(&self) -> Result<Self::Curve, NodeError>;
    fn validate(result: &Self::Curve) -> std::io::Result<()>;
    fn validate_binding(&self, table: &MarkTable, result: &Self::Curve) -> Result<(), NodeError>;

    fn encode(result: &Self::Curve) -> Result<Box<[u8]>, NodeError> {
        Self::validate(result).map_err(NodeError::encoding)?;
        pretty_json(&result.store())
    }
}

pub(crate) struct MarkCurve<'a, C> {
    pub(crate) input: &'a DeclaredScalarPatternInput<'a>,
    pub(crate) window: &'a ObservationWindow2D,
    pub(crate) config: &'a C,
}

impl<C> MarkCurve<'_, C>
where
    Self: MarkCurveEstimator,
{
    pub(crate) fn register(
        self,
        project: &mut MarklabProject,
        id: NodeId,
    ) -> Result<TypedNode<Self>, NodeError> {
        self.input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let pattern = pattern_artifact(self.input.pattern())?;
        let declared = self
            .input
            .declared_artifact_ref()
            .map_err(NodeError::input)?;
        let window = frame_bound_window_artifact(self.window)?;
        let config = self.config_artifact()?;
        let digest = config.digest();
        TypedNode::register(
            project,
            id,
            Self::KIND,
            self,
            [pattern, declared, window, config],
            digest,
            adapter_identity(Self::IMPLEMENTATION),
        )
    }
}

impl<C> NodeAnalysis for MarkCurve<'_, C>
where
    Self: MarkCurveEstimator,
{
    type Output = <Self as MarkCurveEstimator>::Curve;
    type Inputs = [ArtifactRef; 4];

    fn semantic_input_artifacts(&self) -> &[ArtifactId] {
        self.input.semantic_artifact_ids()
    }

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        verify_declared_window_inputs(inputs, self.input, self.window, || self.config_artifact())
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        self.analyze()
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        Self::encode(output)
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let wire = serde_json::from_slice(bytes).map_err(NodeError::decode)?;
        let result = Self::Output::load(wire).map_err(NodeError::decode)?;
        Self::validate(&result).map_err(NodeError::decode)?;
        let table = self.input.mark_table().ok_or_else(|| {
            NodeError::decode(crate::workflow_codec::invalid("typed MarkTable is absent"))
        })?;
        self.validate_binding(table, &result)?;
        Ok(result)
    }

    fn output_kind(&self) -> &'static str {
        Self::RESULT_KIND
    }
}

/// Configuration of an estimator that analyses one pattern in one observation window.
///
/// [`PatternWindowAnalysis`] binds the pattern, the full window and this configuration as the
/// node's first three ordered inputs; the implementation supplies the identities and codec.
pub(crate) trait PatternWindowEstimator {
    type Output;
    const NODE_KIND: &'static str;
    const RESULT_KIND: &'static str;
    const EXECUTION_POLICY: &'static [u8];

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError>;
    fn analyze(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<Self::Output, NodeError>;
    fn encode(output: &Self::Output) -> crate::errors::Result<String>;
    fn decode(text: &str) -> crate::errors::Result<Self::Output>;
}

/// Generic analysis behind the pattern-window-configuration nodes.
pub(crate) struct PatternWindowAnalysis<'a, C> {
    pattern: &'a Pattern,
    window: &'a ObservationWindow2D,
    config: &'a C,
}

impl<'a, C: PatternWindowEstimator> PatternWindowAnalysis<'a, C> {
    /// Register the pattern, window, configuration and source identities and build the node.
    pub(crate) fn node(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a C,
        implementation_identity: String,
        source_artifacts: Vec<ArtifactRef>,
    ) -> Result<TypedNode<Self>, NodeError> {
        let pattern_ref = pattern_artifact(pattern)?;
        let window_ref = full_window_artifact(window)?;
        let config_ref = config.config_artifact()?;
        let spec = NodeSpec::new(id, C::NODE_KIND, 1, Vec::new()).map_err(NodeError::input)?;
        let mut inputs = vec![pattern_ref, window_ref, config_ref.clone()];
        inputs.extend(source_artifacts);
        for artifact in &inputs {
            project
                .register_reference(artifact.clone())
                .map_err(NodeError::input)?;
        }
        Ok(TypedNode {
            spec,
            analysis: Self {
                pattern,
                window,
                config,
            },
            inputs,
            configuration_digest: config_ref.digest(),
            execution_policy: Cow::Borrowed(C::EXECUTION_POLICY),
            implementation_identity,
        })
    }
}

impl<C: PatternWindowEstimator> NodeAnalysis for PatternWindowAnalysis<'_, C> {
    type Output = C::Output;
    type Inputs = Vec<ArtifactRef>;

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        verify_input(inputs, 0, &pattern_artifact(self.pattern)?)?;
        verify_input(inputs, 1, &full_window_artifact(self.window)?)?;
        verify_input(inputs, 2, &self.config.config_artifact()?)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        self.config.analyze(self.pattern, self.window)
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        C::encode(output)
            .map(String::into_bytes)
            .map(Vec::into_boxed_slice)
            .map_err(NodeError::encoding)
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let text = std::str::from_utf8(bytes).map_err(NodeError::decode)?;
        C::decode(text).map_err(NodeError::decode)
    }

    fn output_kind(&self) -> &'static str {
        C::RESULT_KIND
    }
}

/// Preserve named public wrappers without exposing the private analysis types.
macro_rules! impl_workflow_node {
    ($node:ty => $output:ty) => {
        impl marklab_workflow::WorkflowNode for $node {
            type Output = $output;

            fn spec(&self) -> &marklab_workflow::NodeSpec {
                marklab_workflow::WorkflowNode::spec(&self.node)
            }

            fn input_artifacts(&self) -> &[marklab_project::ArtifactRef] {
                marklab_workflow::WorkflowNode::input_artifacts(&self.node)
            }

            fn semantic_input_artifacts(&self) -> &[marklab_project::ArtifactId] {
                marklab_workflow::WorkflowNode::semantic_input_artifacts(&self.node)
            }

            fn verify_input_content(&self) -> Result<(), marklab_workflow::NodeError> {
                marklab_workflow::WorkflowNode::verify_input_content(&self.node)
            }

            fn cache_key_material(&self) -> marklab_workflow::CacheKeyMaterial<'_> {
                marklab_workflow::WorkflowNode::cache_key_material(&self.node)
            }

            fn execute(&self) -> Result<Self::Output, marklab_workflow::NodeError> {
                marklab_workflow::WorkflowNode::execute(&self.node)
            }

            fn encode_output(
                &self,
                output: &Self::Output,
            ) -> Result<Box<[u8]>, marklab_workflow::NodeError> {
                marklab_workflow::WorkflowNode::encode_output(&self.node, output)
            }

            fn decode_output(
                &self,
                bytes: &[u8],
            ) -> Result<Self::Output, marklab_workflow::NodeError> {
                marklab_workflow::WorkflowNode::decode_output(&self.node, bytes)
            }

            fn output_kind(&self) -> &'static str {
                marklab_workflow::WorkflowNode::output_kind(&self.node)
            }
        }
    };
}

pub(crate) use impl_workflow_node;
