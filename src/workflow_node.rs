use std::{borrow::Cow, io};

use marklab_project::{ArtifactId, ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{CacheKeyMaterial, NodeError, NodeId, NodeSpec, WorkflowNode};

use crate::{
    geom::window::ObservationWindow2D,
    mark_curve_wire::Stored,
    marked_workflow::pattern_artifact,
    observation_window_artifact::{frame_bound_window_artifact, full_window_artifact},
    scalar_mark::{DeclaredScalarPatternInput, MarkTable},
    spatial::ClassicalWindowSummary,
    workflow_codec::invalid,
    Pattern,
};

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

pub(crate) struct TypedNode<A: NodeAnalysis> {
    pub(crate) spec: NodeSpec,
    pub(crate) analysis: A,
    pub(crate) inputs: A::Inputs,
    pub(crate) configuration_digest: ContentDigest,
    pub(crate) execution_policy: Cow<'static, [u8]>,
    pub(crate) implementation_identity: String,
}

pub(crate) struct NodeKind {
    pub(crate) kind: &'static str,
    pub(crate) version: u32,
    pub(crate) execution_policy: Cow<'static, [u8]>,
}

impl NodeKind {
    pub(crate) const fn fixed(kind: &'static str, version: u32, policy: &'static [u8]) -> Self {
        Self {
            kind,
            version,
            execution_policy: Cow::Borrowed(policy),
        }
    }
}

impl<A: NodeAnalysis> TypedNode<A> {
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

pub(crate) fn verify_input(
    inputs: &[ArtifactRef],
    index: usize,
    current: &ArtifactRef,
) -> Result<(), NodeError> {
    inputs[index]
        .verify_identity(current.digest(), current.byte_len())
        .map_err(NodeError::input)
}

pub(crate) fn verify_inputs(
    inputs: &[ArtifactRef],
    current: impl IntoIterator<Item = ArtifactRef>,
) -> Result<(), NodeError> {
    for (index, (_, current)) in inputs.iter().zip(current).enumerate() {
        verify_input(inputs, index, &current)?;
    }
    Ok(())
}

/// Pattern, declared marks, frame-bound window and configuration, in node input order.
pub(crate) fn declared_window_artifacts(
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: impl FnOnce() -> Result<ArtifactRef, NodeError>,
) -> Result<[ArtifactRef; 4], NodeError> {
    Ok([
        pattern_artifact(input.pattern())?,
        input.declared_artifact_ref().map_err(NodeError::input)?,
        frame_bound_window_artifact(window)?,
        config()?,
    ])
}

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

/// The configuration depends on the marks digest, so derive both before verifying the group.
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

pub(crate) fn json_artifact(
    kind: &str,
    value: &impl serde::Serialize,
) -> Result<ArtifactRef, NodeError> {
    let encoded = serde_json::to_vec(value).map_err(NodeError::input)?;
    ArtifactRef::from_bytes(kind, &encoded).map_err(NodeError::input)
}

pub(crate) fn pretty_json(output: &impl serde::Serialize) -> Result<Box<[u8]>, NodeError> {
    serde_json::to_vec_pretty(output)
        .map(Vec::into_boxed_slice)
        .map_err(NodeError::encoding)
}

pub(crate) trait MarkCurveEstimator {
    type Curve: Stored<Wire: serde::Serialize + serde::de::DeserializeOwned>;
    const KIND: NodeKind;
    const IMPLEMENTATION: &'static str;
    const RESULT_KIND: &'static str;

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError>;
    fn analyze(&self) -> Result<Self::Curve, NodeError>;
    fn validate(result: &Self::Curve) -> io::Result<()>;
    fn validate_binding(&self, table: &MarkTable, result: &Self::Curve) -> Result<(), NodeError>;

    fn encode(result: &Self::Curve) -> Result<Box<[u8]>, NodeError> {
        Self::validate(result).map_err(NodeError::encoding)?;
        pretty_json(&result.store())
    }
}

pub(crate) fn nonnegative_finite(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// Count of inference-eligible points this point adds, after checking its envelope.
pub(crate) fn validate_envelope(
    eligible: bool,
    observed: Option<f64>,
    [lower, upper]: [Option<f64>; 2],
    in_range: fn(f64) -> bool,
    invalid_envelope: &str,
    ineligible_envelope: &str,
) -> io::Result<usize> {
    if eligible {
        if observed.is_none()
            || !lower.is_some_and(in_range)
            || !upper.is_some_and(in_range)
            || lower > upper
        {
            return Err(invalid(invalid_envelope));
        }
        Ok(1)
    } else if lower.is_some() || upper.is_some() {
        Err(invalid(ineligible_envelope))
    } else {
        Ok(0)
    }
}

pub(crate) fn window_matches(
    summary: &ClassicalWindowSummary,
    window: &ObservationWindow2D,
) -> bool {
    let descriptor = window.descriptor();
    summary.logical_digest == descriptor.logical_digest.to_string()
        && summary.area_um2.to_bits() == descriptor.area_um2.to_bits()
        && summary.perimeter_um.to_bits() == descriptor.perimeter_um.to_bits()
}

pub(crate) fn radii_match(observed: impl ExactSizeIterator<Item = f64>, requested: &[f64]) -> bool {
    observed.len() == requested.len()
        && observed
            .zip(requested)
            .all(|(observed, requested)| observed.to_bits() == requested.to_bits())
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
        let inputs = declared_window_artifacts(self.input, self.window, || self.config_artifact())?;
        let digest = inputs[3].digest();
        TypedNode::register(
            project,
            id,
            Self::KIND,
            self,
            inputs,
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
        let table = self
            .input
            .mark_table()
            .ok_or_else(|| NodeError::decode(invalid("typed MarkTable is absent")))?;
        self.validate_binding(table, &result)?;
        Ok(result)
    }

    fn output_kind(&self) -> &'static str {
        Self::RESULT_KIND
    }
}

/// Pattern, full observation window and configuration must be the first three inputs in that
/// order.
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

pub(crate) struct PatternWindowAnalysis<'a, C> {
    pattern: &'a Pattern,
    window: &'a ObservationWindow2D,
    config: &'a C,
}

impl<'a, C: PatternWindowEstimator> PatternWindowAnalysis<'a, C> {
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
