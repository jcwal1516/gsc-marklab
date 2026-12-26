use crate::workflow_node::{
    adapter_identity, json_artifact, PatternWindowAnalysis, PatternWindowEstimator, TypedNode,
};
use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    edge_corrected::document::SpatialResultDocument,
    isotropic_pair_correlation::{
        analyze_isotropic_pair_correlation, isotropic_pair_correlation_configuration_digest,
        IsotropicPairCorrelationConfig, IsotropicPairCorrelationResult,
    },
    spatial::PairCorrelationKernel,
    ObservationWindow2D, Pattern,
};

const CONFIG_KIND: &str =
    "application/vnd.marklab.isotropic-pair-correlation-config+json;version=1";

pub struct IsotropicPairCorrelationAnalysisNode<'a> {
    node: TypedNode<PatternWindowAnalysis<'a, IsotropicPairCorrelationConfig>>,
}

impl<'a> IsotropicPairCorrelationAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a IsotropicPairCorrelationConfig,
    ) -> Result<Self, NodeError> {
        Self::new_with_sources(project, id, pattern, window, config, Vec::new())
    }

    pub(crate) fn new_with_sources(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a IsotropicPairCorrelationConfig,
        source_artifacts: Vec<ArtifactRef>,
    ) -> Result<Self, NodeError> {
        let node = PatternWindowAnalysis::node(
            project,
            id,
            pattern,
            window,
            config,
            adapter_identity("isotropic-pair-correlation-node-v4"),
            source_artifacts,
        )?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl PatternWindowEstimator for IsotropicPairCorrelationConfig {
    type Output = IsotropicPairCorrelationResult;
    const NODE_KIND: &'static str = "isotropic_pair_correlation_analysis";
    const RESULT_KIND: &'static str =
        "application/vnd.marklab.isotropic-pair-correlation-result+json;version=1";
    const EXECUTION_POLICY: &'static [u8] =
        b"serial;exact-visible-arcs;epanechnikov;explicit-bandwidth;whole-pattern-conditional-csr;erl";

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError> {
        json_artifact(
            CONFIG_KIND,
            &ConfigArtifact {
                radii_um: self.radii_um(),
                bandwidth_um: self.bandwidth_um(),
                kernel: PairCorrelationKernel::Epanechnikov,
                simulations: self.simulations(),
                seed: self.seed(),
                alpha: self.alpha(),
                limits: self.limits(),
                logical_digest: isotropic_pair_correlation_configuration_digest(self).to_string(),
            },
        )
    }

    fn analyze(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<Self::Output, NodeError> {
        analyze_isotropic_pair_correlation(pattern, window, self).map_err(NodeError::execution)
    }

    fn encode(output: &Self::Output) -> crate::errors::Result<String> {
        SpatialResultDocument::new(output.clone())?.to_json_pretty()
    }

    fn decode(text: &str) -> crate::errors::Result<Self::Output> {
        SpatialResultDocument::from_json(text).map(SpatialResultDocument::into_analysis)
    }
}

crate::workflow_node::impl_workflow_node!(IsotropicPairCorrelationAnalysisNode<'_> => IsotropicPairCorrelationResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    radii_um: &'a [f64],
    bandwidth_um: f64,
    kernel: PairCorrelationKernel,
    simulations: usize,
    seed: u64,
    alpha: f64,
    limits: crate::spatial::IsotropicSpatialLimits,
    logical_digest: String,
}
