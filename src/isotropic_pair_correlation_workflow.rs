use crate::workflow_node::{PatternWindowAnalysis, PatternWindowEstimator, TypedNode};
use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    isotropic_pair_correlation::{
        analyze_isotropic_pair_correlation, isotropic_pair_correlation_configuration_digest,
        IsotropicPairCorrelationConfig, IsotropicPairCorrelationResult,
        IsotropicPairCorrelationResultDocument,
    },
    spatial::PairCorrelationKernel,
    ObservationWindow2D, Pattern,
};

const CONFIG_KIND: &str =
    "application/vnd.marklab.isotropic-pair-correlation-config+json;version=1";

/// Cache-addressed exact isotropic homogeneous pair-correlation node.
pub struct IsotropicPairCorrelationAnalysisNode<'a> {
    node: TypedNode<PatternWindowAnalysis<'a, IsotropicPairCorrelationConfig>>,
}

impl<'a> IsotropicPairCorrelationAnalysisNode<'a> {
    /// Catalog exact pattern, window, bandwidth, null, and resource identities.
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a IsotropicPairCorrelationConfig,
    ) -> Result<Self, NodeError> {
        Self::new_with_implementation_identity(
            project,
            id,
            pattern,
            window,
            config,
            format!(
                "marklab/{};adapter=isotropic-pair-correlation-node-v4",
                env!("CARGO_PKG_VERSION")
            ),
            Vec::new(),
        )
    }

    pub(crate) fn new_with_implementation_identity(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a IsotropicPairCorrelationConfig,
        implementation_identity: String,
        source_artifacts: Vec<ArtifactRef>,
    ) -> Result<Self, NodeError> {
        let node = PatternWindowAnalysis::node(
            project,
            id,
            pattern,
            window,
            config,
            implementation_identity,
            source_artifacts,
        )?;
        Ok(Self { node })
    }

    /// Dependency-free graph specification.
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
        let encoded = serde_json::to_vec(&ConfigArtifact {
            radii_um: self.radii_um(),
            bandwidth_um: self.bandwidth_um(),
            kernel: PairCorrelationKernel::Epanechnikov,
            simulations: self.simulations(),
            seed: self.seed(),
            alpha: self.alpha(),
            limits: self.limits(),
            logical_digest: isotropic_pair_correlation_configuration_digest(self).to_string(),
        })
        .map_err(NodeError::input)?;
        ArtifactRef::from_bytes(CONFIG_KIND, &encoded).map_err(NodeError::input)
    }

    fn analyze(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<Self::Output, NodeError> {
        analyze_isotropic_pair_correlation(pattern, window, self).map_err(NodeError::execution)
    }

    fn encode(output: &Self::Output) -> crate::errors::Result<String> {
        IsotropicPairCorrelationResultDocument::new(output.clone())?.to_json_pretty()
    }

    fn decode(text: &str) -> crate::errors::Result<Self::Output> {
        IsotropicPairCorrelationResultDocument::from_json(text)
            .map(IsotropicPairCorrelationResultDocument::into_analysis)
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
