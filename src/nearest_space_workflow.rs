use crate::workflow_node::{
    adapter_identity, PatternWindowAnalysis, PatternWindowEstimator, TypedNode,
};
use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    nearest_space::{configuration_digest, NearestSpaceConfig, NearestSpaceResult},
    spatial::NearestSpaceResultDocument,
    ObservationWindow2D, Pattern,
};

const CONFIG_KIND: &str = "application/vnd.marklab.nearest-space-config+json;version=1";
const ADAPTER_REVISION: &str = "nearest-space-analysis-node-v2";

/// Complete exact F/G/J workflow exposed as one cache-addressed typed node.
pub struct NearestSpaceAnalysisNode<'a> {
    node: TypedNode<PatternWindowAnalysis<'a, NearestSpaceConfig>>,
}

impl<'a> NearestSpaceAnalysisNode<'a> {
    /// Catalog exact pattern, window, and configuration identities.
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a NearestSpaceConfig,
    ) -> Result<Self, NodeError> {
        Self::new_with_implementation_identity(
            project,
            id,
            pattern,
            window,
            config,
            adapter_identity(ADAPTER_REVISION),
            Vec::new(),
        )
    }

    pub(crate) fn new_with_implementation_identity(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a NearestSpaceConfig,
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

    /// Return the dependency-free graph specification.
    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl PatternWindowEstimator for NearestSpaceConfig {
    type Output = NearestSpaceResult;
    const NODE_KIND: &'static str = "nearest_space_analysis";
    const RESULT_KIND: &'static str = "application/vnd.marklab.nearest-space-result+json;version=1";
    const EXECUTION_POLICY: &'static [u8] =
        b"serial;exact-rstar;fixed-cell-centred-probes;standard-border;whole-pattern-conditional-csr;erl";

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError> {
        let encoded = serde_json::to_vec(&ConfigArtifact {
            radii_um: self.radii_um(),
            probe_grid: self.probe_grid(),
            simulations: self.simulations(),
            seed: self.seed(),
            alpha: self.alpha(),
            j_denominator_epsilon: self.j_denominator_epsilon(),
            limits: self.limits(),
            logical_digest: configuration_digest(self).to_string(),
        })
        .map_err(NodeError::input)?;
        ArtifactRef::from_bytes(CONFIG_KIND, &encoded).map_err(NodeError::input)
    }

    fn analyze(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<Self::Output, NodeError> {
        crate::spatial::analyze_nearest_space_pattern(pattern, window, self)
            .map_err(NodeError::execution)
    }

    fn encode(output: &Self::Output) -> crate::errors::Result<String> {
        NearestSpaceResultDocument::new(output.clone())?.to_json_pretty()
    }

    fn decode(text: &str) -> crate::errors::Result<Self::Output> {
        NearestSpaceResultDocument::from_json(text).map(NearestSpaceResultDocument::into_analysis)
    }
}

crate::workflow_node::impl_workflow_node!(NearestSpaceAnalysisNode<'_> => NearestSpaceResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    radii_um: &'a [f64],
    probe_grid: [usize; 2],
    simulations: usize,
    seed: u64,
    alpha: f64,
    j_denominator_epsilon: f64,
    limits: crate::spatial::NearestSpaceLimits,
    logical_digest: String,
}
