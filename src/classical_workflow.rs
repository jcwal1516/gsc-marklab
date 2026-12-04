use crate::workflow_node::{PatternWindowAnalysis, PatternWindowEstimator, TypedNode};
use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    classical::{
        analyze_classical_spatial_pattern, ClassicalSpatialConfig, ClassicalSpatialLimits,
        ClassicalSpatialResult, ClassicalSpatialResultDocument,
    },
    geom::window::ObservationWindow2D,
    Pattern,
};

const CONFIG_KIND: &str = "application/vnd.marklab.classical-spatial-config+json;version=1";
const ADAPTER_REVISION: &str = "classical-spatial-analysis-node-v2";

/// Complete classical spatial workflow exposed as one cache-addressed project node.
pub struct ClassicalSpatialAnalysisNode<'a> {
    node: TypedNode<PatternWindowAnalysis<'a, ClassicalSpatialConfig>>,
}

impl<'a> ClassicalSpatialAnalysisNode<'a> {
    /// Catalog exact pattern, window, and configuration identities and construct the node.
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a ClassicalSpatialConfig,
    ) -> Result<Self, NodeError> {
        Self::new_with_implementation_identity(
            project,
            id,
            pattern,
            window,
            config,
            format!(
                "marklab/{};adapter={ADAPTER_REVISION}",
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
        config: &'a ClassicalSpatialConfig,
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

impl PatternWindowEstimator for ClassicalSpatialConfig {
    type Output = ClassicalSpatialResult;
    const NODE_KIND: &'static str = "classical_spatial_analysis";
    const RESULT_KIND: &'static str =
        "application/vnd.marklab.classical-spatial-result+json;version=1";
    const EXECUTION_POLICY: &'static [u8] =
        b"serial;exact-rstar;standard-border;whole-pattern-conditional-csr;erl";

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError> {
        let ClassicalSpatialLimits {
            maximum_points,
            maximum_radii,
            maximum_pair_visits,
            maximum_csr_draws,
            maximum_retained_bytes,
        } = self.limits();
        let encoded = serde_json::to_vec(&ConfigArtifact {
            radii_um: self.radii_um(),
            simulations: self.simulations(),
            seed: self.seed(),
            alpha: self.alpha(),
            maximum_points,
            maximum_radii,
            maximum_pair_visits,
            maximum_csr_draws,
            maximum_retained_bytes,
        })
        .map_err(NodeError::input)?;
        ArtifactRef::from_bytes(CONFIG_KIND, &encoded).map_err(NodeError::input)
    }

    fn analyze(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<Self::Output, NodeError> {
        analyze_classical_spatial_pattern(pattern, window, self).map_err(NodeError::execution)
    }

    fn encode(output: &Self::Output) -> crate::errors::Result<String> {
        ClassicalSpatialResultDocument::new(output.clone())?.to_json_pretty()
    }

    fn decode(text: &str) -> crate::errors::Result<Self::Output> {
        ClassicalSpatialResultDocument::from_json(text)
            .map(ClassicalSpatialResultDocument::into_analysis)
    }
}

crate::workflow_node::impl_workflow_node!(ClassicalSpatialAnalysisNode<'_> => ClassicalSpatialResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    radii_um: &'a [f64],
    simulations: usize,
    seed: u64,
    alpha: f64,
    maximum_points: usize,
    maximum_radii: usize,
    maximum_pair_visits: usize,
    maximum_csr_draws: usize,
    maximum_retained_bytes: usize,
}
