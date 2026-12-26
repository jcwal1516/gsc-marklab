use crate::workflow_node::{
    adapter_identity, json_artifact, PatternWindowAnalysis, PatternWindowEstimator, TypedNode,
};
use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    classical::{
        analyze_classical_spatial_pattern, ClassicalSpatialConfig, ClassicalSpatialLimits,
        ClassicalSpatialResult,
    },
    edge_corrected::document::SpatialResultDocument,
    geom::window::ObservationWindow2D,
    Pattern,
};

const CONFIG_KIND: &str = "application/vnd.marklab.classical-spatial-config+json;version=1";
const ADAPTER_REVISION: &str = "classical-spatial-analysis-node-v2";

pub struct ClassicalSpatialAnalysisNode<'a> {
    node: TypedNode<PatternWindowAnalysis<'a, ClassicalSpatialConfig>>,
}

impl<'a> ClassicalSpatialAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a ClassicalSpatialConfig,
    ) -> Result<Self, NodeError> {
        Self::new_with_sources(project, id, pattern, window, config, Vec::new())
    }

    pub(crate) fn new_with_sources(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a ClassicalSpatialConfig,
        source_artifacts: Vec<ArtifactRef>,
    ) -> Result<Self, NodeError> {
        let node = PatternWindowAnalysis::node(
            project,
            id,
            pattern,
            window,
            config,
            adapter_identity(ADAPTER_REVISION),
            source_artifacts,
        )?;
        Ok(Self { node })
    }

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
        json_artifact(
            CONFIG_KIND,
            &ConfigArtifact {
                radii_um: self.radii_um(),
                simulations: self.simulations(),
                seed: self.seed(),
                alpha: self.alpha(),
                maximum_points,
                maximum_radii,
                maximum_pair_visits,
                maximum_csr_draws,
                maximum_retained_bytes,
            },
        )
    }

    fn analyze(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<Self::Output, NodeError> {
        analyze_classical_spatial_pattern(pattern, window, self).map_err(NodeError::execution)
    }

    fn encode(output: &Self::Output) -> crate::errors::Result<String> {
        SpatialResultDocument::new(output.clone())?.to_json_pretty()
    }

    fn decode(text: &str) -> crate::errors::Result<Self::Output> {
        SpatialResultDocument::from_json(text).map(SpatialResultDocument::into_analysis)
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
