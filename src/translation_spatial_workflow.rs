use crate::workflow_node::{
    adapter_identity, json_artifact, PatternWindowAnalysis, PatternWindowEstimator, TypedNode,
};
use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    edge_corrected::document::SpatialResultDocument,
    geom::window::ObservationWindow2D,
    translation_spatial::{
        analyze_translation_spatial_pattern, TranslationSpatialConfig, TranslationSpatialLimits,
        TranslationSpatialResult,
    },
    Pattern,
};

const CONFIG_KIND: &str = "application/vnd.marklab.translation-spatial-config+json;version=1";
const ADAPTER_REVISION: &str = "translation-spatial-analysis-node-v3";

pub struct TranslationSpatialAnalysisNode<'a> {
    node: TypedNode<PatternWindowAnalysis<'a, TranslationSpatialConfig>>,
}

impl<'a> TranslationSpatialAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a TranslationSpatialConfig,
    ) -> Result<Self, NodeError> {
        Self::new_with_sources(project, id, pattern, window, config, Vec::new())
    }

    pub(crate) fn new_with_sources(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a TranslationSpatialConfig,
        source_artifacts: Vec<ArtifactRef>,
    ) -> Result<Self, NodeError> {
        let node = PatternWindowAnalysis::node(
            project,
            id,
            pattern,
            window,
            config,
            adapter_identity(&format!(
                "{ADAPTER_REVISION};{}",
                crate::common::GEO_IDENTITY
            )),
            source_artifacts,
        )?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl PatternWindowEstimator for TranslationSpatialConfig {
    type Output = TranslationSpatialResult;
    const NODE_KIND: &'static str = "translation_spatial_analysis";
    const RESULT_KIND: &'static str =
        "application/vnd.marklab.translation-spatial-result+json;version=1";
    const EXECUTION_POLICY: &'static [u8] =
        b"serial;exact-polygon-translation-overlap;whole-pattern-conditional-csr;erl";

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError> {
        json_artifact(
            CONFIG_KIND,
            &ConfigArtifact {
                radii_um: self.radii_um(),
                simulations: self.simulations(),
                seed: self.seed(),
                alpha: self.alpha(),
                limits: self.limits(),
            },
        )
    }

    fn analyze(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<Self::Output, NodeError> {
        analyze_translation_spatial_pattern(pattern, window, self).map_err(NodeError::execution)
    }

    fn encode(output: &Self::Output) -> crate::errors::Result<String> {
        SpatialResultDocument::new(output.clone())?.to_json_pretty()
    }

    fn decode(text: &str) -> crate::errors::Result<Self::Output> {
        SpatialResultDocument::from_json(text).map(SpatialResultDocument::into_analysis)
    }
}

crate::workflow_node::impl_workflow_node!(TranslationSpatialAnalysisNode<'_> => TranslationSpatialResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    radii_um: &'a [f64],
    simulations: usize,
    seed: u64,
    alpha: f64,
    limits: TranslationSpatialLimits,
}
