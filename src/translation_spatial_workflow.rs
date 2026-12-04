use crate::workflow_node::{PatternWindowAnalysis, PatternWindowEstimator, TypedNode};
use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    geom::window::ObservationWindow2D,
    translation_spatial::{
        analyze_translation_spatial_pattern, TranslationSpatialConfig, TranslationSpatialLimits,
        TranslationSpatialResult, TranslationSpatialResultDocument,
    },
    Pattern,
};

const CONFIG_KIND: &str = "application/vnd.marklab.translation-spatial-config+json;version=1";
const ADAPTER_REVISION: &str = "translation-spatial-analysis-node-v3";

/// Cache-addressed exact translation-corrected homogeneous K/L node.
pub struct TranslationSpatialAnalysisNode<'a> {
    node: TypedNode<PatternWindowAnalysis<'a, TranslationSpatialConfig>>,
}

impl<'a> TranslationSpatialAnalysisNode<'a> {
    /// Catalog exact pattern, window, and configuration identities.
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a TranslationSpatialConfig,
    ) -> Result<Self, NodeError> {
        Self::new_with_implementation_identity(
            project,
            id,
            pattern,
            window,
            config,
            format!(
                "marklab/{};adapter={ADAPTER_REVISION};{}",
                env!("CARGO_PKG_VERSION"),
                crate::common::GEO_IDENTITY
            ),
            Vec::new(),
        )
    }

    pub(crate) fn new_with_implementation_identity(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a TranslationSpatialConfig,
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

impl PatternWindowEstimator for TranslationSpatialConfig {
    type Output = TranslationSpatialResult;
    const NODE_KIND: &'static str = "translation_spatial_analysis";
    const RESULT_KIND: &'static str =
        "application/vnd.marklab.translation-spatial-result+json;version=1";
    const EXECUTION_POLICY: &'static [u8] =
        b"serial;exact-polygon-translation-overlap;whole-pattern-conditional-csr;erl";

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError> {
        let encoded = serde_json::to_vec(&ConfigArtifact {
            radii_um: self.radii_um(),
            simulations: self.simulations(),
            seed: self.seed(),
            alpha: self.alpha(),
            limits: self.limits(),
        })
        .map_err(NodeError::input)?;
        ArtifactRef::from_bytes(CONFIG_KIND, &encoded).map_err(NodeError::input)
    }

    fn analyze(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<Self::Output, NodeError> {
        analyze_translation_spatial_pattern(pattern, window, self).map_err(NodeError::execution)
    }

    fn encode(output: &Self::Output) -> crate::errors::Result<String> {
        TranslationSpatialResultDocument::new(output.clone())?.to_json_pretty()
    }

    fn decode(text: &str) -> crate::errors::Result<Self::Output> {
        TranslationSpatialResultDocument::from_json(text)
            .map(TranslationSpatialResultDocument::into_analysis)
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
