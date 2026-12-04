use crate::workflow_node::{PatternWindowAnalysis, PatternWindowEstimator, TypedNode};
use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    spatial::PairCorrelationKernel,
    translation_pair_correlation::{
        analyze_translation_pair_correlation, translation_pair_correlation_configuration_digest,
        TranslationPairCorrelationConfig, TranslationPairCorrelationResult,
        TranslationPairCorrelationResultDocument,
    },
    ObservationWindow2D, Pattern,
};

const CONFIG_KIND: &str =
    "application/vnd.marklab.translation-pair-correlation-config+json;version=1";
const ADAPTER_REVISION: &str = "translation-pair-correlation-analysis-node-v5";

/// Cache-addressed exact translation-corrected homogeneous pair-correlation node.
pub struct TranslationPairCorrelationAnalysisNode<'a> {
    node: TypedNode<PatternWindowAnalysis<'a, TranslationPairCorrelationConfig>>,
}

impl<'a> TranslationPairCorrelationAnalysisNode<'a> {
    /// Catalog exact pattern, window, bandwidth, null, and resource identities.
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a TranslationPairCorrelationConfig,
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
        config: &'a TranslationPairCorrelationConfig,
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

impl PatternWindowEstimator for TranslationPairCorrelationConfig {
    type Output = TranslationPairCorrelationResult;
    const NODE_KIND: &'static str = "translation_pair_correlation_analysis";
    const RESULT_KIND: &'static str =
        "application/vnd.marklab.translation-pair-correlation-result+json;version=1";
    const EXECUTION_POLICY: &'static [u8] = b"serial;exact-polygon-translation-overlap;epanechnikov;explicit-bandwidth;whole-pattern-conditional-csr;erl";

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError> {
        let encoded = serde_json::to_vec(&ConfigArtifact {
            radii_um: self.radii_um(),
            bandwidth_um: self.bandwidth_um(),
            kernel: PairCorrelationKernel::Epanechnikov,
            simulations: self.simulations(),
            seed: self.seed(),
            alpha: self.alpha(),
            limits: self.limits(),
            logical_digest: translation_pair_correlation_configuration_digest(self).to_string(),
        })
        .map_err(NodeError::input)?;
        ArtifactRef::from_bytes(CONFIG_KIND, &encoded).map_err(NodeError::input)
    }

    fn analyze(
        &self,
        pattern: &Pattern,
        window: &ObservationWindow2D,
    ) -> Result<Self::Output, NodeError> {
        analyze_translation_pair_correlation(pattern, window, self).map_err(NodeError::execution)
    }

    fn encode(output: &Self::Output) -> crate::errors::Result<String> {
        TranslationPairCorrelationResultDocument::new(output.clone())?.to_json_pretty()
    }

    fn decode(text: &str) -> crate::errors::Result<Self::Output> {
        TranslationPairCorrelationResultDocument::from_json(text)
            .map(TranslationPairCorrelationResultDocument::into_analysis)
    }
}

crate::workflow_node::impl_workflow_node!(TranslationPairCorrelationAnalysisNode<'_> => TranslationPairCorrelationResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    radii_um: &'a [f64],
    bandwidth_um: f64,
    kernel: PairCorrelationKernel,
    simulations: usize,
    seed: u64,
    alpha: f64,
    limits: crate::spatial::TranslationSpatialLimits,
    logical_digest: String,
}
