use crate::result_vocabulary::{MarkNormalization, ProbabilityRowNullModel};
use crate::workflow_codec::{invalid, invalid_owned, unit_interval};
use crate::workflow_node::{json_artifact, NodeKind, TypedNode};
use std::io;

use marklab_project::{ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    marks::{DeclaredScalarPatternInput, ScalarMarkId, SoftPairMixingConfig, SoftPairMixingResult},
    soft_pair_mixing::configuration_digest,
    soft_simplex_workflow::{SoftSimplexAnalysis, SoftSimplexEstimator},
    ObservationWindow2D,
};

const NODE_KIND: &str = "soft_pair_mixing";
const CONFIG_KIND: &str = "application/vnd.marklab.soft-pair-mixing-config+json;version=1";
const RESULT_KIND: &str = "application/vnd.marklab.soft-pair-mixing+json;version=1";
const POLICY: &[u8] = b"serial;exact-directed-physical-radius-pairs;complete-probability-simplex-rows;without-replacement-null";

pub struct SoftPairMixingAnalysisNode<'a> {
    node: TypedNode<SoftSimplexAnalysis<'a, SoftPairMixingConfig>>,
}

impl<'a> SoftPairMixingAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        mark_id: &'a ScalarMarkId,
        config: &'a SoftPairMixingConfig,
    ) -> Result<Self, NodeError> {
        let node = SoftSimplexAnalysis {
            input,
            window,
            mark_id,
            config,
        }
        .register(project, id)?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl SoftSimplexEstimator for SoftPairMixingConfig {
    type Output = SoftPairMixingResult;
    const KIND: NodeKind = NodeKind::fixed(NODE_KIND, 1, POLICY);
    const IMPLEMENTATION: &'static str = "soft-pair-mixing-node-v1";
    const RESULT_KIND: &'static str = RESULT_KIND;

    fn config_artifact(
        &self,
        declared_digest: ContentDigest,
        window: &ObservationWindow2D,
        mark_id: &ScalarMarkId,
    ) -> Result<ArtifactRef, NodeError> {
        json_artifact(
            CONFIG_KIND,
            &ConfigArtifact {
                mark_id: mark_id.as_str(),
                radius_um: self.radius_um(),
                limits: self.limits(),
                logical_digest: configuration_digest(declared_digest, window, mark_id, self)
                    .to_string(),
            },
        )
    }

    fn analyze(
        &self,
        input: &DeclaredScalarPatternInput<'_>,
        window: &ObservationWindow2D,
        mark_id: &ScalarMarkId,
    ) -> Result<Self::Output, NodeError> {
        crate::marks::soft_pair_mixing(input, window, mark_id, self).map_err(NodeError::execution)
    }

    fn validate(
        &self,
        result: &Self::Output,
        input: &DeclaredScalarPatternInput<'_>,
        window: &ObservationWindow2D,
        mark_id: &ScalarMarkId,
    ) -> io::Result<()> {
        validate(result, input, window, mark_id, self)
    }
}

crate::workflow_node::impl_workflow_node!(SoftPairMixingAnalysisNode<'_> => SoftPairMixingResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    mark_id: &'a str,
    radius_um: f64,
    limits: crate::marks::SoftPairMixingLimits,
    logical_digest: String,
}

fn validate(
    result: &SoftPairMixingResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    mark_id: &ScalarMarkId,
    config: &SoftPairMixingConfig,
) -> io::Result<()> {
    let table = input
        .mark_table()
        .ok_or_else(|| invalid("typed MarkTable is absent"))?;
    let levels = table
        .probability_simplex_levels(mark_id)
        .ok_or_else(|| invalid("typed probability simplex is absent"))?;
    let declared_digest = input.declared_artifact_digest().map_err(invalid_owned)?;
    let expected_digest = configuration_digest(declared_digest, window, mark_id, config);
    let matrix_cells = levels
        .len()
        .checked_mul(levels.len())
        .ok_or_else(|| invalid("soft pair matrix size overflow"))?;
    let expected_products = result
        .directed_pair_visits
        .checked_add(input.pattern().len())
        .and_then(|value| value.checked_mul(matrix_cells))
        .ok_or_else(|| invalid("soft pair product count overflow"))?;
    if result.case_id != input.pattern().meta.case_id
        || result.timepoint != input.pattern().meta.timepoint
        || result.mark_id != mark_id.as_str()
        || result.measurement_status
            != table
                .measurement_status(mark_id)
                .ok_or_else(|| invalid("simplex status is absent"))?
        || result.coordinate_frame_id != input.coordinate_frame_id().as_str()
        || result.window_digest != window.descriptor().logical_digest.to_string()
        || result.radius_um.to_bits() != config.radius_um().to_bits()
        || result.class_ids != levels
        || result.normalization
            != MarkNormalization::ExpectedSourceTargetProbabilityMassPerDirectedRadiusPair
        || result.random_label_null
            != ProbabilityRowNullModel::CompleteProbabilityRowsWithoutReplacement
        || result.configuration_digest != expected_digest.to_string()
        || !marklab_core::backend::is_sha256(&result.graph_digest)
        || result.matrix.len() != matrix_cells
        || result.directed_pair_visits > config.limits().maximum_pair_visits
        || result.probability_product_evaluations != expected_products
        || result.probability_product_evaluations > config.limits().maximum_probability_products
        || result.estimated_storage_bytes > config.limits().maximum_retained_bytes
        || result.limits != config.limits()
    {
        return Err(invalid(
            "soft pair-mixing result does not match its request",
        ));
    }
    let mut mass_sum = 0.0;
    let mut probability_sum = 0.0;
    let mut random_sum = 0.0;
    for (index, cell) in result.matrix.iter().enumerate() {
        let source = index / levels.len();
        let target = index % levels.len();
        let expected_probability = (result.directed_pair_visits > 0)
            .then(|| cell.expected_pair_mass / result.directed_pair_visits as f64);
        let expected_ratio = expected_probability.and_then(|probability| {
            (cell.random_label_probability > 0.0)
                .then(|| probability / cell.random_label_probability)
        });
        if cell.source_class_index != source
            || cell.source_class_id != levels[source]
            || cell.target_class_index != target
            || cell.target_class_id != levels[target]
            || !cell.expected_pair_mass.is_finite()
            || !(0.0..=result.directed_pair_visits as f64).contains(&cell.expected_pair_mass)
            || !unit_interval(cell.random_label_probability)
            || !same_option(cell.pair_probability, expected_probability)
            || !same_option(cell.enrichment_ratio, expected_ratio)
        {
            return Err(invalid("soft pair-mixing matrix cell is inconsistent"));
        }
        mass_sum += cell.expected_pair_mass;
        probability_sum += cell.pair_probability.unwrap_or(0.0);
        random_sum += cell.random_label_probability;
    }
    if !same_simplex_total(mass_sum, result.directed_pair_visits as f64)
        || (result.directed_pair_visits > 0 && !same_simplex_total(probability_sum, 1.0))
        || !same_simplex_total(random_sum, 1.0)
    {
        return Err(invalid("soft pair-mixing matrix aggregate is inconsistent"));
    }
    Ok(())
}

fn same(left: f64, right: f64) -> bool {
    left.is_finite() && right.is_finite() && (left - right).abs() <= 1e-9 * (1.0 + right.abs())
}

fn same_simplex_total(left: f64, right: f64) -> bool {
    left.is_finite() && right.is_finite() && (left - right).abs() <= 5e-5 * (1.0 + right.abs())
}

fn same_option(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => same(left, right),
        (None, None) => true,
        _ => false,
    }
}
