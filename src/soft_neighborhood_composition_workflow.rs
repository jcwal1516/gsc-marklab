use crate::workflow_codec::{invalid, invalid_owned, unit_interval};
use crate::workflow_node::{json_artifact, NodeKind, TypedNode};
use std::io;

use marklab_project::{ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    marks::{
        DeclaredScalarPatternInput, ScalarMarkId, SoftNeighborhoodCompositionConfig,
        SoftNeighborhoodCompositionResult,
    },
    soft_neighborhood_composition::configuration_digest,
    soft_simplex_workflow::{SoftSimplexAnalysis, SoftSimplexEstimator},
    ObservationWindow2D,
};

const NODE_KIND: &str = "soft_neighborhood_composition";
const CONFIG_KIND: &str =
    "application/vnd.marklab.soft-neighborhood-composition-config+json;version=1";
const RESULT_KIND: &str = "application/vnd.marklab.soft-neighborhood-composition+json;version=1";
const POLICY: &[u8] = b"serial;exact-undirected-physical-radius-graph;complete-simplex-target-rows;typed-zero-neighbor";

pub struct SoftNeighborhoodCompositionAnalysisNode<'a> {
    node: TypedNode<SoftSimplexAnalysis<'a, SoftNeighborhoodCompositionConfig>>,
}

impl<'a> SoftNeighborhoodCompositionAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        mark_id: &'a ScalarMarkId,
        config: &'a SoftNeighborhoodCompositionConfig,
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

impl SoftSimplexEstimator for SoftNeighborhoodCompositionConfig {
    type Output = SoftNeighborhoodCompositionResult;
    const KIND: NodeKind = NodeKind::fixed(NODE_KIND, 1, POLICY);
    const IMPLEMENTATION: &'static str = "soft-neighborhood-composition-node-v1";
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
        crate::marks::soft_neighborhood_composition(input, window, mark_id, self)
            .map_err(NodeError::execution)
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

crate::workflow_node::impl_workflow_node!(SoftNeighborhoodCompositionAnalysisNode<'_> => SoftNeighborhoodCompositionResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    mark_id: &'a str,
    radius_um: f64,
    limits: crate::marks::SoftNeighborhoodCompositionLimits,
    logical_digest: String,
}

fn validate(
    result: &SoftNeighborhoodCompositionResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    mark_id: &ScalarMarkId,
    config: &SoftNeighborhoodCompositionConfig,
) -> io::Result<()> {
    let table = input
        .mark_table()
        .ok_or_else(|| invalid("typed MarkTable is absent"))?;
    let levels = table
        .probability_simplex_levels(mark_id)
        .ok_or_else(|| invalid("typed probability simplex is absent"))?;
    let declared_digest = input.declared_artifact_digest().map_err(invalid_owned)?;
    let expected_digest = configuration_digest(declared_digest, window, mark_id, config);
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
        || result.configuration_digest != expected_digest.to_string()
        || !marklab_core::backend::is_sha256(&result.graph_digest)
        || result.rows.len() != input.pattern().len()
        || result.directed_pair_visits > config.limits().maximum_pair_visits
        || result.estimated_storage_bytes > config.limits().maximum_retained_bytes
        || result.limits != config.limits()
    {
        return Err(invalid(
            "soft neighborhood result does not match its request",
        ));
    }
    let mut visits = 0_usize;
    let mut zeros = 0_usize;
    for (row, value) in result.rows.iter().enumerate() {
        visits = visits
            .checked_add(value.neighbor_count)
            .ok_or_else(|| invalid("soft neighborhood visit count overflow"))?;
        if value.neighbor_count == 0 {
            zeros = zeros
                .checked_add(1)
                .ok_or_else(|| invalid("soft neighborhood zero count overflow"))?;
        }
        if value.row != row
            || value.cell_id != input.cell_ids()[row].as_str()
            || value.mean_neighbor_probabilities.is_some() != (value.neighbor_count > 0)
            || value
                .mean_neighbor_probabilities
                .as_ref()
                .is_some_and(|values| !valid_probability_vector(values, levels.len()))
        {
            return Err(invalid("soft neighborhood row is inconsistent"));
        }
    }
    if visits != result.directed_pair_visits
        || zeros != result.zero_neighbor_cell_count
        || result.mean_neighbor_class_mass.is_some() != (visits > 0)
        || result
            .mean_neighbor_class_mass
            .as_ref()
            .is_some_and(|values| !valid_probability_vector(values, levels.len()))
    {
        return Err(invalid("soft neighborhood aggregate is inconsistent"));
    }
    Ok(())
}

pub(crate) fn valid_probability_vector(values: &[f64], classes: usize) -> bool {
    values.len() == classes
        && values.iter().all(|value| unit_interval(*value))
        && (values.iter().sum::<f64>() - 1.0).abs() <= 1e-5
}
