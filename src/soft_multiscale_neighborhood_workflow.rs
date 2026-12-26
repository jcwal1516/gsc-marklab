use crate::workflow_codec::{invalid, invalid_owned, unit_interval};
use crate::workflow_node::{json_artifact, NodeKind, TypedNode};
use std::io;

use marklab_project::{ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    marks::{
        DeclaredScalarPatternInput, ScalarMarkId, SoftMultiscaleNeighborhoodConfig,
        SoftMultiscaleNeighborhoodResult,
    },
    soft_multiscale_neighborhood::configuration_digest,
    soft_neighborhood_composition_workflow::valid_probability_vector,
    soft_simplex_workflow::{SoftSimplexAnalysis, SoftSimplexEstimator},
    ObservationWindow2D,
};

const NODE_KIND: &str = "soft_multiscale_neighborhood_composition";
const CONFIG_KIND: &str =
    "application/vnd.marklab.soft-multiscale-neighborhood-config+json;version=1";
const RESULT_KIND: &str = "application/vnd.marklab.soft-multiscale-neighborhood+json;version=2";
const POLICY: &[u8] = b"serial;one-exact-geometry-plan;strict-increasing-physical-radii;complete-simplex-target-rows;adjacent-scale-tv";

pub struct SoftMultiscaleNeighborhoodAnalysisNode<'a> {
    node: TypedNode<SoftSimplexAnalysis<'a, SoftMultiscaleNeighborhoodConfig>>,
}

impl<'a> SoftMultiscaleNeighborhoodAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        mark_id: &'a ScalarMarkId,
        config: &'a SoftMultiscaleNeighborhoodConfig,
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

impl SoftSimplexEstimator for SoftMultiscaleNeighborhoodConfig {
    type Output = SoftMultiscaleNeighborhoodResult;
    const KIND: NodeKind = NodeKind::fixed(NODE_KIND, 1, POLICY);
    const IMPLEMENTATION: &'static str = "soft-multiscale-neighborhood-node-v2";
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
                radii_um: self.radii_um(),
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
        crate::marks::soft_multiscale_neighborhood_composition(input, window, mark_id, self)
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

crate::workflow_node::impl_workflow_node!(SoftMultiscaleNeighborhoodAnalysisNode<'_> => SoftMultiscaleNeighborhoodResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    mark_id: &'a str,
    radii_um: &'a [f64],
    limits: crate::marks::SoftMultiscaleNeighborhoodLimits,
    logical_digest: String,
}

fn validate(
    result: &SoftMultiscaleNeighborhoodResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    mark_id: &ScalarMarkId,
    config: &SoftMultiscaleNeighborhoodConfig,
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
        || result.class_ids != levels
        || result.configuration_digest != expected_digest.to_string()
        || result.scales.len() != config.radii_um().len()
        || result.adjacent_scale_total_variation_distance.len()
            != result.scales.len().saturating_sub(1)
        || result.estimated_storage_bytes > config.limits().maximum_retained_bytes
        || result.limits != config.limits()
    {
        return Err(invalid("soft multiscale result does not match its request"));
    }
    let mut total_visits = 0_usize;
    for (scale, radius) in result.scales.iter().zip(config.radii_um()) {
        if scale.rows.len() != input.pattern().len() {
            return Err(invalid("soft multiscale scale row count differs"));
        }
        let mut scale_visits = 0_usize;
        let mut scale_zeros = 0_usize;
        for (row, value) in scale.rows.iter().enumerate() {
            scale_visits = scale_visits
                .checked_add(value.neighbor_count)
                .ok_or_else(|| invalid("soft multiscale scale visit count overflow"))?;
            if value.neighbor_count == 0 {
                scale_zeros = scale_zeros
                    .checked_add(1)
                    .ok_or_else(|| invalid("soft multiscale zero count overflow"))?;
            }
            if value.row != row
                || value.cell_id != input.cell_ids()[row].as_str()
                || value.mean_neighbor_probabilities.is_some() != (value.neighbor_count > 0)
                || value
                    .mean_neighbor_probabilities
                    .as_ref()
                    .is_some_and(|values| !valid_probability_vector(values, levels.len()))
            {
                return Err(invalid("soft multiscale row is inconsistent"));
            }
        }
        total_visits = total_visits
            .checked_add(scale.directed_pair_visits)
            .ok_or_else(|| invalid("soft multiscale visit count overflow"))?;
        if scale.radius_um.to_bits() != radius.to_bits()
            || !marklab_core::backend::is_sha256(&scale.graph_digest)
            || scale.directed_pair_visits != scale_visits
            || scale.zero_neighbor_cell_count != scale_zeros
            || scale.mean_neighbor_class_mass.is_some() != (scale.directed_pair_visits > 0)
            || scale
                .mean_neighbor_class_mass
                .as_ref()
                .is_some_and(|values| !valid_probability_vector(values, levels.len()))
        {
            return Err(invalid("soft multiscale scale is inconsistent"));
        }
    }
    if total_visits != result.total_directed_pair_visits
        || total_visits > config.limits().maximum_pair_visits
        || result
            .scales
            .windows(2)
            .zip(&result.adjacent_scale_total_variation_distance)
            .any(|(scales, observed)| {
                let expected = match (
                    scales[0].mean_neighbor_class_mass.as_deref(),
                    scales[1].mean_neighbor_class_mass.as_deref(),
                ) {
                    (Some(left), Some(right)) => Some(
                        0.5 * left
                            .iter()
                            .zip(right)
                            .map(|(left, right)| (left - right).abs())
                            .sum::<f64>(),
                    ),
                    _ => None,
                };
                match (observed, expected) {
                    (Some(observed), Some(expected)) => {
                        !unit_interval(*observed) || observed.to_bits() != expected.to_bits()
                    }
                    (None, None) => false,
                    _ => true,
                }
            })
    {
        return Err(invalid("soft multiscale aggregate is inconsistent"));
    }
    Ok(())
}
