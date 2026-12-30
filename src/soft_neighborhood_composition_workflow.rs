use crate::workflow_codec::{invalid, invalid_owned, unit_interval};
use crate::workflow_node::{json_artifact, NodeKind, TypedNode};
use std::io;

use marklab_project::{ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    marks::{
        DeclaredScalarPatternInput, ScalarMarkId, SoftNeighborhoodCompositionConfig,
        SoftNeighborhoodCompositionResult, SoftNeighborhoodCompositionRow,
    },
    soft_neighborhood_composition::configuration_digest,
    soft_simplex_workflow::{SoftSimplexAnalysis, SoftSimplexEstimator},
    CellId, ObservationWindow2D,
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
        || result.directed_pair_visits > config.limits().maximum_pair_visits
        || result.estimated_storage_bytes > config.limits().maximum_retained_bytes
        || result.limits != config.limits()
    {
        return Err(invalid(
            "soft neighborhood result does not match its request",
        ));
    }
    if !neighborhood_rows_match(
        &result.rows,
        result.directed_pair_visits,
        result.zero_neighbor_cell_count,
        result.mean_neighbor_class_mass.as_deref(),
        input.cell_ids(),
        levels.len(),
    ) {
        return Err(invalid("soft neighborhood rows or totals are inconsistent"));
    }
    Ok(())
}

/// Whether the rows cover `cell_ids` in order with valid class means, and add up to the totals
/// reported beside them.
pub(crate) fn neighborhood_rows_match(
    rows: &[SoftNeighborhoodCompositionRow],
    directed_pair_visits: usize,
    zero_neighbor_cell_count: usize,
    mean_neighbor_class_mass: Option<&[f64]>,
    cell_ids: &[CellId],
    classes: usize,
) -> bool {
    let mean_matches = |mean: Option<&[f64]>, neighbors: usize| {
        mean.is_some() == (neighbors > 0)
            && mean.is_none_or(|values| valid_probability_vector(values, classes))
    };
    let visits = rows
        .iter()
        .try_fold(0_usize, |total, row| total.checked_add(row.neighbor_count));
    rows.len() == cell_ids.len()
        && rows
            .iter()
            .zip(cell_ids)
            .enumerate()
            .all(|(index, (row, cell_id))| {
                row.row == index
                    && row.cell_id == cell_id.as_str()
                    && mean_matches(
                        row.mean_neighbor_probabilities.as_deref(),
                        row.neighbor_count,
                    )
            })
        && visits == Some(directed_pair_visits)
        && rows.iter().filter(|row| row.neighbor_count == 0).count() == zero_neighbor_cell_count
        && mean_matches(mean_neighbor_class_mass, directed_pair_visits)
}

fn valid_probability_vector(values: &[f64], classes: usize) -> bool {
    values.len() == classes
        && values.iter().all(|value| unit_interval(*value))
        && (values.iter().sum::<f64>() - 1.0).abs() <= 1e-5
}
