use crate::workflow_node::{adapter_identity, NodeAnalysis, NodeKind, TypedNode};
use std::io;

use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};

use crate::{
    compartment_interface_workflow::partition_artifact,
    compartments::{
        compartment_fragmentation, BinaryCompartmentPartition2D, CompartmentFragmentationResult,
        CompartmentFragmentationSummary,
    },
    ObservationWindow2D,
};

const NODE_KIND: &str = "compartment_fragmentation";
const RESULT_KIND: &str = "application/vnd.marklab.compartment-fragmentation+json;version=1";
const POLICY: &[u8] =
    b"serial;exact-vector-polygon-components;component-area-entropy;perimeter-area";

pub struct CompartmentFragmentationAnalysisNode<'a> {
    node: TypedNode<CompartmentFragmentationAnalysis<'a>>,
}

struct CompartmentFragmentationAnalysis<'a> {
    partition: &'a BinaryCompartmentPartition2D,
}

impl<'a> CompartmentFragmentationAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        partition: &'a BinaryCompartmentPartition2D,
    ) -> Result<Self, NodeError> {
        let partition_ref = partition_artifact(partition)?;
        let node = TypedNode::register(
            project,
            id,
            NodeKind::fixed(NODE_KIND, 1, POLICY),
            CompartmentFragmentationAnalysis { partition },
            [partition_ref],
            partition.descriptor().logical_digest,
            adapter_identity("compartment-fragmentation-node-v1"),
        )?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl NodeAnalysis for CompartmentFragmentationAnalysis<'_> {
    type Output = CompartmentFragmentationResult;
    type Inputs = [ArtifactRef; 1];

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        let current = partition_artifact(self.partition)?;
        crate::workflow_node::verify_input(inputs, 0, &current)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        Ok(compartment_fragmentation(self.partition))
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        validate(output, self.partition).map_err(NodeError::encoding)?;
        crate::workflow_node::pretty_json(output)
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let output = serde_json::from_slice(bytes).map_err(NodeError::decode)?;
        validate(&output, self.partition).map_err(NodeError::decode)?;
        Ok(output)
    }

    fn output_kind(&self) -> &'static str {
        RESULT_KIND
    }
}

crate::workflow_node::impl_workflow_node!(CompartmentFragmentationAnalysisNode<'_> => CompartmentFragmentationResult);

fn validate(
    result: &CompartmentFragmentationResult,
    partition: &BinaryCompartmentPartition2D,
) -> io::Result<()> {
    if result != &compartment_fragmentation(partition)
        || !valid_summary(&result.negative, partition.negative_window())
        || !valid_summary(&result.positive, partition.positive_window())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "compartment fragmentation result is inconsistent or non-finite",
        ));
    }
    Ok(())
}

fn valid_summary(value: &CompartmentFragmentationSummary, window: &ObservationWindow2D) -> bool {
    // The component areas and their total are summed in different orders, so a share can round
    // above one, which makes the entropy of a single component negative.
    let rounding = window.relative_area_rounding();
    value.component_count > 0
        && value.component_count == value.component_areas_um2.len()
        && value
            .component_areas_um2
            .iter()
            .all(|area| area.is_finite() && *area > 0.0)
        && value
            .component_areas_um2
            .windows(2)
            .all(|pair| pair[0] <= pair[1])
        && value.total_area_um2.is_finite()
        && value.total_area_um2 > 0.0
        && value.total_perimeter_um.is_finite()
        && value.total_perimeter_um > 0.0
        && value.largest_component_area_fraction.is_finite()
        && (0.0..=1.0 + rounding).contains(&value.largest_component_area_fraction)
        && value.component_area_entropy_nats.is_finite()
        && value.component_area_entropy_nats >= -rounding
        && value.normalized_component_area_entropy.is_finite()
        && (-rounding..=1.0 + rounding).contains(&value.normalized_component_area_entropy)
        && value.perimeter_area_ratio_per_um.is_finite()
        && value.perimeter_area_ratio_per_um > 0.0
}
