use crate::workflow_node::{adapter_identity, NodeAnalysis, NodeKind, TypedNode};
use std::io;

use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};

use crate::{
    compartment_interface_workflow::partition_artifact,
    compartments::{
        compartment_fragmentation, BinaryCompartmentPartition2D, CompartmentFragmentationResult,
    },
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
    let expected = compartment_fragmentation(partition);
    // WHY: a sliver with a subnormal area overflows this ratio, and JSON would store it as null.
    let finite = [&expected.negative, &expected.positive]
        .iter()
        .all(|summary| summary.perimeter_area_ratio_per_um.is_finite());
    if result != &expected || !finite {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "compartment fragmentation result is inconsistent or non-finite",
        ));
    }
    Ok(())
}
