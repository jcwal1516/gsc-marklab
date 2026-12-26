use std::{borrow::Cow, io};

use marklab_graph::{
    local_embedding_roughness, summarize_graph_signal_input, GraphSignalInputSummary,
    GraphSignalNode, LocalEmbeddingRoughnessSpec,
};
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;
use serde::{Deserialize, Serialize};

use super::{
    cli_schema::{GraphSignalLimits, LocalEmbeddingRoughnessProjectArgs},
    durable::{Codec, NodeContract},
    graph_signal::{Analysis, GraphProject, Prepared},
    result_check::invalid,
    CliError,
};
use crate::codecs::graph_signal::GraphInput;
use marklab_bayes::ClaimStatus;
const OUTPUT_KIND: &str = "application/vnd.marklab.local-embedding-roughness+json;version=1";
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-local-embedding-roughness-node-v1";

pub(super) fn run(args: LocalEmbeddingRoughnessProjectArgs) -> Result<(), CliError> {
    let LocalEmbeddingRoughnessProjectArgs {
        project,
        nodes,
        edges,
        epsilon,
        limits,
        out,
    } = args;
    let analysis = Analysis::LocalRoughness { epsilon };
    let memory_bytes = analysis.memory_bytes(limits)?;
    GraphProject {
        project,
        nodes,
        edges,
        out,
        limits,
        analysis,
    }
    .run(
        memory_bytes,
        |input: &GraphInput<GraphSignalNode>| {
            summarize_graph_signal_input(&input.nodes, &input.feature_names, &input.edges)
                .map_err(|error| CliError::Input(error.to_string()))
        },
        |prepared| LocalEmbeddingRoughness::new(prepared, epsilon, limits),
        LocalEmbeddingRoughness::execute,
        |analysis, output| analysis.validate(output).map_err(NodeError::decode),
    )
}

struct Requirements {
    component_edge_visits: u64,
    graph_digest: String,
    sorted_node_ids: Vec<String>,
    neighbor_counts: Vec<u32>,
}

struct LocalEmbeddingRoughness {
    analysis: LocalEmbeddingRoughnessSpec,
    requirements: Requirements,
    nodes_sha256: String,
    edges_sha256: String,
}

impl LocalEmbeddingRoughness {
    fn new(
        prepared: Prepared<GraphSignalNode, GraphSignalInputSummary>,
        epsilon: f64,
        limits: GraphSignalLimits,
    ) -> (Self, NodeContract) {
        let requirements = Requirements {
            component_edge_visits: prepared.component_edge_visits,
            graph_digest: prepared.summary.graph_digest,
            sorted_node_ids: prepared.summary.sorted_node_ids,
            neighbor_counts: prepared.summary.neighbor_counts,
        };
        let GraphInput {
            nodes,
            feature_names,
            edges,
        } = prepared.input;
        let analysis = LocalEmbeddingRoughnessSpec {
            nodes,
            feature_names,
            edges,
            epsilon,
            maximum_component_edge_visits: limits.maximum_component_edge_visits,
        };
        let GraphSignalLimits {
            maximum_nodes,
            maximum_edges,
            maximum_dimension,
            memory_budget_mib,
            ..
        } = limits;
        let epsilon_bits = analysis.epsilon.to_bits().to_string();
        let configuration_digest = ContentDigest::from_framed([
            b"marklab-local-embedding-roughness-configuration-v1".as_slice(),
            epsilon_bits.as_bytes(),
            maximum_nodes.to_string().as_bytes(),
            maximum_edges.to_string().as_bytes(),
            maximum_dimension.to_string().as_bytes(),
            analysis
                .maximum_component_edge_visits
                .to_string()
                .as_bytes(),
            memory_budget_mib.to_string().as_bytes(),
        ]);
        let execution_policy = format!(
            "serial;unique-unordered-positive-weight-edges;per-node-weighted-squared-difference;epsilon_bits={epsilon_bits};maximum_nodes={maximum_nodes};maximum_edges={maximum_edges};maximum_dimension={maximum_dimension};maximum_component_edge_visits={};memory_budget_mib={memory_budget_mib}",
            analysis.maximum_component_edge_visits
        )
        .into_bytes();
        (
            Self {
                analysis,
                requirements,
                nodes_sha256: prepared.nodes_sha256,
                edges_sha256: prepared.edges_sha256,
            },
            NodeContract {
                id: "local-embedding-roughness",
                kind: "local_embedding_roughness",
                version: 1,
                configuration_digest,
                execution_policy: Cow::Owned(execution_policy),
                implementation_identity: IMPLEMENTATION_IDENTITY,
                output_kind: OUTPUT_KIND,
                codec: Codec::ExactFloatJson,
            },
        )
    }

    fn validate(&self, output: &Output) -> io::Result<()> {
        if output.nodes_sha256 != self.nodes_sha256
            || output.edges_sha256 != self.edges_sha256
            || output.format != "marklab.local_embedding_roughness"
            || output.version != 1
            || output.node_count as usize != self.analysis.nodes.len()
            || output.edge_count as usize != self.analysis.edges.len()
            || output.signal_dimension as usize != self.analysis.feature_names.len()
            || output.feature_names != self.analysis.feature_names
            || output.epsilon.to_bits() != self.analysis.epsilon.to_bits()
            || output.graph_digest != self.requirements.graph_digest
            || output.claim_status != ClaimStatus::ExperimentalDescriptiveNoHotspotInference
            || output.rows.len() != self.requirements.sorted_node_ids.len()
            || self.requirements.component_edge_visits > self.analysis.maximum_component_edge_visits
        {
            return Err(invalid(
                "decoded local embedding roughness identity differs",
            ));
        }
        for ((row, expected_id), expected_neighbors) in output
            .rows
            .iter()
            .zip(&self.requirements.sorted_node_ids)
            .zip(&self.requirements.neighbor_counts)
        {
            let isolated = *expected_neighbors == 0;
            if &row.node_id != expected_id
                || row.neighbor_count != *expected_neighbors
                || !row.weighted_degree.is_finite()
                || row.weighted_degree < 0.0
                || !row.weighted_squared_difference.is_finite()
                || row.weighted_squared_difference < 0.0
                || !row.denominator.is_finite()
                || row.denominator.to_bits()
                    != row.weighted_degree.max(self.analysis.epsilon).to_bits()
                || !row.local_roughness.is_finite()
                || row.local_roughness.to_bits()
                    != (row.weighted_squared_difference / row.denominator).to_bits()
                || row.status
                    != if isolated {
                        "isolated_node"
                    } else {
                        "available"
                    }
                || (isolated
                    && (row.weighted_degree != 0.0
                        || row.weighted_squared_difference != 0.0
                        || row.local_roughness != 0.0))
            {
                return Err(invalid("decoded local roughness row differs"));
            }
        }
        Ok(())
    }

    fn execute(&self) -> Result<Output, NodeError> {
        let result =
            local_embedding_roughness(self.analysis.clone()).map_err(NodeError::execution)?;
        Ok(Output {
            nodes_sha256: self.nodes_sha256.clone(),
            edges_sha256: self.edges_sha256.clone(),
            format: result.format.into(),
            version: result.version,
            node_count: result.node_count,
            edge_count: result.edge_count,
            signal_dimension: result.signal_dimension,
            feature_names: result.feature_names,
            epsilon: result.epsilon,
            graph_digest: result.graph_digest,
            claim_status: result.claim_status,
            rows: result
                .rows
                .into_iter()
                .map(|row| Row {
                    node_id: row.node_id,
                    neighbor_count: row.neighbor_count,
                    weighted_degree: row.weighted_degree,
                    weighted_squared_difference: row.weighted_squared_difference,
                    denominator: row.denominator,
                    local_roughness: row.local_roughness,
                    status: row.status.as_str().into(),
                })
                .collect(),
        })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Output {
    nodes_sha256: String,
    edges_sha256: String,
    format: String,
    version: u32,
    node_count: u32,
    edge_count: u64,
    signal_dimension: u32,
    feature_names: Vec<String>,
    epsilon: f64,
    graph_digest: String,
    claim_status: ClaimStatus,
    rows: Vec<Row>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Row {
    node_id: String,
    neighbor_count: u32,
    weighted_degree: f64,
    weighted_squared_difference: f64,
    denominator: f64,
    local_roughness: f64,
    status: String,
}
