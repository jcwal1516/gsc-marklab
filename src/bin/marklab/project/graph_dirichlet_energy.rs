use std::{borrow::Cow, io};

use marklab_graph::{
    graph_dirichlet_energy, summarize_graph_signal_input, GraphDirichletEnergySpec,
    GraphEnergyNormalization, GraphLaplacian, GraphSignalNode,
};
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;
use serde::{Deserialize, Serialize};

use super::{
    cli_schema::{GraphDirichletEnergyProjectArgs, GraphSignalLimits},
    durable::{Codec, NodeContract},
    graph_signal::{
        check_degrees, check_variation, laplacian_name, Analysis, GraphProject, Prepared,
    },
    result_check::invalid,
    CliError,
};
use crate::codecs::graph_signal::{map_error, GraphInput};
const OUTPUT_KIND: &str = "application/vnd.marklab.graph-dirichlet-energy+json;version=1";
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-graph-dirichlet-energy-node-v1";

pub(super) fn run(args: GraphDirichletEnergyProjectArgs) -> Result<(), CliError> {
    let GraphDirichletEnergyProjectArgs {
        project,
        nodes,
        edges,
        laplacian,
        normalization,
        limits,
        out,
    } = args;
    let analysis = Analysis::DirichletEnergy;
    let memory_bytes = analysis.memory_bytes(limits)?;
    let laplacian = GraphLaplacian::parse(&laplacian).map_err(map_error)?;
    let normalization = GraphEnergyNormalization::parse(&normalization).map_err(map_error)?;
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
            let summary =
                summarize_graph_signal_input(&input.nodes, &input.feature_names, &input.edges)
                    .map_err(|error| CliError::Input(error.to_string()))?;
            check_degrees(&summary, laplacian)?;
            if normalization == GraphEnergyNormalization::Signal {
                let mut sorted_nodes = input.nodes.iter().collect::<Vec<_>>();
                sorted_nodes.sort_by(|left, right| left.node_id.cmp(&right.node_id));
                check_variation(
                    sorted_nodes.iter().map(|node| node.signal.as_slice()),
                    input.feature_names.len(),
                    "graph signal mean overflowed",
                    "selected graph-energy normalization has a zero denominator",
                )?;
            }
            Ok(summary.graph_digest)
        },
        |prepared| GraphDirichletEnergy::new(prepared, laplacian, normalization, limits),
        GraphDirichletEnergy::execute,
        |analysis, output| analysis.validate(output).map_err(NodeError::decode),
    )
}

struct Requirements {
    component_edge_visits: u64,
    graph_digest: String,
}

struct GraphDirichletEnergy {
    analysis: GraphDirichletEnergySpec,
    requirements: Requirements,
    nodes_sha256: String,
    edges_sha256: String,
}

impl GraphDirichletEnergy {
    fn new(
        prepared: Prepared<GraphSignalNode, String>,
        laplacian: GraphLaplacian,
        normalization: GraphEnergyNormalization,
        limits: GraphSignalLimits,
    ) -> (Self, NodeContract) {
        let requirements = Requirements {
            component_edge_visits: prepared.component_edge_visits,
            graph_digest: prepared.summary,
        };
        let GraphInput {
            nodes,
            feature_names,
            edges,
        } = prepared.input;
        let analysis = GraphDirichletEnergySpec {
            nodes,
            feature_names,
            edges,
            laplacian,
            normalization,
            maximum_component_edge_visits: limits.maximum_component_edge_visits,
        };
        let GraphSignalLimits {
            maximum_nodes,
            maximum_edges,
            maximum_dimension,
            memory_budget_mib,
            ..
        } = limits;
        let laplacian = laplacian_name(analysis.laplacian);
        let normalization = normalization_name(analysis.normalization);
        let configuration_digest = ContentDigest::from_framed([
            b"marklab-graph-dirichlet-energy-configuration-v1".as_slice(),
            laplacian.as_bytes(),
            normalization.as_bytes(),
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
            "serial;unique-unordered-positive-weight-edges;quadratic-dirichlet-form;laplacian={laplacian};normalization={normalization};maximum_nodes={maximum_nodes};maximum_edges={maximum_edges};maximum_dimension={maximum_dimension};maximum_component_edge_visits={};memory_budget_mib={memory_budget_mib}",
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
                id: "graph-dirichlet-energy",
                kind: "graph_dirichlet_energy",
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
            || output.format != "marklab.graph_dirichlet_energy"
            || output.version != 1
            || output.node_count as usize != self.analysis.nodes.len()
            || output.edge_count as usize != self.analysis.edges.len()
            || output.signal_dimension as usize != self.analysis.feature_names.len()
            || output.feature_names != self.analysis.feature_names
            || output.laplacian != laplacian_name(self.analysis.laplacian)
            || output.normalization != normalization_name(self.analysis.normalization)
            || !output.numerator.is_finite()
            || output.numerator < 0.0
            || !output.denominator.is_finite()
            || output.denominator <= 0.0
            || !output.energy.is_finite()
            || output.energy.to_bits() != (output.numerator / output.denominator).to_bits()
            || output.graph_digest != self.requirements.graph_digest
            || output.edge_representation
                != "unique_unordered_edges_imply_symmetric_zero_diagonal_weight_matrix"
            || self.requirements.component_edge_visits > self.analysis.maximum_component_edge_visits
        {
            return Err(invalid("decoded graph Dirichlet energy identity differs"));
        }
        if self.analysis.normalization == GraphEnergyNormalization::None
            && output.denominator.to_bits() != 1.0_f64.to_bits()
        {
            return Err(invalid("decoded graph energy denominator differs"));
        }
        Ok(())
    }

    fn execute(&self) -> Result<Output, NodeError> {
        let result = graph_dirichlet_energy(self.analysis.clone()).map_err(NodeError::execution)?;
        Ok(Output {
            nodes_sha256: self.nodes_sha256.clone(),
            edges_sha256: self.edges_sha256.clone(),
            format: result.format.into(),
            version: result.version,
            node_count: result.node_count,
            edge_count: result.edge_count,
            signal_dimension: result.signal_dimension,
            feature_names: result.feature_names,
            laplacian: laplacian_name(result.laplacian).into(),
            normalization: normalization_name(result.normalization).into(),
            numerator: result.numerator,
            denominator: result.denominator,
            energy: result.energy,
            graph_digest: result.graph_digest,
            edge_representation: result.edge_representation.into(),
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
    laplacian: String,
    normalization: String,
    numerator: f64,
    denominator: f64,
    energy: f64,
    graph_digest: String,
    edge_representation: String,
}

fn normalization_name(value: GraphEnergyNormalization) -> &'static str {
    match value {
        GraphEnergyNormalization::None => "none",
        GraphEnergyNormalization::Signal => "signal",
        GraphEnergyNormalization::EdgeWeight => "edge_weight",
    }
}
