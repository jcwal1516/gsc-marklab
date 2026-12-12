use std::path::Path;

use marklab_bayes::sha256_hex;
use marklab_graph::{
    graph_dirichlet_energy, graph_smoothness_permutation_test, local_embedding_roughness,
    GraphDirichletEnergySpec, GraphEnergyNormalization, GraphLaplacian, GraphSignalError,
    GraphSmoothnessPermutationSpec, LocalEmbeddingRoughnessSpec,
};
use serde::Serialize;

use crate::codecs::graph_signal::{map_error, GraphInput, SignalNode};

use super::cli_schema::{
    GraphDirichletEnergyArgs, GraphSmoothnessPermutationTestArgs, LocalEmbeddingRoughnessArgs,
};
use super::{embedding_spatial, publish_json, CliError};

pub(super) fn run_energy(args: GraphDirichletEnergyArgs) -> Result<(), CliError> {
    run(&args.nodes, &args.edges, &args.out, |input| {
        graph_dirichlet_energy(GraphDirichletEnergySpec {
            nodes: input.nodes,
            feature_names: input.feature_names,
            edges: input.edges,
            laplacian: GraphLaplacian::parse(&args.laplacian)?,
            normalization: GraphEnergyNormalization::parse(&args.normalization)?,
            maximum_component_edge_visits: args.maximum_component_edge_visits,
        })
    })
}

pub(super) fn run_local(args: LocalEmbeddingRoughnessArgs) -> Result<(), CliError> {
    run(&args.nodes, &args.edges, &args.out, |input| {
        local_embedding_roughness(LocalEmbeddingRoughnessSpec {
            nodes: input.nodes,
            feature_names: input.feature_names,
            edges: input.edges,
            epsilon: args.epsilon,
            maximum_component_edge_visits: args.maximum_component_edge_visits,
        })
    })
}

pub(super) fn run_smoothness(args: GraphSmoothnessPermutationTestArgs) -> Result<(), CliError> {
    run(&args.nodes, &args.edges, &args.out, |input| {
        graph_smoothness_permutation_test(GraphSmoothnessPermutationSpec {
            nodes: input.nodes,
            feature_names: input.feature_names,
            edges: input.edges,
            laplacian: GraphLaplacian::parse(&args.laplacian)?,
            permutations: args.permutations,
            seed: args.seed,
            maximum_component_edge_visits: args.maximum_component_edge_visits,
        })
    })
}

fn run<N: SignalNode, T: Serialize>(
    nodes: &Path,
    edges: &Path,
    out: &Path,
    analyze: impl FnOnce(GraphInput<N>) -> Result<T, GraphSignalError>,
) -> Result<(), CliError> {
    let node_bytes = embedding_spatial::read(nodes)?;
    let edge_bytes = embedding_spatial::read(edges)?;
    let input = GraphInput::decode(&node_bytes, &edge_bytes)?;
    let result = analyze(input).map_err(map_error)?;
    publish_json(
        out,
        &Output {
            nodes_sha256: sha256_hex(&node_bytes),
            edges_sha256: sha256_hex(&edge_bytes),
            result,
        },
    )
}

#[derive(Serialize)]
struct Output<T> {
    nodes_sha256: String,
    edges_sha256: String,
    #[serde(flatten)]
    result: T,
}
