//! Shared input admission and durable execution for graph-signal projects.
use std::{io, path::PathBuf};

use marklab_graph::{GraphLaplacian, GraphSignalInputSummary};
use marklab_workflow::NodeError;
use serde::{de::DeserializeOwned, Serialize};

use crate::codecs::graph_signal::{GraphInput, SignalNode};

use super::{
    cli_schema::GraphSignalLimits,
    durable::{self, NodeContract, Source, SourceNode},
    CliError, MAXIMUM_RESULT_BYTES,
};

#[derive(Clone, Copy)]
pub(super) enum Analysis {
    DirichletEnergy,
    Smoothness { permutations: u32 },
    LocalRoughness { epsilon: f64 },
}

impl Analysis {
    fn name(self) -> &'static str {
        match self {
            Self::DirichletEnergy => "graph Dirichlet energy",
            Self::Smoothness { .. } => "graph smoothness",
            Self::LocalRoughness { .. } => "local embedding roughness",
        }
    }

    fn source_label(self) -> &'static str {
        match self {
            Self::DirichletEnergy => "graph Dirichlet energy sources",
            Self::Smoothness { .. } => "graph smoothness sources",
            Self::LocalRoughness { .. } => "local embedding roughness sources",
        }
    }

    fn schema(self) -> &'static str {
        match self {
            Self::DirichletEnergy => "marklab.graph_dirichlet_energy",
            Self::Smoothness { .. } => "marklab.graph_smoothness_permutation_test",
            Self::LocalRoughness { .. } => "marklab.local_embedding_roughness",
        }
    }

    pub(super) fn memory_bytes(self, limits: GraphSignalLimits) -> Result<usize, CliError> {
        let bytes = limits
            .memory_budget_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| CliError::Input("--memory-budget-mib is too large".into()))?;
        if matches!(self, Self::LocalRoughness { epsilon } if !epsilon.is_finite() || epsilon <= 0.0)
            || limits.maximum_nodes < 2
            || limits.maximum_edges == 0
            || limits.maximum_dimension == 0
            || limits.maximum_component_edge_visits == 0
            || bytes == 0
        {
            let message = match self {
                Self::DirichletEnergy => "graph Dirichlet energy resource limits must be positive and admit at least two nodes",
                Self::Smoothness { .. } => "graph smoothness node, edge, dimension, work, and memory limits must be positive",
                Self::LocalRoughness { .. } => "local roughness epsilon and resource limits must be positive and admit at least two nodes",
            };
            return Err(CliError::Input(message.into()));
        }
        Ok(bytes)
    }

    fn check_dimensions<N>(
        self,
        input: &GraphInput<N>,
        limits: GraphSignalLimits,
    ) -> Result<(), CliError> {
        let prefix = if let Self::Smoothness { permutations } = self {
            if !(20..=10_000).contains(&permutations)
                || !(2..=100_000).contains(&input.nodes.len())
                || !(1..=128).contains(&input.feature_names.len())
                || input.edges.is_empty()
                || input.edges.len() > 1_000_000
            {
                return Err(CliError::Input(
                    "smoothness graph dimensions or permutation controls are invalid".into(),
                ));
            }
            "graph "
        } else {
            ""
        };
        if input.nodes.len() > limits.maximum_nodes {
            return Err(CliError::Input(format!(
                "{prefix}node count exceeds maximum_nodes {}",
                limits.maximum_nodes
            )));
        }
        if input.edges.len() > limits.maximum_edges {
            return Err(CliError::Input(format!(
                "{prefix}edge count exceeds maximum_edges {}",
                limits.maximum_edges
            )));
        }
        if input.feature_names.len() > limits.maximum_dimension {
            return Err(CliError::Input(format!(
                "{prefix}signal dimension exceeds maximum_dimension {}",
                limits.maximum_dimension
            )));
        }
        Ok(())
    }

    fn check_work<N>(self, input: &GraphInput<N>, maximum: u64) -> Result<u64, CliError> {
        let (passes, label) = match self {
            Self::Smoothness { permutations } => (u64::from(permutations) + 1, "smoothness"),
            Self::DirichletEnergy => (1, "graph Dirichlet energy"),
            Self::LocalRoughness { .. } => (1, "local roughness"),
        };
        let visits = passes
            .checked_mul(input.edges.len() as u64)
            .and_then(|value| value.checked_mul(input.feature_names.len() as u64))
            .ok_or_else(|| CliError::Input(format!("{label} work overflowed")))?;
        if visits > maximum || maximum > 250_000_000 {
            return Err(CliError::Input(format!(
                "{visits} component-edge visits exceed the declared or fixed resource bound"
            )));
        }
        Ok(visits)
    }

    fn retained_bytes<N>(
        self,
        input: &GraphInput<N>,
        source_bytes: usize,
    ) -> Result<usize, CliError> {
        let nodes = input.nodes.len();
        let edges = input.edges.len();
        let dimension = input.feature_names.len();
        if let Self::Smoothness { permutations } = self {
            let analysis = source_bytes
                .checked_add(nodes.saturating_mul(384 + dimension.saturating_mul(8)))
                .and_then(|value| value.checked_add(edges.saturating_mul(256)))
                .and_then(|value| value.checked_add(dimension.saturating_mul(128)))
                .ok_or_else(|| CliError::Input("graph analysis memory overflowed".into()))?;
            return analysis
                .checked_mul(2)
                .and_then(|value| value.checked_add(nodes.saturating_mul(128)))
                .and_then(|value| value.checked_add(edges.saturating_mul(64)))
                .and_then(|value| value.checked_add(permutations as usize * 16))
                .ok_or_else(|| {
                    CliError::Input("graph retained-memory estimate overflowed".into())
                });
        }
        let signal_bytes = nodes
            .checked_mul(dimension)
            .and_then(|value| value.checked_mul(2 * std::mem::size_of::<f64>()))
            .ok_or_else(|| CliError::Input("graph signal memory overflowed".into()))?;
        let label = if matches!(self, Self::DirichletEnergy) {
            "graph Dirichlet energy"
        } else {
            "local roughness"
        };
        source_bytes
            .checked_add(signal_bytes)
            .and_then(|value| value.checked_add(nodes.saturating_mul(768)))
            .and_then(|value| value.checked_add(edges.saturating_mul(256)))
            .and_then(|value| value.checked_add(dimension.saturating_mul(128)))
            .ok_or_else(|| CliError::Input(format!("{label} memory estimate overflowed")))
    }
}

pub(super) struct GraphProject {
    pub project: PathBuf,
    pub nodes: PathBuf,
    pub edges: PathBuf,
    pub out: PathBuf,
    pub limits: GraphSignalLimits,
    pub analysis: Analysis,
}

pub(super) struct Prepared<N, S> {
    pub input: GraphInput<N>,
    pub summary: S,
    pub component_edge_visits: u64,
    pub nodes_sha256: String,
    pub edges_sha256: String,
}

impl GraphProject {
    pub(super) fn run<N: SignalNode, S, P, O: Serialize + DeserializeOwned>(
        self,
        memory_bytes: usize,
        inspect: impl FnOnce(&GraphInput<N>) -> Result<S, CliError>,
        prepare: impl FnOnce(Prepared<N, S>) -> (P, NodeContract),
        execute: fn(&P) -> Result<O, NodeError>,
        validate: fn(&P, &O) -> Result<(), NodeError>,
    ) -> Result<(), CliError> {
        let (nodes_label, edges_label, nodes_kind, edges_kind) = match self.analysis {
            Analysis::Smoothness { .. } => (
                "graph source",
                "graph source",
                "application/vnd.marklab.source.stratified-graph-signals-csv;version=1",
                "application/vnd.marklab.source.graph-edges-csv;version=1",
            ),
            _ => (
                "graph node source",
                "graph edge source",
                "application/vnd.marklab.source.graph-signal-nodes-csv;version=1",
                "application/vnd.marklab.source.graph-signal-edges-csv;version=1",
            ),
        };
        let node_bytes = super::read_bounded(&self.nodes, memory_bytes, nodes_label)?;
        let edge_bytes = super::read_bounded(&self.edges, memory_bytes, edges_label)?;
        let source_bytes = node_bytes
            .len()
            .checked_add(edge_bytes.len())
            .ok_or_else(|| CliError::Input("graph source-byte total overflowed".into()))?;
        if source_bytes > memory_bytes {
            return Err(CliError::Input(
                "graph source files exceed the retained-memory budget".into(),
            ));
        }
        let sources = vec![
            Source::from_bytes(self.nodes, nodes_kind, &node_bytes)?,
            Source::from_bytes(self.edges, edges_kind, &edge_bytes)?,
        ];
        let input = GraphInput::<N>::decode(&node_bytes, &edge_bytes)?;
        self.analysis.check_dimensions(&input, self.limits)?;
        let summary = inspect(&input)?;
        let component_edge_visits = self
            .analysis
            .check_work(&input, self.limits.maximum_component_edge_visits)?;
        let retained = self.analysis.retained_bytes(&input, source_bytes)?;
        if retained > memory_bytes {
            return Err(CliError::Input(format!(
                "{} retained-memory estimate {retained} exceeds budget {memory_bytes}",
                self.analysis.name()
            )));
        }
        let label = self.analysis.source_label();
        Source::ensure_all_unchanged(&sources, label)?;
        drop(node_bytes);
        drop(edge_bytes);
        let (payload, contract) = prepare(Prepared {
            input,
            summary,
            component_edge_visits,
            nodes_sha256: sources[0].artifact().digest().to_string(),
            edges_sha256: sources[1].artifact().digest().to_string(),
        });
        let name = contract.id;
        let node = SourceNode::new(contract, label, sources, payload, execute, validate)?;
        let run = durable::execute_node(
            &self.project,
            &node,
            (self.analysis.schema(), 1),
            MAXIMUM_RESULT_BYTES,
        )?;
        durable::publish(name, &self.out, &run.output, run.cache_status)
    }
}

pub(super) fn check_degrees(
    summary: &GraphSignalInputSummary,
    laplacian: GraphLaplacian,
) -> Result<(), CliError> {
    if laplacian == GraphLaplacian::SymmetricNormalized && summary.neighbor_counts.contains(&0) {
        return Err(CliError::Input(
            "symmetric-normalized Laplacian requires positive degree at every node".into(),
        ));
    }
    Ok(())
}

/// Preserve each command's summation order: node ID for energy, input order for permutations.
pub(super) fn check_variation<'a>(
    signals: impl ExactSizeIterator<Item = &'a [f64]> + Clone,
    dimension: usize,
    sum_error: &'static str,
    denominator_error: &'static str,
) -> Result<(), CliError> {
    let mut means = vec![0.0; dimension];
    for signal in signals.clone() {
        for (mean, value) in means.iter_mut().zip(signal) {
            *mean += *value;
            if !mean.is_finite() {
                return Err(CliError::Input(sum_error.into()));
            }
        }
    }
    for mean in &mut means {
        *mean /= signals.len() as f64;
    }
    let mut variation = 0.0;
    for signal in signals {
        for (value, mean) in signal.iter().zip(&means) {
            variation += (value - mean) * (value - mean);
            if !variation.is_finite() {
                return Err(CliError::Input("graph signal variation overflowed".into()));
            }
        }
    }
    if variation <= 1e-14 {
        return Err(CliError::Input(denominator_error.into()));
    }
    Ok(())
}

pub(super) fn laplacian_name(value: GraphLaplacian) -> &'static str {
    match value {
        GraphLaplacian::Combinatorial => "combinatorial",
        GraphLaplacian::SymmetricNormalized => "symmetric_normalized",
    }
}

pub(super) fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
