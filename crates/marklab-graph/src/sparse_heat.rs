use serde::{Deserialize, Serialize};

use crate::{
    filter::{chebyshev_recurrence, select_heat_approximation, HeatApproximation},
    sparse_radius_graph::{
        build_sparse_radius_graph, graph_digest, laplacian_product, radius_controls_are_valid,
        SPARSE_GRAPH_RULE, SPARSE_LAPLACIAN_KIND,
    },
    GraphError, GraphNodeInput,
};
use marklab_core::backend::ClaimStatus;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphSparseRadiusHeatSpec {
    pub nodes: Vec<GraphNodeInput>,
    pub radius_um: f64,
    pub time: f64,
    pub tolerance: f64,
    pub maximum_order: usize,
    pub maximum_nodes: usize,
    pub maximum_candidate_pairs: u64,
    pub maximum_edges: u64,
    pub maximum_matrix_vector_work: u64,
    pub maximum_working_bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphSparseRadiusHeatResult {
    pub format: String,
    pub version: u32,
    pub graph_digest: String,
    pub graph_rule: String,
    pub laplacian_kind: String,
    pub node_count: usize,
    pub edge_count: u64,
    pub isolated_node_count: usize,
    pub radius_um: f64,
    pub time: f64,
    pub spectral_upper_bound: f64,
    pub selected_order: usize,
    pub coefficients: Vec<f64>,
    pub estimated_tail_bound: f64,
    pub verified_grid_error: f64,
    pub tolerance: f64,
    pub filtered_signal: Vec<f64>,
    pub signal_l2_norm: f64,
    pub diagnostic_l2_error_bound: f64,
    pub candidate_pair_evaluations: u64,
    pub matrix_vector_products: usize,
    pub matrix_vector_work: u64,
    pub working_bytes: u64,
    pub claim_status: ClaimStatus,
}

impl GraphSparseRadiusHeatResult {
    pub(crate) fn work(&self) -> HeatWork {
        HeatWork {
            candidate_pairs: self.candidate_pair_evaluations,
            matrix_vector: self.matrix_vector_work,
        }
    }

    pub fn validate_for_spec(&self, spec: &GraphSparseRadiusHeatSpec) -> Result<(), GraphError> {
        if self.format != "marklab.graph_sparse_radius_heat"
            || self.version != 1
            || self.graph_rule != SPARSE_GRAPH_RULE
            || self.laplacian_kind != SPARSE_LAPLACIAN_KIND
            || self.claim_status != ClaimStatus::ExperimentalSparseGraphSignal
            || self.node_count != spec.nodes.len()
            || self.filtered_signal.len() != spec.nodes.len()
            || self.radius_um.to_bits() != spec.radius_um.to_bits()
            || self.time.to_bits() != spec.time.to_bits()
            || self.tolerance.to_bits() != spec.tolerance.to_bits()
            || self.selected_order == 0
            || self.selected_order > spec.maximum_order
            || self.coefficients.len() != self.selected_order + 1
            || self.edge_count > spec.maximum_edges
            || self.candidate_pair_evaluations > spec.maximum_candidate_pairs
            || self.matrix_vector_work > spec.maximum_matrix_vector_work
            || self.working_bytes > spec.maximum_working_bytes
            || self.matrix_vector_products != self.selected_order
            || !marklab_core::backend::is_sha256(&self.graph_digest)
            || self
                .coefficients
                .iter()
                .chain(&self.filtered_signal)
                .chain([
                    &self.spectral_upper_bound,
                    &self.estimated_tail_bound,
                    &self.verified_grid_error,
                    &self.signal_l2_norm,
                    &self.diagnostic_l2_error_bound,
                ])
                .any(|value| !value.is_finite())
        {
            return Err(GraphError::Invalid(
                "sparse radius heat result does not match its typed specification".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct HeatWork {
    pub(crate) candidate_pairs: u64,
    pub(crate) matrix_vector: u64,
}

impl HeatWork {
    pub(crate) fn add(&mut self, run: HeatWork) -> Result<(), GraphError> {
        self.candidate_pairs = self
            .candidate_pairs
            .checked_add(run.candidate_pairs)
            .ok_or_else(|| GraphError::Invalid("aggregate candidate work overflow".into()))?;
        self.matrix_vector = self
            .matrix_vector
            .checked_add(run.matrix_vector)
            .ok_or_else(|| GraphError::Invalid("aggregate matrix-vector work overflow".into()))?;
        Ok(())
    }
}

pub(crate) fn admit_aggregate_work(
    runs: u64,
    per_run: HeatWork,
    maximum: HeatWork,
) -> Result<(), GraphError> {
    for (kind, per_run, maximum) in [
        (
            "candidate",
            per_run.candidate_pairs,
            maximum.candidate_pairs,
        ),
        (
            "matrix-vector",
            per_run.matrix_vector,
            maximum.matrix_vector,
        ),
    ] {
        let planned = runs
            .checked_mul(per_run)
            .ok_or_else(|| GraphError::Invalid(format!("aggregate {kind} work overflow")))?;
        if planned > maximum {
            return Err(GraphError::Invalid(format!(
                "aggregate {kind} work exceeds caller maximum"
            )));
        }
    }
    Ok(())
}

pub fn graph_sparse_radius_heat_workflow(
    mut spec: GraphSparseRadiusHeatSpec,
) -> Result<GraphSparseRadiusHeatResult, GraphError> {
    validate(&spec)?;
    let graph = build_sparse_radius_graph(
        std::mem::take(&mut spec.nodes),
        spec.radius_um,
        spec.maximum_nodes,
        spec.maximum_candidate_pairs,
        spec.maximum_edges,
    )?;
    spec.nodes = graph.nodes;
    let edges = graph.edges;
    let degrees = graph.degrees;
    let candidates = graph.candidate_pair_evaluations;
    let maximum_degree = degrees.iter().copied().max().unwrap_or(0);
    let spectral_upper_bound = 2.0 * f64::from(maximum_degree);
    let HeatApproximation {
        order: selected_order,
        coefficients,
        estimated_tail_bound,
        verified_grid_error,
    } = select_heat_approximation(
        spec.time,
        spectral_upper_bound,
        spec.maximum_order,
        spec.tolerance,
    )
    .ok_or_else(|| {
        GraphError::Invalid(
            "requested sparse heat tolerance was not achieved by maximum order".into(),
        )
    })?;
    let matrix_vector_work = (selected_order as u64)
        .checked_mul(
            (spec.nodes.len() as u64)
                .checked_add(
                    (edges.len() as u64)
                        .checked_mul(2)
                        .ok_or_else(|| GraphError::Invalid("matvec work overflow".into()))?,
                )
                .ok_or_else(|| GraphError::Invalid("matvec work overflow".into()))?,
        )
        .ok_or_else(|| GraphError::Invalid("matvec work overflow".into()))?;
    if matrix_vector_work > spec.maximum_matrix_vector_work {
        return Err(GraphError::Invalid(
            "matrix-vector work exceeds caller maximum".into(),
        ));
    }
    let working_bytes = conservative_working_bytes(
        spec.nodes.len(),
        edges.len(),
        graph.cell_count,
        coefficients.len(),
    )?;
    if working_bytes > spec.maximum_working_bytes {
        return Err(GraphError::Invalid(
            "sparse heat working bytes exceed caller maximum".into(),
        ));
    }
    let signal = spec
        .nodes
        .iter()
        .map(|node| node.signal)
        .collect::<Vec<_>>();
    let filtered_signal = sparse_chebyshev_apply(
        &degrees,
        &edges,
        spectral_upper_bound,
        &signal,
        &coefficients,
    )?;
    let signal_l2_norm = signal.iter().map(|value| value * value).sum::<f64>().sqrt();
    let diagnostic_l2_error_bound = signal_l2_norm * (estimated_tail_bound + verified_grid_error);
    if !signal_l2_norm.is_finite() || !diagnostic_l2_error_bound.is_finite() {
        return Err(GraphError::Numerical(
            "sparse heat error diagnostic is non-finite".into(),
        ));
    }
    Ok(GraphSparseRadiusHeatResult {
        format: "marklab.graph_sparse_radius_heat".into(),
        version: 1,
        graph_digest: graph_digest(&spec.nodes, &edges, spec.radius_um),
        graph_rule: SPARSE_GRAPH_RULE.into(),
        laplacian_kind: SPARSE_LAPLACIAN_KIND.into(),
        node_count: spec.nodes.len(),
        edge_count: edges.len() as u64,
        isolated_node_count: degrees.iter().filter(|degree| **degree == 0).count(),
        radius_um: spec.radius_um,
        time: spec.time,
        spectral_upper_bound,
        selected_order,
        coefficients,
        estimated_tail_bound,
        verified_grid_error,
        tolerance: spec.tolerance,
        filtered_signal,
        signal_l2_norm,
        diagnostic_l2_error_bound,
        candidate_pair_evaluations: candidates,
        matrix_vector_products: selected_order,
        matrix_vector_work,
        working_bytes,
        claim_status: ClaimStatus::ExperimentalSparseGraphSignal,
    })
}

fn validate(spec: &GraphSparseRadiusHeatSpec) -> Result<(), GraphError> {
    if !radius_controls_are_valid(
        spec.nodes.len(),
        spec.radius_um,
        spec.maximum_nodes,
        spec.maximum_candidate_pairs,
        spec.maximum_edges,
    ) || !spec.time.is_finite()
        || spec.time <= 0.0
        || !spec.tolerance.is_finite()
        || !(0.0..1.0).contains(&spec.tolerance)
        || !(1..=256).contains(&spec.maximum_order)
        || spec.maximum_matrix_vector_work == 0
        || spec.maximum_working_bytes == 0
    {
        return Err(GraphError::Invalid(
            "sparse radius heat controls or resource limits are invalid".into(),
        ));
    }
    Ok(())
}

fn conservative_working_bytes(
    nodes: usize,
    edges: usize,
    cells: usize,
    coefficients: usize,
) -> Result<u64, GraphError> {
    (nodes as u64)
        .checked_mul(320)
        .and_then(|value| value.checked_add((edges as u64).checked_mul(64)?))
        .and_then(|value| value.checked_add((cells as u64).checked_mul(128)?))
        .and_then(|value| value.checked_add((coefficients as u64).checked_mul(8)?))
        .ok_or_else(|| GraphError::Invalid("sparse heat working byte count overflow".into()))
}

fn sparse_chebyshev_apply(
    degrees: &[u32],
    edges: &[(usize, usize)],
    spectral_upper_bound: f64,
    input: &[f64],
    coefficients: &[f64],
) -> Result<Vec<f64>, GraphError> {
    chebyshev_recurrence(
        input,
        coefficients,
        |vector| scaled_laplacian_product(degrees, edges, spectral_upper_bound, vector),
        "sparse Chebyshev recurrence produced non-finite output",
    )
}

fn scaled_laplacian_product(
    degrees: &[u32],
    edges: &[(usize, usize)],
    spectral_upper_bound: f64,
    input: &[f64],
) -> Vec<f64> {
    let scale = 2.0 / spectral_upper_bound;
    laplacian_product(degrees, edges, input)
        .into_iter()
        .zip(input)
        .map(|(laplacian, value)| scale * laplacian - value)
        .collect()
}
