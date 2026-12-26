mod model;
mod numerical;
mod planning;
mod workflow;

#[cfg(test)]
mod tests;

pub use model::{
    GraphSparseRadiusBasisResult, GraphSparseRadiusBasisSpec, SparseRadiusBasisComponent,
    SparseRadiusBasisMode,
};
pub use workflow::graph_sparse_radius_basis_workflow;

pub(crate) use model::cutoff_is_invalid;
pub(crate) use workflow::eigenvalue_cluster_tolerance;

pub(crate) const BASIS_METHOD: &str =
    "component_zero_modes_plus_shifted_laplacian_subspace_iteration_ritz";
pub(crate) const COMPONENT_POLICY: &str =
    "retain_complete_component_zero_eigenspace_then_global_low_modes";
pub(crate) const EIGENVALUE_CLUSTER_POLICY: &str =
    "adjacent_ritz_intervals_overlap_under_two_residuals_plus_roundoff";
