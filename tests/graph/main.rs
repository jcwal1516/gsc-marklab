//! Graph-based spatial statistics tests, built as one test binary.
//!
//! Each `mod` below is one test file in this directory; `tests/workspace_contract.rs` fails if a
//! file here is not declared. Shared files from `tests/support/` are declared once, in `support`.

#[cfg(feature = "cli")]
#[path = "../support"]
mod support {
    pub mod runtime_features;
}

mod graph_cellular_complex_cli;
mod graph_chebyshev_heat_cli;
mod graph_diffusion_wavelet_cli;
mod graph_dirichlet_energy_project_cli;
mod graph_group_centrality_cli;
mod graph_heat_cli;
mod graph_heterogeneous_cli;
mod graph_hodge_cli;
mod graph_hypergraph_cli;
mod graph_motif_cli;
mod graph_scattering_cli;
mod graph_smoothness_permutation_project_cli;
mod graph_sparse_radius_basis_cli;
mod graph_sparse_radius_diffusion_wavelet_cli;
mod graph_sparse_radius_fourier_energy_cli;
mod graph_sparse_radius_heat_cli;
mod graph_sparse_radius_heat_stability_cli;
mod graph_sparse_radius_scattering_cli;
mod graph_spectral_cli;
mod graph_spectrum_null_cli;
mod graph_validation_suite_cli;
mod graph_wavelet_cli;
