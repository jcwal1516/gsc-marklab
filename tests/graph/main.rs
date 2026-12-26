#[cfg(feature = "cli")]
#[path = "../support"]
mod support {
    #[allow(dead_code)]
    pub mod command;
    #[allow(dead_code)]
    pub mod project_cli;
    pub mod runtime_features;
}

#[cfg(feature = "cli")]
mod fixtures;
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
