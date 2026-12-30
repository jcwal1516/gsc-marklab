#[cfg(feature = "cli")]
#[path = "../support"]
mod support {
    pub mod adaptive_window_spde_fixture;
    #[allow(dead_code)]
    pub mod bayes_inputs;
    #[allow(dead_code)]
    pub mod command;
    #[allow(dead_code)]
    pub mod input_files;
    pub mod joint_location_embedding_fixture;
    pub mod local_multivariate_moran_fixture;
    pub mod nested_field_rows;
    #[allow(dead_code)]
    pub mod project_cli;
    pub mod worker_sources;
}

#[cfg(feature = "cli")]
#[allow(dead_code)]
#[path = "../contracts/analyze_inputs.rs"]
mod analyze_inputs;

mod durable_adaptive_window_spde_project;
mod durable_arbitrary_window_ipp_project;
mod durable_arbitrary_window_ipp_spatial_ppc_project;
mod durable_causal_interference_project;
mod durable_classical_project;
mod durable_cohort_margin_inference_project;
mod durable_gaussian_crossed_nested_hierarchy_project;
mod durable_gaussian_eig_project;
mod durable_graph_motif_summary_project;
mod durable_gudhi_witness_bottleneck_stability_project;
mod durable_gudhi_witness_project;
mod durable_gudhi_witness_stability_project;
mod durable_large_results_project;
mod durable_local_multivariate_moran_project;
mod durable_longitudinal_kalman_project;
mod durable_marked_prepost_project;
mod durable_max_t_calibration_project;
mod durable_nonstationary_adaptive_window_spde_project;
mod durable_numpyro_correlated_multitype_lgcp_project;
mod durable_numpyro_joint_location_embedding_project;
mod durable_numpyro_joint_location_mark_project;
mod durable_numpyro_multitype_lgcp_sbc_project;
mod durable_numpyro_robust_joint_location_embedding_project;
mod durable_ordinal_site_heldout_comparison_project;
mod durable_patient_nested_fields_project;
mod durable_pot_project;
mod durable_pymc_arbitrary_window_ipp_project;
mod durable_pymc_arbitrary_window_lgcp_project;
mod durable_pymc_beta_binomial_group_gender_project;
mod durable_pymc_beta_binomial_group_gender_slide_project;
mod durable_pymc_beta_binomial_group_project;
mod durable_pymc_beta_binomial_project;
mod durable_pymc_conditional_multitype_mark_project;
mod durable_pymc_dirichlet_multinomial_group_project;
mod durable_pymc_gridded_lgcp_project;
mod durable_pymc_hierarchical_project;
mod durable_pymc_hurdle_beta_binomial_group_project;
mod durable_pymc_nonproportional_ordinal_group_site_project;
mod durable_pymc_ordinal_group_project;
mod durable_pymc_ordinal_group_site_hierarchy_project;
mod durable_pymc_project;
mod durable_pymc_replicated_arbitrary_window_lgcp_inferred_kernel_project;
mod durable_pymc_replicated_arbitrary_window_lgcp_project;
mod durable_pymc_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_project;
mod durable_pymc_replicated_arbitrary_window_multitype_lgcp_project;
mod durable_pymc_replicated_conditional_multitype_mark_project;
mod durable_pymc_student_t_hierarchy_project;
mod durable_region_retrieval_project;
mod durable_scipy_projected_embedding_variograms;
mod durable_smc_abc_project;
mod durable_sparse_radius_basis_project;
mod durable_sparse_radius_diffusion_wavelet_project;
mod durable_sparse_radius_fourier_energy_project;
mod durable_sparse_radius_heat_project;
mod durable_sparse_radius_heat_stability_project;
mod durable_sparse_radius_scattering_project;
mod durable_spatial3d_k_project;
mod durable_spatial3d_registered_longitudinal_project;
mod durable_spatial3d_registered_serial_project;
mod durable_spatial3d_voxel_window_k_project;
mod durable_spatial_varying_coefficient_project;
