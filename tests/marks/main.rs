#[path = "../support"]
mod support {
    #[cfg(feature = "cli")]
    #[allow(dead_code)]
    pub mod command;
    pub mod declared_scalar;
    #[allow(dead_code)]
    pub mod durable_node;
    #[cfg(feature = "cli")]
    pub mod local_multivariate_moran_fixture;
    #[allow(dead_code)]
    pub mod mark_columns;
    #[cfg(feature = "cli")]
    #[allow(dead_code)]
    pub mod project_cli;
    #[cfg(feature = "cli")]
    pub mod runtime_features;
}

mod binary_nucleus_area_contrast;
mod categorical_codebook_interchange;
mod categorical_cooccurrence_cli;
mod categorical_cross_pair_correlation_project_cli;
mod categorical_cross_pair_correlation_typed_workflow;
mod categorical_enrichment_cli;
mod categorical_neighborhood_mixing_workflow;
mod categorical_pair_project_cli;
mod categorical_pair_project_workflow;
mod categorical_pair_typed_workflow;
mod categorical_support_mixing_workflow;
mod cell_fixtures;
mod compartment_cell_mixing_workflow;
mod compartment_contact_fraction_workflow;
mod compartment_fragmentation_workflow;
mod compartment_interface_profile_typed_workflow;
mod compartment_partition_domain;
mod continuous_mark_correlation_project_workflow;
mod continuous_mark_correlation_typed_workflow;
mod declared_marked_prepost;
mod declared_marked_workflow;
mod global_moran_project_workflow;
mod global_moran_typed_workflow;
mod kernel_mark_correlation_project_cli;
mod local_multivariate_moran_cli;
mod mark_weighted_k_project_workflow;
mod mark_weighted_k_typed_workflow;
mod ordinal_mark_composition_workflow;
mod ordinal_site_heldout_comparison_cli;
mod pair_fixtures;
mod partial_information_decomposition;
mod probability_pair_project_workflow;
mod probability_pair_typed_workflow;
mod probability_simplex_composition_workflow;
mod scalar_declarations;
mod scalar_mark_input;
mod scalar_variogram_project_cli;
mod soft_neighborhood_composition_workflow;
mod soft_pair_mixing_workflow;
mod top1_pair_mixing_bounds_workflow;
mod vector_semivariogram_project_cli;
