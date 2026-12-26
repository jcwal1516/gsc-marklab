#[path = "../support"]
mod support {
    #[cfg(feature = "cli")]
    #[allow(dead_code)]
    pub mod command;
    #[allow(dead_code)]
    pub mod declared_scalar;
    #[allow(dead_code)]
    pub mod durable_node;
    #[allow(dead_code)]
    pub mod mark_columns;
    #[cfg(feature = "cli")]
    #[allow(dead_code)]
    pub mod project_cli;

    pub(crate) use declared_scalar::pattern_fixture as pattern;
}

mod arbitrary_window_ipp_cli;
mod classical_spatial_cli;
mod classical_spatial_domain;
mod classical_spatial_workflow;
mod engine_spectrum;
mod fixtures;
mod inhomogeneous_categorical_cross_g_cross_fit_project_cli;
mod inhomogeneous_categorical_cross_pair_correlation_project_cli;
mod inhomogeneous_categorical_cross_pair_correlation_typed_workflow;
mod inhomogeneous_pair_correlation_project_cli;
mod inhomogeneous_pair_correlation_project_workflow;
mod inhomogeneous_pair_correlation_typed_workflow;
mod inhomogeneous_spatial_bandwidth_selection;
mod inhomogeneous_spatial_bandwidth_selection_project_cli;
mod inhomogeneous_spatial_bandwidth_selection_project_workflow;
mod inhomogeneous_spatial_calibration;
mod inhomogeneous_spatial_cross_fit;
mod inhomogeneous_spatial_cross_fit_project_cli;
mod inhomogeneous_spatial_project_cli;
mod inhomogeneous_spatial_project_workflow;
mod inhomogeneous_spatial_typed_workflow;
mod isotropic_categorical_cross_pair_correlation_project_cli;
mod isotropic_pair_correlation_project_cli;
mod isotropic_pair_correlation_project_workflow;
mod isotropic_pair_correlation_typed_workflow;
mod isotropic_spatial_project_cli;
mod isotropic_spatial_project_workflow;
mod isotropic_spatial_typed_workflow;
mod nearest_space_calibration;
mod nearest_space_cli;
mod nearest_space_domain;
mod nematic_orientation;
mod pair_correlation_project_workflow;
mod pair_correlation_typed_workflow;
mod piecewise_compartment_spatial_project_cli;
mod piecewise_compartment_spatial_project_workflow;
mod piecewise_compartment_spatial_typed_workflow;
mod robust_inhomogeneous_categorical_cross_pair_correlation_project_cli;
mod structure_descriptors;
mod translation_categorical_cross_pair_correlation_project_cli;
mod translation_pair_correlation_project_cli;
mod translation_pair_correlation_project_workflow;
mod translation_pair_correlation_typed_workflow;
mod translation_spatial_project_cli;
mod translation_spatial_project_workflow;
mod translation_spatial_typed_workflow;
