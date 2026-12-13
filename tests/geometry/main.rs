//! 3-D spatial statistics, registration and topology tests, built as one test binary.
//!
//! Each `mod` below is one test file in this directory; `tests/workspace_contract.rs` fails if a
//! file here is not declared.

mod registration_atlas_cli;
mod registration_landmark_uncertainty_cli;
mod registration_lddmm_cli;
mod registration_nonrigid_cli;
mod registration_probabilistic_svf_cli;
mod registration_svf_cli;
mod spatial3d_advanced_validation_cli;
mod spatial3d_alpha_complex_cli;
mod spatial3d_clone_models_cli;
mod spatial3d_deformation_biology_cli;
mod spatial3d_graph_cli;
mod spatial3d_k_function_cli;
mod spatial3d_registered_longitudinal_k_cli;
mod spatial3d_registered_serial_voxel_k_cli;
mod spatial3d_serial_stack_cli;
mod spatial3d_voxel_window_k_cli;
mod spatial3d_weighted_k_cli;
mod topology_alpha_persistence_cli;
mod topology_compare_persistence_cli;
mod topology_connectivity_cli;
mod topology_raster_morphology_cli;
mod topology_stability_cli;
mod topology_validation_suite_cli;
mod topology_witness_bottleneck_stability_cli;
mod topology_witness_persistence_cli;
mod topology_witness_persistence_stability_cli;
