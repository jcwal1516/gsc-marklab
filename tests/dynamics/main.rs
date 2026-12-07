//! Tissue simulation, simulation-based inference, neural point process and longitudinal
//! model tests, built as one test binary.
//!
//! Each `mod` below is one test file in this directory; `tests/workspace_contract.rs` fails if a
//! file here is not declared.

mod longitudinal_kalman_smooth_cli;
mod longitudinal_nonlinear_filter_cli;
mod longitudinal_particle_smooth_cli;
mod longitudinal_phylogenetic_spatial_association_cli;
mod neural_generative_validation_cli;
mod neural_point_process_cli;
mod neural_point_set_generators_cli;
mod neural_sbi_cli;
mod sbi_growth_front_sbc_cli;
mod sbi_posterior_predictive_lab_cli;
mod sbi_rejection_abc_growth_front_cli;
mod sbi_simulation_ood_cli;
mod sbi_smc_abc_growth_front_cli;
mod sbi_synthetic_likelihood_growth_front_cli;
mod simulation_agent_competition_cli;
mod simulation_growth_front_cli;
mod simulation_level_set_cli;
mod simulation_mechanistic_tissue_cli;
mod simulation_phase_field_cli;
mod simulation_reaction_diffusion_cli;
mod simulation_spatial_competition_cli;
mod simulation_summary_matching_cli;
mod simulation_vascular_transport_cli;
