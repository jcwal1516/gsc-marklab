#[cfg(feature = "cli")]
#[path = "../support"]
mod support {
    #[allow(dead_code)]
    pub mod command;
}

mod causal_active_design_cli;
mod causal_active_validation_cli;
mod causal_bias_sensitivity_cli;
mod causal_exposure_mapping_cli;
mod causal_gaussian_eig_cli;
mod causal_manski_bounds_cli;
mod causal_observational_cli;
mod causal_perturbation_cli;
mod causal_randomized_interference_cli;
mod causal_rosenbaum_sensitivity_cli;
