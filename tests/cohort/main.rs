#[cfg(feature = "cli")]
#[path = "../support"]
mod support {
    #[allow(dead_code)]
    pub mod command;
    pub mod nested_field_rows;
    #[allow(dead_code)]
    pub mod project_cli;
    pub mod runtime_features;
}

mod cohort_bootstrap_equivalence_cli;
mod cohort_cluster_covariate_cli;
mod cohort_cluster_covariate_project_cli;
mod cohort_cluster_permutation_cli;
mod cohort_covariate_matrix_permutation_cli;
mod cohort_covariate_permutation_cli;
mod cohort_energy_cli;
mod cohort_energy_project_cli;
mod cohort_equivalence_cli;
mod cohort_fingerprint_cli;
mod cohort_functional_equivalence_cli;
mod cohort_functional_permutation_cli;
mod cohort_hierarchical_bootstrap_cli;
mod cohort_hierarchical_bootstrap_project_cli;
mod cohort_hierarchical_max_t_cli;
mod cohort_hierarchical_max_t_project_cli;
mod cohort_max_t_calibration_cli;
mod cohort_max_t_cli;
mod cohort_max_t_project_cli;
mod cohort_mmd_cli;
mod cohort_mmd_project_cli;
mod cohort_multisite_covariate_cli;
mod cohort_multisite_covariate_project_cli;
mod cohort_multisite_inference_cli;
mod cohort_noninferiority_cli;
mod cohort_paired_max_t_cli;
mod cohort_paired_permutation_cli;
mod cohort_patient_nested_fields_cli;
mod cohort_permutation_cli;
mod cohort_region_compatibility_cli;
mod cohort_repeated_freedman_lane_cli;
#[cfg(feature = "cli")]
mod project_case;
