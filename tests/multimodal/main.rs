#[cfg(feature = "cli")]
#[path = "../support"]
mod support {
    #[allow(dead_code)]
    pub mod command;
}

mod multimodal_bayesian_pcca_cli;
mod multimodal_cli;
mod multimodal_dropout_robust_cli;
mod multimodal_hierarchical_factor_cli;
mod multimodal_joint_embedding_cli;
mod multimodal_joint_model_cli;
mod multimodal_kernel_fusion_cli;
mod multimodal_matrix_factor_cli;
mod multimodal_model_comparison_cli;
mod multimodal_mofa_cli;
mod multimodal_multiresolution_factor_cli;
mod multimodal_pcca_cli;
mod multimodal_spatial_latent_factor_cli;
mod multimodal_spatial_matrix_factor_cli;
mod multimodal_tensor_factor_cli;
mod multimodal_validation_suite_cli;
