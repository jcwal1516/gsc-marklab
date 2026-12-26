use super::replicated_arbitrary_window_lgcp_sbc::Kernel;
use crate::sbc::{scalar_sbc_diagnostics, scalar_sbc_replicate, NumpyroSbc};

pub const INFERRED_KERNEL: Kernel = Kernel {
    names: NumpyroSbc {
        label: "inferred-kernel replicated LGCP",
        request_format:
            "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_sbc_request",
        result_format:
            "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_sbc_result",
    },
    report_format: "marklab.replicated_arbitrary_window_lgcp_inferred_kernel_sbc",
    assumptions: &[
        "prior_generative_counts_use_the_exact_replicated_hierarchy",
        "kernel_amplitude_and_physical_length_are_drawn_from_declared_priors",
        "every_failed_replicate_is_retained_with_its_reason",
        "patients_not_patterns_nodes_or_cells_are_population_replicates",
    ],
};

scalar_sbc_replicate! {
    Replicate by quantity, after simulated_total_events {
        true_group_effect, group_effect_rank, group_effect_covered;
        true_patient_sd, patient_sd_rank, patient_sd_covered;
        true_pattern_sd, pattern_sd_rank, pattern_sd_covered;
        true_field_amplitude, field_amplitude_rank, field_amplitude_covered;
        true_field_length_scale_um, field_length_scale_um_rank, field_length_scale_um_covered;
        true_latent_node, latent_node_rank, latent_node_covered;
    }
}

scalar_sbc_diagnostics! {
    Diagnostics {
        group_effect,
        patient_sd,
        pattern_sd,
        field_amplitude,
        field_length_scale_um,
        latent_node,
    }
}
