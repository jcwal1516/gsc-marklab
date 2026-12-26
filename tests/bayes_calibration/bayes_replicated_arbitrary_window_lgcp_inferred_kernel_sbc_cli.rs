#![cfg(feature = "cli")]

use crate::{
    sbc_diagnostics::assert_every_replicate_is_ranked,
    support::{
        bayes_inputs::replicated_patterns::{constant_counts, DESIGN},
        command::run,
    },
};

#[test]
fn inferred_kernel_replicated_patient_lgcp_sbc_calibrates_hierarchy_kernel_and_field() {
    let result = run(
        &format!(
            "bayes replicated-arbitrary-window-lgcp-inferred-kernel-sbc {DESIGN} \
             --intercept-prior-mean 1 --intercept-prior-sd 0.5 --group-effect-prior-sd 0.5 \
             --covariate-effect-prior-sd 0.5 --patient-sd-prior-scale 0.3 \
             --pattern-sd-prior-scale 0.3 --field-amplitude-prior-scale 0.2 \
             --field-length-scale-prior-scale-um 1 --replicates 20 --chains 4 --tune 750 \
             --draws 1000 --target-accept 0.99 --seed 20260829 --maximum-total-events 1000 \
             --maximum-draw-node-work 256000 --maximum-kernel-cube-work 1024 \
             --maximum-tree-depth 12 --minimum-rank-uniformity-p-value 0.001 \
             --minimum-coverage-90 0.65 --maximum-coverage-90 1 --timeout-seconds 1800"
        ),
        constant_counts(),
    );
    assert_eq!(
        result["format"],
        "marklab.replicated_arbitrary_window_lgcp_inferred_kernel_sbc"
    );
    assert_eq!(
        result["fit_state"], "complete",
        "failures: {:#}\ndiagnostics: {:#}",
        result["failures"], result["diagnostics"]
    );
    assert_eq!(result["replicates"].as_array().unwrap().len(), 20);
    assert!(
        result["failures"].as_array().unwrap().is_empty(),
        "{result}"
    );
    assert_eq!(result["physical_latent_pattern_id"], "comparison-p0-s0");
    assert_eq!(result["physical_latent_node_id"], "q-0");
    assert_eq!(result["backend"]["name"], "numpyro");
    for parameter in [
        "group_effect",
        "patient_sd",
        "pattern_sd",
        "field_amplitude",
        "field_length_scale_um",
        "latent_node",
    ] {
        assert_every_replicate_is_ranked(&result["diagnostics"][parameter]);
    }
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(
        result["claim_status"],
        "experimental_simulation_calibration"
    );
}
