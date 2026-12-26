#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{type_specific_group_shift, DESIGN, PRIORS, TYPES},
    input_files::InputFiles,
};

#[test]
fn pymc_and_numpyro_agree_on_the_same_inferred_multitype_kernel() {
    let mut inputs = InputFiles::new(&[("--input", &type_specific_group_shift())]);
    let options = format!(
        "{DESIGN} {TYPES} {PRIORS} --field-amplitude-prior-scale 0.5 \
         --field-length-scale-prior-scale-um 2 --chains 2 --tune 1500 --draws 1500 \
         --target-accept 0.95 --seed 20260829 --maximum-total-node-type-rows 192 \
         --maximum-total-events 5000 --maximum-draw-node-type-work 576000 \
         --maximum-kernel-cube-work 1024 --maximum-tree-depth 13 --timeout-seconds 300"
    );

    let pymc = inputs.run_bytes(&format!(
        "bayes fit-replicated-arbitrary-window-multitype-lgcp-inferred-kernel {options}"
    ));
    inputs.write("--pymc-result", pymc);

    let result = inputs.run(&format!(
        "bayes replicated-arbitrary-window-multitype-lgcp-inferred-kernel-agreement {options} \
         --maximum-standardized-difference 5 --minimum-parameter-tolerance 0.12 \
         --minimum-field-tolerance 0.2 --numpyro-maximum-tree-depth 13"
    ));
    assert_eq!(
        result["format"],
        "marklab.replicated_arbitrary_window_multitype_lgcp_inferred_kernel_backend_agreement"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["pymc"]["backend"]["name"], "pymc");
    assert_eq!(result["numpyro"]["backend"]["name"], "numpyro");
    for category in [
        "type_parameters",
        "kernel_parameters",
        "group_effect_differences",
        "patient_type_effects",
        "pattern_type_effects",
        "latent_effects",
        "expected_counts",
    ] {
        assert_eq!(
            result["comparison"][category]["passes"], true,
            "{category}: {result}"
        );
    }
    assert_eq!(result["comparison"]["type_parameters"]["element_count"], 15);
    assert_eq!(
        result["comparison"]["kernel_parameters"]["element_count"],
        2
    );
    assert_eq!(result["comparison"]["latent_effects"]["element_count"], 192);
    assert_eq!(
        result["comparison"]["expected_counts"]["element_count"],
        192
    );
    assert_eq!(result["statistical_unit"], "patient");
}
