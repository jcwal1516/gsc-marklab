#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{type_specific_group_shift, DESIGN, PRIORS, TYPES},
    input_files::InputFiles,
};

#[test]
fn inferred_multitype_kernel_replays_without_a_second_backend_execution() {
    let inputs = InputFiles::new(&[("--input", &type_specific_group_shift())]);
    let result = inputs.assert_replays(&format!(
        "replicated-arbitrary-window-multitype-lgcp-inferred-kernel {DESIGN} {TYPES} {PRIORS} \
         --field-amplitude-prior-scale 0.5 --field-length-scale-prior-scale-um 2 --chains 2 \
         --tune 1500 --draws 1500 --target-accept 0.99 --seed 20260829 \
         --maximum-total-node-type-rows 192 --maximum-total-events 5000 \
         --maximum-draw-node-type-work 576000 --maximum-kernel-cube-work 1024 \
         --maximum-tree-depth 13 --timeout-seconds 300"
    ));
    assert_eq!(
        result["fit_state"], "complete",
        "diagnostics: {}",
        result["diagnostics"]
    );
    assert_eq!(result["statistical_unit"], "patient");
}
