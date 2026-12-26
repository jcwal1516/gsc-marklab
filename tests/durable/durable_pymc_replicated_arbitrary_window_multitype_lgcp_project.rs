#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{type_specific_group_shift, DESIGN, PRIORS, TYPES},
    input_files::InputFiles,
};

#[test]
fn replicated_multitype_lgcp_replays_without_a_second_backend_execution() {
    let inputs = InputFiles::new(&[("--input", &type_specific_group_shift())]);
    let result = inputs.assert_replays(&format!(
        "replicated-arbitrary-window-multitype-lgcp {DESIGN} {TYPES} {PRIORS} \
         --field-amplitude 0.05 --field-length-scale-um 1 --chains 2 --tune 1500 --draws 1500 \
         --target-accept 0.99 --seed 20260829 --maximum-total-node-type-rows 192 \
         --maximum-total-events 5000 --maximum-draw-node-type-work 576000 --timeout-seconds 300"
    ));
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(result["statistical_unit"], "patient");
}
