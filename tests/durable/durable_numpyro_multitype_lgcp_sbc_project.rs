#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{rising_types, DESIGN, TYPES, TYPES_SBC},
    input_files::InputFiles,
};

#[test]
fn multitype_sbc_replays_without_a_second_numpyro_execution() {
    let inputs = InputFiles::new(&[("--input", &rising_types())]);
    let value = inputs.assert_replays(&format!(
        "replicated-arbitrary-window-multitype-lgcp-inferred-kernel-sbc {DESIGN} {TYPES} \
         {TYPES_SBC}"
    ));
    assert_eq!(value["scenario_dispositions"].as_array().unwrap().len(), 5);
}
