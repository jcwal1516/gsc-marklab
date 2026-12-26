#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{separated_groups, DESIGN, PRIORS},
    input_files::InputFiles,
};

#[test]
fn replicated_exact_window_lgcp_replays_without_a_second_backend_execution() {
    let inputs = InputFiles::new(&[("--input", &separated_groups())]);
    let result = inputs.assert_replays(&format!(
        "replicated-arbitrary-window-lgcp {DESIGN} {PRIORS} --field-amplitude 0.1 \
         --field-length-scale-um 1 --chains 2 --tune 1500 --draws 1500 --target-accept 0.95 \
         --seed 16201 --maximum-total-events 1000 --maximum-draw-node-work 192000 \
         --timeout-seconds 240"
    ));
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(result["statistical_unit"], "patient");
}
