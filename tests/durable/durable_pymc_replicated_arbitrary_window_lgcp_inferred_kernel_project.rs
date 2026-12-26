#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{separated_groups, DESIGN, PRIORS},
    input_files::InputFiles,
};

#[test]
fn inferred_kernel_replicated_lgcp_replays_without_second_backend_execution() {
    let inputs = InputFiles::new(&[("--input", &separated_groups())]);
    let result = inputs.assert_replays(&format!(
        "replicated-arbitrary-window-lgcp-inferred-kernel {DESIGN} {PRIORS} \
         --field-amplitude-prior-scale 0.5 --field-length-scale-prior-scale-um 2 --chains 2 \
         --tune 1500 --draws 1500 --target-accept 0.95 --seed 16211 --maximum-total-events 1000 \
         --maximum-draw-node-work 192000 --maximum-kernel-cube-work 1024 \
         --maximum-tree-depth 13 --timeout-seconds 300"
    ));
    assert_eq!(result["fit_state"], "complete");
    assert_eq!(result["statistical_unit"], "patient");
    assert!(
        result["posterior"]["field_length_scale_um"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
}
