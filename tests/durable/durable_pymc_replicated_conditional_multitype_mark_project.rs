#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::conditional_marks::{segregated_and_mixed_groups, PATIENT_GROUPS},
    input_files::InputFiles,
};

#[test]
fn replicated_conditional_marks_replay_without_a_second_backend_execution() {
    let inputs = InputFiles::new(&[("--input", &segregated_and_mixed_groups())]);
    let fit = format!(
        "replicated-conditional-multitype-mark {PATIENT_GROUPS} --tune 750 --draws 1000 \
         --target-accept 0.95 --maximum-tree-depth 12"
    );
    inputs.assert_replays(&fit);
    inputs.assert_needs_backend(
        &fit.replace("--interaction-prior-sd 1 ", "--interaction-prior-sd 1.5 "),
    );
}
