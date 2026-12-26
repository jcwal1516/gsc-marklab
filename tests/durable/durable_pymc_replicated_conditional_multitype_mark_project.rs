#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::conditional_marks::{segregated_and_mixed_groups, PATIENT_GROUPS},
    input_files::InputFiles,
};

#[test]
fn replicated_conditional_marks_replay_without_a_second_backend_execution() {
    let inputs = InputFiles::new(&[("--input", &segregated_and_mixed_groups())]);
    inputs.assert_replays(&format!(
        "replicated-conditional-multitype-mark {PATIENT_GROUPS} --tune 750 --draws 1000 \
         --target-accept 0.95 --maximum-tree-depth 12"
    ));
}
