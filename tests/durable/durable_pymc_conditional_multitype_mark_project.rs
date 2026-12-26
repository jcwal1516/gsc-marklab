#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::conditional_marks::{segregated_types, ONE_PATTERN},
    input_files::InputFiles,
};

#[test]
fn conditional_multitype_mark_replays_without_second_backend_execution() {
    let inputs = InputFiles::new(&[("--input", &segregated_types())]);
    inputs.assert_replays(&format!(
        "conditional-multitype-mark {ONE_PATTERN} --chains 2 --maximum-types 4 \
         --maximum-tree-depth 12"
    ));
}
