#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{correlated_types, CORRELATED_TYPES},
    input_files::InputFiles,
};

#[test]
fn correlated_multitype_lgcp_replays_without_a_second_numpyro_execution() {
    let inputs = InputFiles::new(&[("--input", &correlated_types())]);
    let value = inputs.assert_replays(&format!(
        "correlated-replicated-arbitrary-window-multitype-lgcp {CORRELATED_TYPES}"
    ));
    assert_eq!(
        value["cross_type_correlations"].as_array().unwrap().len(),
        3
    );
}
