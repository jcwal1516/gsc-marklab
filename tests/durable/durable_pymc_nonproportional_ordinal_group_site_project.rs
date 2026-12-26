#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::{nonproportional_ordinal_sites, NONPROPORTIONAL_ORDINAL},
    input_files::InputFiles,
};

#[test]
fn nonproportional_ordinal_replays_without_pymc() {
    let inputs = InputFiles::new(&[("--input", &nonproportional_ordinal_sites())]);
    let fit = |seed| {
        format!("nonproportional-ordinal-group-site {NONPROPORTIONAL_ORDINAL} --seed {seed}")
    };
    inputs.assert_replays(&fit(20260831));
    inputs.assert_needs_backend(&fit(20260901));
}
