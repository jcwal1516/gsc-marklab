#![cfg(feature = "cli")]

use crate::support::{bayes_inputs::joint_location_mark, input_files::InputFiles};

#[test]
fn joint_location_mark_fit_replays_without_three_more_backend_fits() {
    let (location, marks) = joint_location_mark::tables();
    let inputs = InputFiles::new(&[("--location-input", &location), ("--mark-input", &marks)]);
    inputs.assert_replays(&format!(
        "joint-replicated-location-mark {}",
        joint_location_mark::FIT
    ));
}
