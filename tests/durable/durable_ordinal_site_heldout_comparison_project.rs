#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::patient_models::nonproportional_ordinal_sites, input_files::InputFiles,
};

#[test]
fn heldout_comparison_replays_natively() {
    let inputs = InputFiles::new(&[("--input", &nonproportional_ordinal_sites())]);
    let compare = |smoothing| {
        format!(
            "ordinal-site-heldout-comparison --reference-group MSS --comparison-group MSI \
             --ordered-levels I,II,III,IV --smoothing {smoothing} \
             --optimizer-tolerance 0.000001 --maximum-optimizer-evaluations 200000"
        )
    };
    inputs.assert_replays(&compare(0.5));
    inputs.assert_executes_again(&compare(0.6));
}
