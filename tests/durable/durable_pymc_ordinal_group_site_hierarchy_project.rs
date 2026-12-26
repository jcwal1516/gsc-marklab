#![cfg(feature = "cli")]

use std::fmt::Write as _;

use crate::support::{bayes_inputs::patient_models::ORDINAL_GROUP_SITE, input_files::InputFiles};

#[test]
fn ordinal_site_hierarchy_replays_without_starting_pymc() {
    let mut csv = String::from("patient_id,site_id,group,outcome\n");
    for site in 0..8 {
        for patient in 0..4 {
            writeln!(
                csv,
                "s{site}-mss-{patient},s{site},MSS,{}",
                if (site + patient) % 4 == 0 { "II" } else { "I" }
            )
            .unwrap();
            writeln!(
                csv,
                "s{site}-msi-{patient},s{site},MSI,{}",
                if (site + patient) % 4 == 0 {
                    "III"
                } else {
                    "IV"
                }
            )
            .unwrap();
        }
    }
    let inputs = InputFiles::new(&[("--input", &csv)]);
    let fit = |seed| format!("ordinal-group-site-hierarchy {ORDINAL_GROUP_SITE} --seed {seed}");
    inputs.assert_replays(&fit(20260831));
    inputs.assert_needs_backend(&fit(20260901));
}
