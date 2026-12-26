#![cfg(feature = "cli")]

use std::fmt::Write as _;

use crate::support::{bayes_inputs::patient_models::ORDINAL_GROUP_SITE, command::run};

#[test]
fn ordinal_site_hierarchy_recovers_patient_group_shift_with_site_variation() {
    let mut csv = String::from("patient_id,site_id,group,outcome\n");
    for site in 0..8 {
        for patient in 0..4 {
            let outcome = if (site + patient) % 4 == 0 { "II" } else { "I" };
            writeln!(csv, "s{site}-mss-{patient},s{site},MSS,{outcome}").expect("reference row");
        }
        for patient in 0..4 {
            let outcome = if (site + patient) % 4 == 0 {
                "III"
            } else {
                "IV"
            };
            writeln!(csv, "s{site}-msi-{patient},s{site},MSI,{outcome}").expect("comparison row");
        }
    }
    let result = run(
        &format!("bayes ordinal-group-site-hierarchy {ORDINAL_GROUP_SITE} --seed 20260831"),
        csv,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_ordinal_group_site_hierarchy"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["model"]["biological_unit"], "patient");
    assert_eq!(result["input"]["patient_count"], 64);
    assert_eq!(result["input"]["site_count"], 8);
    assert!(
        result["posterior"]["global_group_log_odds_effect"]["mean"]
            .as_f64()
            .unwrap()
            > 2.0
    );
    assert!(
        result["posterior"]["site_intercept_sd"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(
        result["posterior"]["site_group_slope_sd"]["mean"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert_eq!(result["diagnostics"]["divergences"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_patient_ordinal_site_varying_group_association"
    );
}
