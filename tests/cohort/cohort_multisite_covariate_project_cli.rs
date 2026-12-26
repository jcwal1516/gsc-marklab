#![cfg(feature = "cli")]

use super::project_case::ProjectCase;
use marklab_project::ContentDigest;

pub(super) fn table() -> String {
    let mut rows = String::from("patient_id,site_id,group,endpoint,covariate,value\n");
    let noise = [-1.0, 0.2, 0.8, -0.4];
    for (site_index, site) in ["site-a", "site-b", "site-c"].into_iter().enumerate() {
        for group in ["A", "B"] {
            for (index, noise) in noise.into_iter().enumerate() {
                let batch = (index % 2) as f64;
                let endpoint = site_index as f64
                    + 2.0 * index as f64
                    + 0.5 * batch
                    + noise
                    + if group == "A" { 3.0 } else { 0.0 };
                let patient = format!("{site}-{group}-{}", index + 1);
                rows.push_str(&format!(
                    "{patient},{site},{group},{endpoint},age,{index}\n"
                ));
                rows.push_str(&format!(
                    "{patient},{site},{group},{endpoint},batch,{batch}\n"
                ));
            }
        }
    }
    rows
}

#[test]
fn adjusted_multisite_contrast_is_bounded_then_replays_exact_direct_bytes() {
    let case = ProjectCase::new(
        "multisite-covariate-contrast",
        "--group-a A --group-b B --model fixed-effect --alpha 0.05",
        "--maximum-patients 24 --maximum-sites 3 --maximum-covariates 2 \
         --maximum-patient-covariate-cells 48 --maximum-ols-work 576 --memory-budget-mib 8",
        &table(),
    );
    case.assert_limited(
        "patients 24",
        "patients 23",
        "patient count 24 exceeds maximum_patients 23",
    );
    case.assert_limited("sites 3", "sites 2", "site count 3 exceeds maximum_sites 2");
    case.assert_limited(
        "covariates 2",
        "covariates 1",
        "covariate count 2 exceeds maximum_covariates 1",
    );
    case.assert_limited(
        "cells 48",
        "cells 47",
        "48 patient-covariate cells exceed maximum_patient_covariate_cells 47",
    );
    case.assert_limited(
        "work 576",
        "work 575",
        "576 OLS work units exceed maximum_ols_work 575",
    );

    case.assert_replays_direct();

    let alpha_bits = 0.05_f64.to_bits().to_string();
    let identity = case.assert_execution(
        "cohort-multisite-covariate",
        "cohort_multisite_covariate_contrast",
        "marklab-cohort-multisite-covariate-configuration-v1",
        &[
            "A",
            "B",
            "fixed-effect",
            &alpha_bits,
            "24",
            "3",
            "2",
            "48",
            "576",
            "8",
        ],
    );
    let execution_policy = format!(
        "serial;patient-unit;within-site-adjusted-ols;inverse-variance-pooling;model=fixed-effect;alpha_bits={alpha_bits};maximum_patients=24;maximum_sites=3;maximum_covariates=2;maximum_patient_covariate_cells=48;maximum_ols_work=576;memory_budget_mib=8"
    );
    assert_eq!(
        identity["execution_policy_digest"],
        ContentDigest::from_bytes(execution_policy.as_bytes()).to_string()
    );
}
