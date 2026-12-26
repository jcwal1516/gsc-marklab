#![cfg(feature = "cli")]

use super::cohort_multisite_covariate_project_cli::table;
use crate::support::command::run;

#[test]
fn multisite_covariate_cli_pools_adjusted_within_site_patient_effects() {
    let result = run(
        "cohort multisite-covariate-contrast --group-a A --group-b B --model fixed-effect \
         --alpha 0.05",
        table(),
    );
    assert_eq!(
        result["format"],
        "marklab.cohort_multisite_covariate_contrast"
    );
    assert_eq!(result["version"], 1);
    assert_eq!(result["design"]["population_unit"], "patient");
    assert_eq!(
        result["design"]["site_effect"],
        "adjusted_group_a_indicator"
    );
    assert_eq!(
        result["covariates"]["names"],
        serde_json::json!(["age", "batch"])
    );
    assert_eq!(result["sites"].as_array().expect("sites").len(), 3);
    for site in result["sites"].as_array().expect("sites") {
        assert!((site["effect"].as_f64().expect("effect") - 3.0).abs() < 1e-12);
        assert_eq!(site["group_a_patients"], 4);
        assert_eq!(site["group_b_patients"], 4);
        assert_eq!(site["residual_degrees_of_freedom"], 4);
    }
    assert!((result["pooled"]["pooled_effect"].as_f64().expect("pooled") - 3.0).abs() < 1e-12);
    assert_eq!(result["pooled"]["total_patient_count"], 24);
}
