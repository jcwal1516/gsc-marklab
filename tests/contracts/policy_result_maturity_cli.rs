#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn maturity_only_downgrades_and_terminal_causal_failure_wins() {
    let input = serde_json::json!({
        "method_maturity": "validated",
        "mode": "approximate",
        "provenance_complete": true,
        "converged": true,
        "severe_diagnostic_failure": false,
        "approximation_error_validated": false,
        "predictive_clinical_claim": true,
        "external_validation_complete": false,
        "causal_claim": false,
        "causal_identification_supported": false,
        "bayesian": true,
        "sbc_complete": false,
        "posterior_predictive_complete": true
    });
    let first = run("policy determine-maturity", input.to_string());
    assert_eq!(first["policy"], "marklab_result_maturity_v1");
    assert_eq!(first["result_maturity"], "research_only");
    assert_eq!(
        first["reasons"],
        serde_json::json!([
            "approximate_mode_without_validated_error_or_calibration",
            "predictive_clinical_claim_without_external_validation",
            "bayesian_requirements_incomplete"
        ])
    );

    let input = serde_json::json!({
        "method_maturity": "validated",
        "mode": "exact",
        "provenance_complete": true,
        "converged": true,
        "severe_diagnostic_failure": false,
        "approximation_error_validated": true,
        "predictive_clinical_claim": false,
        "external_validation_complete": false,
        "causal_claim": true,
        "causal_identification_supported": false,
        "bayesian": false,
        "sbc_complete": false,
        "posterior_predictive_complete": false
    });
    let terminal = run("policy determine-maturity", input.to_string());
    assert_eq!(terminal["result_maturity"], "unsupported_for_claim");
    assert_eq!(
        terminal["reasons"],
        serde_json::json!(["causal_identification_unsupported"])
    );
}
