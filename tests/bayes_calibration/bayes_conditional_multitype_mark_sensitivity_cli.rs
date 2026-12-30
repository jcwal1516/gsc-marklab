#![cfg(feature = "cli")]

use serde_json::json;

use crate::support::{
    bayes_inputs::conditional_marks::{segregated_types, ONE_PATTERN},
    command::run,
};

#[test]
fn conditional_multitype_mark_reports_fixed_prior_scale_sensitivity() {
    let result = run(
        &format!(
            "bayes conditional-multitype-mark-sensitivity {ONE_PATTERN} --chains 4 \
             --maximum-types 3 --maximum-total-draw-parameter-work 150000 \
             --maximum-tree-depth 12 --materiality-threshold-sd 1"
        ),
        segregated_types(),
    );
    assert_eq!(
        result["format"],
        "marklab.conditional_multitype_mark_prior_sensitivity"
    );
    let scenarios = result["scenarios"].as_array().unwrap().iter();
    let priors = scenarios.map(|row| {
        json!([
            row["scenario"],
            row["intercept_prior_sd"],
            row["interaction_prior_sd"]
        ])
    });
    assert_eq!(
        priors.collect::<Vec<_>>(),
        [
            json!(["baseline", 2.0, 1.0]),
            json!(["intercept_sd_lower", 1.0, 1.0]),
            json!(["intercept_sd_upper", 4.0, 1.0]),
            json!(["interaction_sd_lower", 2.0, 0.5]),
            json!(["interaction_sd_upper", 2.0, 2.0]),
        ]
    );
    assert_eq!(result["baseline_scenario"], "baseline");
    let diagnostics = result["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .map(|scenario| {
            format!(
                "intercept prior SD={}, interaction prior SD={}: {}",
                scenario["intercept_prior_sd"],
                scenario["interaction_prior_sd"],
                scenario["result"]["diagnostics"]
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(result["fit_state"], "complete", "{diagnostics}");
    assert_eq!(result["sensitivity_status"], "material_prior_sensitivity");
}
