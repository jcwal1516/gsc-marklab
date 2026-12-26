#![cfg(feature = "cli")]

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
    assert_eq!(result["scenarios"].as_array().unwrap().len(), 5);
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
