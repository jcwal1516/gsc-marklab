#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{rising_types, DESIGN, TYPES, TYPES_SBC},
    command::run,
};

#[test]
fn multitype_exact_window_sbc_retains_five_scenarios_ranks_and_spatial_ppc() {
    let result = run(
        &format!(
            "bayes replicated-arbitrary-window-multitype-lgcp-inferred-kernel-sbc {DESIGN} \
             {TYPES} {TYPES_SBC}"
        ),
        rising_types(),
    );
    assert_eq!(
        result["format"],
        "marklab.replicated_arbitrary_window_multitype_lgcp_inferred_kernel_sbc"
    );
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(result["scenario_dispositions"].as_array().unwrap().len(), 5);
    assert!(
        result["scenario_dispositions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["status"] == "complete")
            .count()
            >= 4,
        "{result}"
    );
    let scenarios = result["scenario_dispositions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["scenario"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        scenarios,
        [
            "positive",
            "null",
            "weak_identification",
            "boundary",
            "misspecified"
        ]
    );
    assert_eq!(
        result["scenario_dispositions"][1]["truth"]["group_effect_difference"],
        0.0
    );
    for row in result["scenario_dispositions"].as_array().unwrap() {
        assert!(row["status"] == "complete" || row["status"] == "failed");
        if row["status"] == "complete" {
            assert!(row["ranks"]["field_length_scale_um"].as_u64().unwrap() <= 200);
            for diagnostic in [
                "counts",
                "cross_type_enrichment",
                "mark_proportions",
                "clustering",
            ] {
                assert!(
                    row["posterior_predictive"][diagnostic]["two_sided_tail_probability"]
                        .as_f64()
                        .unwrap()
                        .is_finite()
                );
            }
        } else {
            assert!(!row["failure_reason"].as_str().unwrap().is_empty());
        }
    }
    assert_eq!(
        result["cross_type_dependence_estimand"],
        "not_estimated_current_model_uses_conditionally_independent_type_fields"
    );
    assert_eq!(
        result["pattern_representation"],
        "complete_quadrature_resolved_counting_measure_on_exact_window"
    );
    assert_eq!(result["backend"]["name"], "numpyro");
    assert_eq!(
        result["claim_status"],
        "experimental_multitype_sbc_diagnostic"
    );
}
