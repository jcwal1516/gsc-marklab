#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::conditional_marks::{segregated_and_mixed_groups, PATIENT_GROUPS},
    command::run,
};

#[test]
fn replicated_conditional_marks_recover_a_patient_level_interaction_shift() {
    let result = run(
        &format!(
            "bayes fit-replicated-conditional-multitype-mark {PATIENT_GROUPS} --tune 750 \
             --draws 1000 --target-accept 0.95 --maximum-tree-depth 12"
        ),
        segregated_and_mixed_groups(),
    );
    assert_eq!(
        result["format"],
        "marklab.replicated_conditional_multitype_mark_fit"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(result["patient_count"], 8);
    assert_eq!(result["pattern_count"], 16);
    assert_eq!(result["point_count"], 720);
    assert_eq!(result["type_count"], 3);
    assert_eq!(result["edge_count"], 1_936);
    assert_eq!(result["group_ids"], serde_json::json!(["MSS", "MSI"]));
    assert_eq!(
        result["null_model"],
        "zero_patient_population_group_shift_in_fixed_location_conditional_mark_affinity"
    );
    let shifts = result["group_affinity_shifts"].as_array().unwrap();
    assert_eq!(shifts.len(), 3);
    assert!(
        shifts
            .iter()
            .all(|row| row["contrast"]["interval_lower"].as_f64().unwrap() > 0.0),
        "{shifts:?}"
    );
    for check in result["pattern_checks"].as_array().unwrap() {
        let pattern = check["pattern_id"].as_str().unwrap();
        let expected_same = if pattern.starts_with("MSS-") { 114 } else { 30 };
        assert_eq!(
            check["observed_same_type_edges"].as_u64().unwrap(),
            expected_same,
            "the independent 5x3/15x3 grid edge oracle differs for {pattern}"
        );
    }
    assert_eq!(
        result["claim_status"],
        "experimental_patient_population_conditional_mark_pseudolikelihood"
    );
}
