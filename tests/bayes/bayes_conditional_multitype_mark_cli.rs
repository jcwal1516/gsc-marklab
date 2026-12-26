#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::conditional_marks::{segregated_types, ONE_PATTERN},
    command::{reject, run},
};

fn fit(chains: u32) -> String {
    format!(
        "bayes fit-conditional-multitype-mark {ONE_PATTERN} --chains {chains} --maximum-types 4 \
         --maximum-tree-depth 12"
    )
}

#[test]
fn conditional_multitype_mark_fit_rejects_a_single_chain() {
    reject(
        &fit(1),
        segregated_types(),
        "NUTS requires between 2 and 8 chains",
    );
}

#[test]
fn conditional_multitype_mark_fit_recovers_known_segregation() {
    let result = run(&fit(2), segregated_types());
    assert_eq!(result["format"], "marklab.conditional_multitype_mark_fit");
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["point_count"], 90);
    assert_eq!(result["type_count"], 3);
    assert_eq!(result["statistical_unit"], "one_fixed_location_pattern");
    assert_eq!(
        result["null_model"],
        "fixed_location_independent_categorical_labels_intercept_only"
    );
    assert!(
        result["comparison"]["mean_composite_log_score_improvement"]
            .as_f64()
            .unwrap()
            > 20.0,
        "{result}"
    );
    let affinities = result["pair_affinity_contrasts"].as_array().unwrap();
    assert_eq!(affinities.len(), 3);
    for row in affinities {
        assert!(
            row["contrast"]["interval_upper"].as_f64().unwrap() < 0.0,
            "{row}"
        );
    }
    assert_eq!(
        result["claim_status"],
        "experimental_conditional_mark_pseudolikelihood"
    );
}
