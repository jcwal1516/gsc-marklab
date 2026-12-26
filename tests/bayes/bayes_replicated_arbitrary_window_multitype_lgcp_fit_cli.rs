#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{type_specific_group_shift, DESIGN, PRIORS, TYPES},
    command::{reject, run},
};

#[test]
fn replicated_multitype_lgcp_recovers_a_type_specific_group_intensity_shift() {
    let result = run(&fit(192), type_specific_group_shift());
    assert_eq!(
        result["format"],
        "marklab.bayesian_replicated_arbitrary_window_multitype_lgcp_fit"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["patient_count"], 8);
    assert_eq!(result["pattern_count"], 16);
    assert_eq!(result["type_count"], 3);
    assert_eq!(result["total_node_count"], 64);
    assert_eq!(result["total_node_type_row_count"], 192);
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(
        result["likelihood"],
        "independent_type_specific_poisson_intensities_over_one_shared_exact_window"
    );
    let types = result["type_posteriors"].as_array().unwrap();
    let a = types.iter().find(|row| row["type_id"] == "A").unwrap();
    assert!(a["group_effect"]["interval_lower"].as_f64().unwrap() > 0.0);
    let pair = result["group_effect_differences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["type_a"] == "A" && row["type_b"] == "B")
        .unwrap();
    assert!(pair["difference"]["interval_lower"].as_f64().unwrap() > 0.0);
    assert_eq!(result["diagnostics"]["divergences"], 0);
}

#[test]
fn replicated_multitype_lgcp_rejects_incomplete_types_and_one_short_row_work() {
    let csv = type_specific_group_shift();
    let mut removed = false;
    let incomplete_csv = csv
        .lines()
        .filter(|line| {
            if !removed && line.contains("q-0,B,") {
                removed = true;
                false
            } else {
                true
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    reject(
        &fit(192),
        format!("{incomplete_csv}\n"),
        "requires every type exactly once",
    );
    reject(&fit(191), &csv, "hierarchy or work ceiling differs");
}

#[test]
fn replicated_multitype_lgcp_rejects_a_single_chain() {
    reject(
        &fit(192).replace("--chains 2", "--chains 1"),
        type_specific_group_shift(),
        "NUTS requires between 2 and 8 chains",
    );
}

fn fit(maximum_rows: usize) -> String {
    format!(
        "bayes fit-replicated-arbitrary-window-multitype-lgcp {DESIGN} {TYPES} {PRIORS} \
         --field-amplitude 0.05 --field-length-scale-um 1 --chains 2 --tune 1500 --draws 1500 \
         --target-accept 0.99 --seed 20260829 --maximum-total-node-type-rows {maximum_rows} \
         --maximum-total-events 5000 --maximum-draw-node-type-work 576000 --timeout-seconds 300"
    )
}
