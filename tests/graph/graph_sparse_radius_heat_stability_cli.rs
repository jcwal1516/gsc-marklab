#![cfg(feature = "cli")]

use super::fixtures::{line, LINE_SIGNAL};
use crate::support::command::{reject, run};

#[test]
fn sparse_heat_stability_has_an_exact_zero_jitter_oracle_and_aggregate_bounds() {
    let mut spec = serde_json::json!({
        "nodes": line(&LINE_SIGNAL),
        "radius_um": 1.1,
        "time": 0.35,
        "tolerance": 1e-8,
        "maximum_order": 64,
        "maximum_nodes": 5,
        "maximum_candidate_pairs": 10,
        "maximum_edges": 4,
        "maximum_matrix_vector_work": 10_000,
        "maximum_working_bytes": 16_384,
        "perturbation_replicates": 4,
        "maximum_coordinate_jitter_um": 0.0,
        "seed": 20260829,
        "maximum_total_candidate_pairs": 50,
        "maximum_total_matrix_vector_work": 50_000,
        "maximum_relative_l2_change": 0.0
    });

    let result = run("graph sparse-radius-heat-stability", spec.to_string());
    assert_eq!(
        result["format"],
        "marklab.graph_sparse_radius_heat_stability"
    );
    assert_eq!(result["baseline"]["edge_count"], 4);
    assert_eq!(result["perturbations"].as_array().unwrap().len(), 4);
    assert_eq!(result["maximum_relative_l2_change"], 0.0);
    assert_eq!(result["stable_under_declared_threshold"], true);
    assert!(result["perturbations"]
        .as_array()
        .unwrap()
        .iter()
        .all(|row| {
            row["relative_filtered_l2_change"] == 0.0
                && row["graph_digest"] == result["baseline"]["graph_digest"]
        }));

    spec["maximum_total_candidate_pairs"] = serde_json::json!(49);
    reject(
        "graph sparse-radius-heat-stability",
        spec.to_string(),
        "aggregate candidate work exceeds caller maximum",
    );
}
