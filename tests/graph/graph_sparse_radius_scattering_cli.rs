#![cfg(feature = "cli")]

use super::fixtures::{dense_heat, line, LINE_SIGNAL};
use crate::support::command::{reject, run};
use marklab_graph::GraphNodeInput;

fn mean_absolute(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).sum::<f64>() / values.len() as f64
}

#[test]
fn sparse_order_two_scattering_matches_dense_spectral_heat_and_bounds_all_propagations() {
    let times = [0.1, 0.2, 0.4];
    let mut spec = serde_json::json!({
        "nodes": line(&LINE_SIGNAL),
        "radius_um": 1.1,
        "times": times,
        "scattering_order": 2,
        "tolerance": 1e-9,
        "maximum_order": 64,
        "maximum_nodes": 5,
        "maximum_candidate_pairs": 10,
        "maximum_edges": 4,
        "maximum_matrix_vector_work": 10_000,
        "maximum_working_bytes": 16_384,
        "maximum_retained_bytes": 1_000_000,
        "maximum_total_candidate_pairs": 80,
        "maximum_total_matrix_vector_work": 80_000
    });

    let result = run("graph sparse-radius-scattering", spec.to_string());
    assert_eq!(result["format"], "marklab.graph_sparse_radius_scattering");
    assert_eq!(result["heat_applications"], 8);
    assert_eq!(result["first_order"].as_array().unwrap().len(), 3);
    assert_eq!(result["second_order"].as_array().unwrap().len(), 3);

    let original = LINE_SIGNAL.to_vec();
    let heats = times
        .iter()
        .map(|time| dense_heat(&original, *time, 1e-9))
        .collect::<Vec<_>>();
    let mut previous = original.clone();
    let mut first_moduli = Vec::new();
    for (level, heat) in heats.iter().enumerate() {
        let modulus = previous
            .iter()
            .zip(heat)
            .map(|(left, right)| (left - right).abs())
            .collect::<Vec<_>>();
        let actual = result["first_order"][level]["mean_absolute"]
            .as_f64()
            .unwrap();
        assert!((actual - mean_absolute(&modulus)).abs() < 1e-8);
        first_moduli.push(modulus);
        previous.clone_from(heat);
    }
    let mut pair = 0;
    for first_level in 0..times.len() - 1 {
        let propagated = times[first_level..]
            .iter()
            .map(|time| dense_heat(&first_moduli[first_level], *time, 1e-9))
            .collect::<Vec<_>>();
        for second_level in first_level + 1..times.len() {
            let modulus = propagated[second_level - first_level - 1]
                .iter()
                .zip(&propagated[second_level - first_level])
                .map(|(left, right)| (left - right).abs())
                .collect::<Vec<_>>();
            let row = &result["second_order"][pair];
            assert_eq!(row["first_level"], first_level);
            assert_eq!(row["second_level"], second_level);
            assert!(
                (row["mean_absolute"].as_f64().unwrap() - mean_absolute(&modulus)).abs() < 1e-8
            );
            pair += 1;
        }
    }

    spec["maximum_total_candidate_pairs"] = serde_json::json!(79);
    reject(
        "graph sparse-radius-scattering",
        spec.to_string(),
        "aggregate candidate work exceeds caller maximum",
    );
}

#[test]
fn sparse_scattering_does_not_depend_on_the_order_of_the_nodes() {
    let run_nodes = |nodes: &[GraphNodeInput]| {
        run(
            "graph sparse-radius-scattering",
            serde_json::json!({
                "nodes": nodes,
                "radius_um": 1.1,
                "times": [0.1, 0.2],
                "scattering_order": 1,
                "tolerance": 1e-9,
                "maximum_order": 64,
                "maximum_nodes": 3,
                "maximum_candidate_pairs": 3,
                "maximum_edges": 2,
                "maximum_matrix_vector_work": 10_000,
                "maximum_working_bytes": 16_384,
                "maximum_retained_bytes": 1_000_000,
                "maximum_total_candidate_pairs": 80,
                "maximum_total_matrix_vector_work": 80_000
            })
            .to_string(),
        )
    };
    let mut nodes = line(&[1e16, 1.0, -1e16]);
    let by_id = run_nodes(&nodes);
    nodes.swap(1, 2);
    assert_eq!(run_nodes(&nodes), by_id);
}
