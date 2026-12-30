#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn sparse_heat_stability_replays_across_processes_without_a_second_execution() {
    let signals = [1.0, -0.5, 2.0, 0.25, -1.0];
    let spec = serde_json::json!({
        "nodes": (0..5).map(|index| serde_json::json!({
            "id": format!("cell-{index}"),
            "coordinates_um": [index as f64, 0.0],
            "signal": signals[index]
        })).collect::<Vec<_>>(),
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
        "maximum_coordinate_jitter_um": 0.2,
        "seed": 20260829,
        "maximum_total_candidate_pairs": 50,
        "maximum_total_matrix_vector_work": 50_000,
        "maximum_relative_l2_change": 0.25
    });
    let inputs = InputFiles::new(&[("--input", &spec.to_string())]);
    let result = inputs.assert_replays("sparse-radius-heat-stability");
    assert_eq!(
        result["format"],
        "marklab.graph_sparse_radius_heat_stability"
    );
    assert_eq!(result["perturbation_replicates"], 4);
    let replicates = result["perturbations"]
        .as_array()
        .expect("replicate results");
    assert_eq!(replicates.len(), 4);
    for replicate in replicates {
        assert_ne!(
            replicate["graph_digest"], result["baseline"]["graph_digest"],
            "a perturbed replicate reused the original coordinates"
        );
    }
}
