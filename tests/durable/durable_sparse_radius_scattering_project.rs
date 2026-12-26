#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn sparse_scattering_replays_across_processes_without_recomputation() {
    let signals = [1.0, -0.5, 2.0, 0.25, -1.0];
    let spec = serde_json::json!({
        "nodes": (0..5).map(|index| serde_json::json!({
            "id": format!("cell-{index}"),
            "coordinates_um": [index as f64, 0.0],
            "signal": signals[index]
        })).collect::<Vec<_>>(),
        "radius_um": 1.1,
        "times": [0.1, 0.2, 0.4],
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
    let inputs = InputFiles::new(&[("--input", &spec.to_string())]);
    let result = inputs.assert_replays("sparse-radius-scattering");
    assert_eq!(result["format"], "marklab.graph_sparse_radius_scattering");
    assert_eq!(result["first_order"].as_array().unwrap().len(), 3);
    assert_eq!(result["second_order"].as_array().unwrap().len(), 3);
}
