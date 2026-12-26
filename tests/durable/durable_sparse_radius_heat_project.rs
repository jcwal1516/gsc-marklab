#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn sparse_radius_heat_replays_across_processes_and_invalidates_on_input_change() {
    let signals = [1.0, -0.5, 2.0, 0.25, -1.0];
    let mut spec = serde_json::json!({
        "nodes": (0..5).map(|index| serde_json::json!({
            "id": format!("cell-{index}"),
            "coordinates_um": [index as f64, 0.0],
            "signal": (signals[index])
        })).collect::<Vec<_>>(),
        "radius_um": 1.1,
        "time": 0.35,
        "tolerance": 1e-8,
        "maximum_order": 64,
        "maximum_nodes": 5,
        "maximum_candidate_pairs": 10,
        "maximum_edges": 4,
        "maximum_matrix_vector_work": 10_000,
        "maximum_working_bytes": 16_384
    });
    let mut inputs = InputFiles::new(&[("--input", &spec.to_string())]);
    let result = inputs.assert_replays("sparse-radius-heat");
    assert_eq!(result["format"], "marklab.graph_sparse_radius_heat");
    assert_eq!(result["edge_count"], 4);
    spec["time"] = serde_json::json!(0.5);
    inputs.write("--input", spec.to_string());
    inputs.assert_executes_again("sparse-radius-heat");
}
