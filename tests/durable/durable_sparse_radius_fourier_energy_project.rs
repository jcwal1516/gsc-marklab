#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn sparse_radius_fourier_energy_replays_without_repeating_projection_or_basis_execution() {
    let spec = serde_json::json!({
        "basis": {
            "nodes": (0..5).map(|index| serde_json::json!({
                "id": format!("cell-{index}"),
                "coordinates_um": [index as f64, 0.0],
                "signal": if index == 2 { 1.0 } else { 0.0 }
            })).collect::<Vec<_>>(),
            "radius_um": 1.1,
            "mode_count": 3,
            "maximum_iterations": 96,
            "residual_tolerance": 1e-9,
            "maximum_nodes": 5,
            "maximum_candidate_pairs": 10,
            "maximum_edges": 4,
            "maximum_components": 1,
            "maximum_matrix_vector_work": 10_000,
            "maximum_orthogonalization_work": 100_000,
            "maximum_ritz_rotations": 1_000,
            "maximum_working_bytes": 64_000,
            "maximum_retained_bytes": 64_000
        },
        "maximum_projection_work": 15,
        "maximum_fourier_retained_bytes": 8_192
    });
    let inputs = InputFiles::new(&[("--input", &spec.to_string())]);
    let result = inputs.assert_replays("sparse-radius-fourier-energy");
    assert_eq!(
        result["format"],
        "marklab.graph_sparse_radius_fourier_energy"
    );
    assert_eq!(result["version"], 2);
    assert_eq!(result["returned_mode_count"], 3);
}
