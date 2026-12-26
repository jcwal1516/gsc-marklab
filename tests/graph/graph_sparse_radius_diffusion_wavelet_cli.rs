#![cfg(feature = "cli")]

use super::fixtures::{dense_heat, line, LINE_SIGNAL};
use crate::support::command::{reject, run};

#[test]
fn sparse_diffusion_wavelet_matches_dense_heat_and_telescopes_under_total_bounds() {
    let times = [0.1, 0.2, 0.4];
    let mut spec = serde_json::json!({
        "nodes": line(&LINE_SIGNAL),
        "radius_um": 1.1,
        "times": times,
        "tolerance": 1e-9,
        "maximum_order": 64,
        "maximum_nodes": 5,
        "maximum_candidate_pairs": 10,
        "maximum_edges": 4,
        "maximum_matrix_vector_work": 10_000,
        "maximum_working_bytes": 16_384,
        "maximum_retained_bytes": 1_000_000,
        "maximum_total_candidate_pairs": 30,
        "maximum_total_matrix_vector_work": 30_000
    });

    let result = run("graph sparse-radius-diffusion-wavelet", spec.to_string());
    assert_eq!(
        result["format"],
        "marklab.graph_sparse_radius_diffusion_wavelet"
    );
    assert_eq!(result["scales"].as_array().unwrap().len(), times.len());
    let mut filtered = line(&LINE_SIGNAL)
        .into_iter()
        .map(|node| node.signal)
        .collect::<Vec<_>>();
    for (scale, time) in result["scales"].as_array().unwrap().iter().zip(times) {
        let expected = dense_heat(&LINE_SIGNAL, time, 1e-9);
        assert!(scale.get("filtered_signal").is_none());
        for (value, detail) in filtered
            .iter_mut()
            .zip(scale["detail_signal"].as_array().unwrap())
        {
            *value -= detail.as_f64().unwrap();
        }
        for (actual, expected) in filtered.iter().zip(expected) {
            assert!((*actual - expected).abs() < 1e-8);
        }
    }
    for (actual, coarse) in filtered
        .iter()
        .zip(result["coarse_signal"].as_array().unwrap())
    {
        assert!((*actual - coarse.as_f64().unwrap()).abs() < 1e-12);
    }
    assert!(result.get("reconstructed_signal").is_none());
    assert!(result["reconstruction_max_abs_error"].as_f64().unwrap() < 1e-12);

    spec["maximum_total_candidate_pairs"] = serde_json::json!(29);
    reject(
        "graph sparse-radius-diffusion-wavelet",
        spec.to_string(),
        "aggregate candidate work exceeds caller maximum",
    );
}
