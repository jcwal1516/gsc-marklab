#![cfg(feature = "cli")]

use crate::support::command::run_twice;

#[test]
fn radius_and_union_knn_graphs_match_hand_oracles_and_digest_replays() {
    for (rule, radius, neighbors, expected_edges) in [
        ("radius", Some(1.5), None, vec![["a", "b"]]),
        ("knn_union", None, Some(1), vec![["a", "b"], ["b", "c"]]),
    ] {
        let input = serde_json::json!({
            "points": [
                {"id": "a", "coordinates": [0.0, 5.0, 5.0], "position_uncertainty_um": 0.0},
                {"id": "b", "coordinates": [1.0, 5.0, 5.0], "position_uncertainty_um": 0.0},
                {"id": "c", "coordinates": [3.0, 5.0, 5.0], "position_uncertainty_um": 0.0}
            ],
            "window": {"minimum": [0.0, 0.0, 0.0], "maximum": [10.0, 10.0, 10.0]},
            "coordinate_unit": "micrometer",
            "voxel_spacing": [1.0, 1.0, 1.0],
            "anisotropy_matrix": null,
            "rule": rule,
            "radius_um": radius,
            "neighbors": neighbors,
            "distance_basis": "nominal",
            "weight": "binary",
            "gaussian_bandwidth_um": null,
            "maximum_unordered_pairs": 10,
            "maximum_edges": 10
        });
        let result = run_twice("spatial3d spatial-graph", input.to_string());
        assert_eq!(result["format"], "marklab.spatial_graph3d");
        let edges = result["edges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|edge| {
                [
                    edge["left_id"].as_str().unwrap(),
                    edge["right_id"].as_str().unwrap(),
                ]
            })
            .collect::<Vec<_>>();
        assert_eq!(edges, expected_edges);
        assert_eq!(result["graph_sha256"].as_str().unwrap().len(), 64);
    }
}
