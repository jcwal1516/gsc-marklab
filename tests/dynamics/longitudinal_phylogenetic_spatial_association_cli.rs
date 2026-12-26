#![cfg(feature = "cli")]

use crate::support::command::run_twice;

#[test]
fn collinear_tree_and_space_have_unit_association_and_replay() {
    let input = serde_json::json!({
        "tree_provenance": "synthetic_path_v1",
        "tree_edges": [
            {"left_node": "n1", "right_node": "n2", "branch_length": 1.0},
            {"left_node": "n2", "right_node": "n3", "branch_length": 1.0},
            {"left_node": "n3", "right_node": "n4", "branch_length": 1.0}
        ],
        "clones": [
            {"clone_id": "c1", "tree_node": "n1", "centroid_um": [0.0, 0.0, 0.0], "patient_id": "p1", "specimen_id": "s1"},
            {"clone_id": "c2", "tree_node": "n2", "centroid_um": [1.0, 0.0, 0.0], "patient_id": "p1", "specimen_id": "s1"},
            {"clone_id": "c3", "tree_node": "n3", "centroid_um": [2.0, 0.0, 0.0], "patient_id": "p1", "specimen_id": "s1"},
            {"clone_id": "c4", "tree_node": "n4", "centroid_um": [3.0, 0.0, 0.0], "patient_id": "p1", "specimen_id": "s1"}
        ],
        "permutations": 199,
        "seed": 20260825,
        "maximum_pair_permutation_evaluations": 10000
    });
    let result = run_twice(
        "longitudinal phylogenetic-spatial-association",
        input.to_string(),
    );
    assert_eq!(result["format"], "marklab.phylogenetic_spatial_association");
    assert!((result["observed_statistic"].as_f64().unwrap() - 1.0).abs() < 1.0e-12);
    assert_eq!(result["pairs"].as_array().unwrap().len(), 6);
    assert_eq!(result["null_statistics"].as_array().unwrap().len(), 199);
    assert!(result["p_value"].as_f64().unwrap() <= 0.2);
    assert_eq!(
        result["interpretation"],
        "cross_sectional_noncausal_association_only"
    );
}
