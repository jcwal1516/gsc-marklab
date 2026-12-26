pub fn feature_reversed_pair() -> String {
    serde_json::json!({
        "source": [
            {"id": "s1", "mass": 0.5, "features": [0.0]},
            {"id": "s2", "mass": 0.5, "features": [1.0]}
        ],
        "target": [
            {"id": "t1", "mass": 0.5, "features": [1.0]},
            {"id": "t2", "mass": 0.5, "features": [0.0]}
        ],
        "source_structure_row_major": [0.0, 1.0, 1.0, 0.0],
        "target_structure_row_major": [0.0, 1.0, 1.0, 0.0]
    })
    .to_string()
}
