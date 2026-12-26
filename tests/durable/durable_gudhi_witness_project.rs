#![cfg(feature = "cli")]

use marklab_project::ContentDigest;

use crate::support::input_files::InputFiles;

#[test]
fn witness_persistence_replays_without_a_second_gudhi_execution() {
    let mut spec = serde_json::json!({
        "points":[
            {"id":"a","coordinates_um":[0.0]},
            {"id":"b","coordinates_um":[1.0]},
            {"id":"c","coordinates_um":[2.0]},
            {"id":"d","coordinates_um":[3.0]},
            {"id":"e","coordinates_um":[4.0]}
        ],
        "landmark_method":"farthest_point",
        "landmark_count":3,
        "maximum_dimension":1,
        "nu":0,
        "max_scale_um":1.0,
        "coefficient_field":2,
        "maximum_simplices":100,
        "timeout_seconds":30
    });
    let request = spec.to_string();
    let mut inputs = InputFiles::new(&[("--input", &request)]);
    let result = inputs.assert_replays("witness-persistence");
    assert_eq!(result["format"], "marklab.witness_persistence");
    assert_eq!(result["backend"]["name"], "gudhi");
    assert_eq!(result["backend"]["version"], "3.13.0");
    assert_eq!(result["backend"]["python_version"], "3.12");
    assert_eq!(result["landmark_ids"], serde_json::json!(["a", "e", "c"]));

    spec["max_scale_um"] = serde_json::json!(1.5);
    inputs.write("--input", spec.to_string());
    inputs.assert_needs_backend("witness-persistence");
    let identity = inputs.assert_execution(
        "gudhi-witness-persistence",
        "marklab.gudhi_witness_persistence_result",
    );
    assert_eq!(
        identity["inputs"][0]["digest"],
        ContentDigest::from_bytes(request.as_bytes()).to_string()
    );
}

#[test]
fn dense_witness_result_above_one_mib_replays_without_a_second_gudhi_execution() {
    let spec = serde_json::json!({
        "points":dense_field(),
        "landmark_method":"farthest_point",
        "landmark_count":64,
        "maximum_dimension":2,
        "nu":0,
        "max_scale_um":200.0,
        "coefficient_field":2,
        "maximum_simplices":500000,
        "timeout_seconds":180
    });
    let inputs = InputFiles::new(&[("--input", &spec.to_string())]);
    let result = inputs.replay_bytes("witness-persistence");
    assert!(
        result.len() > 1024 * 1024,
        "the regression must exercise a result above the former one-MiB ceiling"
    );
}

pub fn dense_field() -> Vec<serde_json::Value> {
    (0..512)
        .map(|index| {
            let column = index % 32;
            let row = index / 32;
            serde_json::json!({
                "id":format!("dense-field:{index:09}"),
                "coordinates_um":[
                    column as f64 * 7.0 + (row % 3) as f64 * 0.37,
                    row as f64 * 7.0 + (column % 5) as f64 * 0.23
                ]
            })
        })
        .collect()
}
