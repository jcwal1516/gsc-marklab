#![cfg(feature = "cli")]

use crate::support::{input_files::InputFiles, project_cli::assert_replays};

#[test]
fn physical_cuboid_k_replays_with_the_translation_oracle_intact() {
    let inputs = InputFiles::new(&[(
        "--input",
        r#"{"points":[{"id":"a","coordinates":[0.004,0.005,0.005]},{"id":"b","coordinates":[0.005,0.005,0.005]}],"window":{"minimum":[0.0,0.0,0.0],"maximum":[0.01,0.01,0.01]},"coordinate_unit":"millimeter","voxel_spacing":[0.001,0.001,0.001],"anisotropy_matrix":null,"radii_um":[0.5,1.0,2.0],"correction":"translation","maximum_unordered_pairs":10}"#,
    )]);
    let directory = tempfile::tempdir().expect("tempdir");
    let bytes = assert_replays(directory.path(), &inputs.project(), |output| {
        let mut command = inputs.project_command("spatial3d-k-function", output);
        command.env(
            "MARKLAB_RUNTIME_ROOT",
            directory.path().join("absent-runtime"),
        );
        command
    });
    let result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(result["format"], "marklab.homogeneous_k3d");
    assert_eq!(result["dimension"], 3);
    assert_eq!(result["window"]["volume_um3"], 1000.0);
    let k = result["curve"][1]["k_um3"].as_f64().unwrap();
    assert!((k - 10000.0 / 9.0).abs() <= 1.0e-10);
    assert_eq!(result["unordered_pairs_visited"], 1);
}
