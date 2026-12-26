#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn voxel_window_k_replays_without_recomputing_exact_window_overlap() {
    let inputs = InputFiles::new(&[(
        "--input",
        r#"{"points":[{"id":"a","coordinates":[0.5,0.5,0.5]},{"id":"b","coordinates":[1.5,0.5,0.5]}],"window":{"origin":[0.0,0.0,0.0],"voxel_size":[1.0,1.0,1.0],"dimensions":[2,2,1],"occupied_voxels":[[0,0,0],[1,0,0],[0,1,0]],"maximum_grid_voxels":4},"coordinate_unit":"micrometer","anisotropy_matrix":null,"radii_um":[1.0],"correction":"translation","maximum_unordered_pairs":1,"maximum_boundary_face_checks":100,"maximum_translation_voxel_pair_checks":9,"memory_budget_mib":16}"#,
    )]);
    assert_eq!(
        inputs.run("spatial3d voxel-k-function"),
        inputs.assert_replays("spatial3d-voxel-k-function")
    );
}
