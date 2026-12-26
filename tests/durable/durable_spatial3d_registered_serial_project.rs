#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn registered_serial_volume_replays_with_missing_section_identity() {
    let inputs = InputFiles::new(&[(
        "--input",
        r#"{"patient_id":"patient-1","specimen_id":"specimen-1","timepoint_id":"timepoint-1","anatomical_site":"colon-primary","volume_frame_id":"registered-volume-1","sections":[{"section_id":"section-0","ordinal":0,"z_center_um":0.5,"thickness_um":1.0,"status":"observed","source_frame_id":"section-0-xy","placement_coefficients":[1.0,0.0,0.0,0.0,1.0,0.0],"uncertainty":null,"points":[{"id":"a","coordinates_um":[0.5,0.5]}]},{"section_id":"section-1","ordinal":1,"z_center_um":1.5,"thickness_um":1.0,"status":"missing","source_frame_id":null,"placement_coefficients":null,"uncertainty":null,"points":[]},{"section_id":"section-2","ordinal":2,"z_center_um":2.5,"thickness_um":1.0,"status":"observed","source_frame_id":"section-2-xy","placement_coefficients":[1.0,0.0,1.0,0.0,1.0,0.0],"uncertainty":null,"points":[{"id":"b","coordinates_um":[0.5,0.5]}]}],"window":{"origin":[0.0,0.0,0.0],"voxel_size":[1.0,1.0,1.0],"dimensions":[2,1,3],"occupied_voxels":[[0,0,0],[1,0,2]],"maximum_grid_voxels":6},"anisotropy_matrix":null,"radii_um":[3.0],"correction":"none","maximum_unordered_pairs":1,"maximum_boundary_face_checks":100,"maximum_translation_voxel_pair_checks":1,"memory_budget_mib":16}"#,
    )]);
    let result = inputs.assert_replays("spatial3d-registered-serial-voxel-k");
    assert_eq!(inputs.run("spatial3d registered-serial-voxel-k"), result);
    assert_eq!(result["missing_section_count"], 1);
}
