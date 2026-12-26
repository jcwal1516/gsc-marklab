#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

fn volume(specimen: &str, timepoint: &str, second_x: f64) -> serde_json::Value {
    serde_json::json!({
        "patient_id": "patient-1", "specimen_id": specimen, "timepoint_id": timepoint,
        "anatomical_site": "colon-primary", "volume_frame_id": format!("{timepoint}-volume"),
        "sections": [{
            "section_id": format!("{timepoint}-section"), "ordinal": 0,
            "z_center_um": 0.5, "thickness_um": 1.0, "status": "observed",
            "source_frame_id": format!("{timepoint}-xy"),
            "placement_coefficients": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "uncertainty": null,
            "points": [
                {"id": format!("{timepoint}-a"), "coordinates_um": [0.5, 0.5]},
                {"id": format!("{timepoint}-b"), "coordinates_um": [second_x, 0.5]}
            ]
        }],
        "window": {"origin": [0.0, 0.0, 0.0], "voxel_size": [1.0, 1.0, 1.0],
            "dimensions": [3, 1, 1], "occupied_voxels": [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
            "maximum_grid_voxels": 3},
        "anisotropy_matrix": null, "radii_um": [1.1], "correction": "none",
        "maximum_unordered_pairs": 1, "maximum_boundary_face_checks": 100,
        "maximum_translation_voxel_pair_checks": 1, "memory_budget_mib": 16
    })
}

#[test]
fn paired_registered_longitudinal_change_replays_without_reanalysis() {
    let deformation = (0..32)
        .map(|index| vec![if index % 2 == 0 { -0.25 } else { 0.25 }])
        .collect::<Vec<_>>();
    let fixture = serde_json::json!({
        "patient_id": "patient-1", "lesion_id": "lesion-primary-1",
        "anatomical_site": "colon-primary", "baseline_elapsed_days": 0.0,
        "follow_up_elapsed_days": 28.0,
        "treatment_interval": {"interval_id": "interval-1",
            "treatment_or_exposure_id": "neoadjuvant-regimen-a", "start_day": 1.0, "end_day": 21.0},
        "cross_time_registration_id": "longitudinal-registration-1",
        "deformation_posterior_id": "registration-sensitivity-1",
        "baseline": volume("specimen-baseline", "timepoint-baseline", 2.5),
        "follow_up": volume("specimen-follow-up", "timepoint-follow-up", 1.5),
        "deformation_only_delta_k_draws_um3": deformation,
        "negative_control_delta_k_um3": [0.0], "independent_change_delta_k_um3": [2.8],
        "maximum_deformation_draws": 64, "maximum_radius_draw_evaluations": 128,
        "memory_budget_mib": 16
    });
    let inputs = InputFiles::new(&[("--input", &fixture.to_string())]);
    let result = inputs.assert_replays("spatial3d-registered-longitudinal-voxel-k-change");
    assert_eq!(
        inputs.run("spatial3d registered-longitudinal-voxel-k-change"),
        result
    );
    assert_eq!(
        result["curve"][0]["change_supported_beyond_registration"],
        true
    );
}
