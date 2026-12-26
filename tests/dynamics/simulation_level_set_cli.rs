#![cfg(feature = "cli")]

use crate::support::command::run;

const LIMITS: &str = "--record-every-steps 1 --maximum-cell-steps 10000 \
    --maximum-reinitialization-distance-visits 100000";

#[test]
fn constant_speed_translates_a_planar_interface_exactly() {
    for (name, nx, ny) in [("axis", 1.0, 0.0), ("oblique", 0.6, 0.8)] {
        let initial = (0..4)
            .flat_map(|y| (0..6).map(move |x| nx * f64::from(x) + ny * f64::from(y) - 2.0))
            .collect::<Vec<_>>();
        let input = serde_json::json!({
            "grid_x": 6,
            "grid_y": 4,
            "spacing_x_um": 1.0,
            "spacing_y_um": 1.0,
            "initial_phi_row_major": initial,
            "normal_speed_um_per_time_row_major": vec![1.0; 24],
            "curvature_weight_um2_per_time": 0.1
        });
        let result = run(
            &format!(
                "simulate evolve-interface --final-time 1 --time-step 0.1 \
             --reinitialize-every-steps 0 {LIMITS}"
            ),
            input.to_string(),
        );
        assert_eq!(result["format"], "marklab.level_set_interface");
        for row in result["final_state"].as_array().unwrap() {
            let x = row["x_um"].as_f64().unwrap();
            let y = row["y_um"].as_f64().unwrap();
            let expected = nx * x + ny * y - 3.0;
            assert!(
                (row["phi"].as_f64().unwrap() - expected).abs() < 1e-12,
                "{name} plane at ({x}, {y}): {} != {expected}",
                row["phi"]
            );
        }
        assert_eq!(result["solver"]["completed_steps"], 10);
        assert_eq!(result["solver"]["reinitializations"], 0);
        assert!((result["solver"]["curvature_cfl_number"].as_f64().unwrap() - 0.04).abs() < 1e-12);
        if name == "axis" {
            assert_eq!(result["final_interface"]["horizontal_crossings"], 4);
        }
        assert_eq!(
            result["claim_status"],
            "experimental_interface_not_tumour_forecast"
        );
    }
}

#[test]
fn reinitialization_recovers_planar_signed_distance_without_moving_the_zero_contour() {
    let initial = (0..3)
        .flat_map(|_| (0..5).map(|x| 2.0 * (f64::from(x) - 2.0)))
        .collect::<Vec<_>>();
    let input = serde_json::json!({
        "grid_x": 5,
        "grid_y": 3,
        "spacing_x_um": 1.0,
        "spacing_y_um": 1.0,
        "initial_phi_row_major": initial,
        "normal_speed_um_per_time_row_major": vec![0.0; 15],
        "curvature_weight_um2_per_time": 0.0
    });
    let result = run(
        &format!(
            "simulate evolve-interface --final-time 0.1 --time-step 0.1 \
             --reinitialize-every-steps 1 {LIMITS}"
        ),
        input.to_string(),
    );
    for row in result["final_state"].as_array().unwrap() {
        let expected = row["x_um"].as_f64().unwrap() - 2.0;
        assert!((row["phi"].as_f64().unwrap() - expected).abs() < 1e-12);
    }
    assert_eq!(result["solver"]["reinitializations"], 1);
    assert_eq!(result["initial_interface"], result["final_interface"]);
    assert!(
        result["solver"]["reinitialization_distance_visits"]
            .as_u64()
            .unwrap()
            > 0
    );
}

#[test]
fn a_duration_that_underflows_against_the_time_step_takes_one_step() {
    let input = serde_json::json!({
        "grid_x": 3,
        "grid_y": 3,
        "spacing_x_um": 1.0,
        "spacing_y_um": 1.0,
        "initial_phi_row_major": [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
        "normal_speed_um_per_time_row_major": vec![0.0; 9],
        "curvature_weight_um2_per_time": 0.0
    });
    let result = run(
        &format!(
            "simulate evolve-interface --final-time 1e-320 --time-step 1e10 \
             --reinitialize-every-steps 0 {LIMITS}"
        ),
        input.to_string(),
    );
    assert_eq!(result["solver"]["completed_steps"], 1);
    assert_eq!(result["trajectory"][1]["time"], 1e-320);
}
