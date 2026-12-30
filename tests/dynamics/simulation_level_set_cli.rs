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
fn curvature_shrinks_a_circle_by_twice_the_weight_per_unit_time() {
    // Curvature flow keeps a circle circular, with radius^2 = 10^2 - 2 * weight * time. The
    // scheme is second order, so a quarter of the larger cell area bounds the error at each grid.
    let weight = 1.5;
    for (spacing_x, spacing_y, time_step) in [(1.0, 0.5, 0.03), (0.5, 0.5, 0.02)] {
        let nodes = |spacing: f64| (28.0 / spacing) as usize + 1;
        let (nx, ny) = (nodes(spacing_x), nodes(spacing_y));
        let initial = (0..nx * ny)
            .map(|index| {
                let dx = (index % nx) as f64 * spacing_x - 14.0;
                let dy = (index / nx) as f64 * spacing_y - 14.0;
                dx.hypot(dy) - 10.0
            })
            .collect::<Vec<_>>();
        let input = serde_json::json!({
            "grid_x": nx,
            "grid_y": ny,
            "spacing_x_um": spacing_x,
            "spacing_y_um": spacing_y,
            "initial_phi_row_major": initial,
            "normal_speed_um_per_time_row_major": vec![0.0; nx * ny],
            "curvature_weight_um2_per_time": weight
        });
        for time in [4.0, 16.0, 28.0, 36.0] {
            let result = run(
                &format!(
                    "simulate evolve-interface --final-time {time} --time-step {time_step} \
                     --reinitialize-every-steps 0 --record-every-steps 10000 \
                     --maximum-cell-steps 10000000 --maximum-reinitialization-distance-visits 1"
                ),
                input.to_string(),
            );
            let phi = result["final_state"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["phi"].as_f64().unwrap())
                .collect::<Vec<_>>();
            let squared_radius = 100.0 - 2.0 * weight * time;
            if squared_radius < 0.0 {
                assert!(
                    phi.iter().all(|value| *value > 0.0),
                    "the disc has vanished"
                );
                continue;
            }
            let center = ny / 2 * nx + nx / 2;
            for (stride, count, spacing) in [(1, nx / 2, spacing_x), (nx, ny / 2, spacing_y)] {
                let ray = (0..=count)
                    .map(|step| phi[center + step * stride])
                    .collect::<Vec<_>>();
                let step = ray
                    .windows(2)
                    .position(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
                    .expect("the circle crosses each axis");
                let radius = (step as f64 + ray[step] / (ray[step] - ray[step + 1])) * spacing;
                assert!(
                    (radius.powi(2) - squared_radius).abs() < 0.25 * spacing_x * spacing_x,
                    "time {time}, spacing {spacing}: {} != {squared_radius}",
                    radius.powi(2)
                );
            }
        }
    }
}

#[test]
fn curvature_leaves_a_straight_strip_in_place() {
    let initial = (0..5)
        .flat_map(|_| (0..7).map(|x| (f64::from(x) - 3.0).abs() - 0.5))
        .collect::<Vec<_>>();
    let input = serde_json::json!({
        "grid_x": 7,
        "grid_y": 5,
        "spacing_x_um": 1.0,
        "spacing_y_um": 1.0,
        "initial_phi_row_major": initial,
        "normal_speed_um_per_time_row_major": vec![0.0; 35],
        "curvature_weight_um2_per_time": 1.0
    });
    let result = run(
        &format!(
            "simulate evolve-interface --final-time 5 --time-step 0.1 \
             --reinitialize-every-steps 0 {LIMITS}"
        ),
        input.to_string(),
    );
    assert_eq!(result["final_state"], result["initial_state"]);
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
