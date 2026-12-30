#![cfg(feature = "cli")]

use crate::support::command::run;

/// Advance `input` by one step of length `duration`.
fn step(input: &serde_json::Value, duration: &str) -> serde_json::Value {
    evolve(input, duration, duration)
}

fn evolve(input: &serde_json::Value, final_time: &str, time_step: &str) -> serde_json::Value {
    run(
        &format!(
            "simulate vascular-transport --final-time {final_time} --time-step {time_step} \
             --hypoxia-threshold 0.005 --record-every-steps 1 --maximum-cell-steps 10000"
        ),
        input.to_string(),
    )
}

fn base_input(initial: Vec<f64>) -> serde_json::Value {
    serde_json::json!({
        "grid_x": 3,
        "grid_y": 3,
        "spacing_x_um": 1.0,
        "spacing_y_um": 1.0,
        "initial_concentration_row_major": initial,
        "diffusion_um2_per_time_row_major": vec![0.0; 9],
        "velocity_x_um_per_time_row_major": vec![0.0; 9],
        "velocity_y_um_per_time_row_major": vec![0.0; 9],
        "flow_approximation": "caller_declared_static_velocity",
        "vessel_sources": [],
        "uptake_cells": []
    })
}

#[test]
fn mapped_vessel_source_and_cell_uptake_match_the_exact_local_flow() {
    for (uptake, source, duration, expected_uptake) in [
        (
            1.0,
            2.0,
            "0.6931471805599453",
            2.0 * std::f64::consts::LN_2 - 1.0,
        ),
        (0.0, 1.0, "1", 0.0),
        (1e-16, 1.0, "1", 5e-17),
        (1.05e-15, 1.0, "1", 5.25e-16),
        (1e-320, 1.0, "1", 5e-321),
    ] {
        let mut spec = base_input(vec![0.0; 9]);
        spec["vessel_sources"] = serde_json::json!([{
            "vessel_id": "v1", "x_um": 1.0, "y_um": 1.0,
            "source_concentration_per_time": source
        }]);
        spec["uptake_cells"] = serde_json::json!([{
            "cell_id": "c1", "x_um": 1.0, "y_um": 1.0,
            "linear_uptake_per_time": uptake
        }]);
        let result = step(&spec, duration);
        assert_eq!(result["format"], "marklab.vascular_transport");
        assert!((result["final_state"][4]["concentration"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(result["mapped_vessel_sources"][0]["grid_index"], 4);
        assert_eq!(result["mapped_uptake_cells"][0]["grid_index"], 4);
        assert_eq!(result["final_state"][4]["hypoxic"], false);
        let actual_uptake = result["solver"]["cumulative_cell_uptake_mass"]
            .as_f64()
            .unwrap();
        assert!(
            (actual_uptake - expected_uptake).abs()
                <= 1e-12 * expected_uptake + 2.0 * f64::from_bits(1),
            "uptake {uptake}: expected {expected_uptake}, got {actual_uptake}"
        );
        assert!(
            result["solver"]["mass_balance_residual"]
                .as_f64()
                .unwrap()
                .abs()
                < 1e-12
        );
        assert_eq!(
            result["claim_status"],
            "advanced_transport_not_causal_or_hemodynamic_truth"
        );
    }
}

#[test]
fn no_flux_diffusion_conserves_a_centered_impulse() {
    let mut initial = vec![0.0; 9];
    initial[4] = 1.0;
    let mut spec = base_input(initial);
    spec["spacing_y_um"] = serde_json::json!(0.5);
    spec["diffusion_um2_per_time_row_major"] = serde_json::json!(vec![0.1; 9]);
    let result = step(&spec, "0.1");
    let values = result["final_state"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["concentration"].as_f64().unwrap())
        .collect::<Vec<_>>();
    // Each face carries D dt / h^2 of the impulse: 0.01 along x and 0.04 along y.
    for (index, expected) in [(4, 0.9), (3, 0.01), (5, 0.01), (1, 0.04), (7, 0.04)] {
        assert!(
            (values[index] - expected).abs() < 1e-12,
            "cell {index}: {} != {expected}",
            values[index]
        );
    }
    assert!((values.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(
        result["solver"]["maximum_transport_mass_residual"]
            .as_f64()
            .unwrap()
            < 1e-12
    );
    assert_eq!(result["hypoxic_regions"].as_array().unwrap().len(), 4);
    assert!(result["hypoxic_regions"]
        .as_array()
        .unwrap()
        .iter()
        .all(|region| region["cell_count"] == 1));
}

#[test]
fn upwind_advection_moves_mass_right_conservatively() {
    let initial = (0..3).flat_map(|_| [1.0, 0.0, 0.0]).collect::<Vec<_>>();
    let mut spec = base_input(initial);
    spec["velocity_x_um_per_time_row_major"] = serde_json::json!(vec![1.0; 9]);
    let result = step(&spec, "0.1");
    for row in 0..3 {
        let offset = row * 3;
        assert!(
            (result["final_state"][offset]["concentration"]
                .as_f64()
                .unwrap()
                - 0.9)
                .abs()
                < 1e-12
        );
        assert!(
            (result["final_state"][offset + 1]["concentration"]
                .as_f64()
                .unwrap()
                - 0.1)
                .abs()
                < 1e-12
        );
        assert!(
            result["final_state"][offset + 2]["concentration"]
                .as_f64()
                .unwrap()
                .abs()
                < 1e-12
        );
    }
    assert!((result["solver"]["advective_cfl_number"].as_f64().unwrap() - 0.1).abs() < 1e-12);
}

#[test]
fn a_duration_that_underflows_against_the_time_step_takes_one_step() {
    let result = evolve(&base_input(vec![1.0; 9]), "1e-320", "1e10");
    assert_eq!(result["solver"]["completed_steps"], 1);
    assert_eq!(result["trajectory"][1]["time"], 1e-320);
}
