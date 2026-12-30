#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn linear_reaction_only_matches_exact_exponential_growth() {
    let input = serde_json::json!({
        "grid_x": 2,
        "grid_y": 2,
        "spacing_x_um": 1.0,
        "spacing_y_um": 1.0,
        "initial_row_major": [0.25, 0.5, 0.75, 1.0],
        "diffusion_um2_per_time": 0.0,
        "reaction": {"model": "linear", "rate_per_time": std::f64::consts::LN_2}
    });
    let result = run(
        "simulate reaction-diffusion --final-time 1 --time-step 0.1 --record-every-steps 2 \
         --maximum-cell-steps 1000",
        input.to_string(),
    );
    assert_eq!(result["format"], "marklab.reaction_diffusion");
    let expected = [0.5, 1.0, 1.5, 2.0];
    for (row, expected) in result["final_state"]
        .as_array()
        .unwrap()
        .iter()
        .zip(expected)
    {
        assert!((row["value"].as_f64().unwrap() - expected).abs() < 1e-12);
    }
    assert_eq!(result["solver"]["positivity_violations"], 0);
    assert_eq!(result["solver"]["completed_steps"], 10);
    assert_eq!(result["solver"]["cell_steps"], 40);
    assert_eq!(
        result["pattern"]["linear_instability_status"],
        "reference_not_homogeneous_equilibrium"
    );
    assert!(result["pattern"]["unstable_wavelength_min_um"].is_null());
    assert!(result["pattern"]["unstable_wavelength_max_um"].is_null());
    assert_eq!(
        result["claim_status"],
        "experimental_reaction_diffusion_not_biological_mechanism_proof"
    );
}

#[test]
fn fourier_diagnostic_recovers_a_known_two_micrometre_mode() {
    let initial = (0..4)
        .flat_map(|_| [1.1, 0.9, 1.1, 0.9])
        .collect::<Vec<_>>();
    let input = serde_json::json!({
        "grid_x": 4,
        "grid_y": 4,
        "spacing_x_um": 1.0,
        "spacing_y_um": 1.0,
        "initial_row_major": initial,
        "diffusion_um2_per_time": 0.0,
        "reaction": {"model": "linear", "rate_per_time": 0.0}
    });
    let result = run(
        "simulate reaction-diffusion --final-time 1 --time-step 0.1 --record-every-steps 2 \
         --maximum-cell-steps 1000",
        input.to_string(),
    );
    assert!(
        (result["pattern"]["dominant_wavelength_um"]
            .as_f64()
            .unwrap()
            - 2.0)
            .abs()
            < 1e-12
    );
    assert!(
        (result["pattern"]["dominant_power_fraction"]
            .as_f64()
            .unwrap()
            - 1.0)
            .abs()
            < 1e-12
    );
    assert_eq!(
        result["pattern"]["spectrum_basis"],
        "periodic_2d_discrete_fourier"
    );
    assert_eq!(
        result["pattern"]["linear_instability_status"],
        "nonzero_modes_stable"
    );
}

#[test]
fn periodic_diffusion_damps_each_axis_mode_by_its_own_spacing() {
    // The alternating mode on an axis with spacing h decays by 1 - 4 D dt / h^2, which is 0.96
    // along x and 0.84 along y.
    let sign = |index: usize| if index.is_multiple_of(2) { 1.0 } else { -1.0 };
    let field = |along_x: f64, along_y: f64| {
        (0..16)
            .map(|index| 1.0 + along_x * sign(index % 4) + along_y * sign(index / 4))
            .collect::<Vec<_>>()
    };
    let input = serde_json::json!({
        "grid_x": 4,
        "grid_y": 4,
        "spacing_x_um": 1.0,
        "spacing_y_um": 0.5,
        "initial_row_major": field(0.1, 0.2),
        "diffusion_um2_per_time": 0.1,
        "reaction": {"model": "linear", "rate_per_time": 0.0}
    });
    let result = run(
        "simulate reaction-diffusion --final-time 0.1 --time-step 0.1 --record-every-steps 1 \
         --maximum-cell-steps 100",
        input.to_string(),
    );
    let rows = result["final_state"].as_array().unwrap();
    assert_eq!(rows.len(), 16);
    for (row, expected) in rows.iter().zip(field(0.096, 0.168)) {
        assert!((row["value"].as_f64().unwrap() - expected).abs() < 1e-12);
    }
    assert!((result["solver"]["maximum_cfl_number"].as_f64().unwrap() - 0.05).abs() < 1e-12);
}

#[test]
fn a_duration_that_underflows_against_the_time_step_takes_one_step() {
    let input = serde_json::json!({
        "grid_x": 2,
        "grid_y": 2,
        "spacing_x_um": 1.0,
        "spacing_y_um": 1.0,
        "initial_row_major": [0.25, 0.5, 0.75, 1.0],
        "diffusion_um2_per_time": 0.0,
        "reaction": {"model": "linear", "rate_per_time": 1.0}
    });
    let result = run(
        "simulate reaction-diffusion --final-time 1e-320 --time-step 1e10 --record-every-steps 1 \
         --maximum-cell-steps 1000",
        input.to_string(),
    );
    assert_eq!(result["solver"]["completed_steps"], 1);
    assert_eq!(result["trajectory"][1]["time"], 1e-320);
}
