#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn multivariate_kalman_rts_replays_with_the_joint_gaussian_oracle_intact() {
    let inputs = InputFiles::new(&[(
        "--input",
        r#"{"observations":[[null],[3.0]],"transition_matrices":[[[1.0,0.0],[0.0,1.0]],[[1.0,1.0],[0.0,1.0]]],"process_covariances":[[[0.0,0.0],[0.0,0.0]],[[0.0,0.0],[0.0,0.0]]],"observation_matrices":[[[1.0,0.0]],[[1.0,0.0]]],"observation_covariances":[[[1.0]],[[1.0]]],"initial_mean":[0.0,0.0],"initial_covariance":[[1.0,0.0],[0.0,1.0]],"maximum_time_steps":10,"maximum_state_dimension":4,"maximum_observation_dimension":4,"maximum_matrix_operations":10000}"#,
    )]);
    let result = inputs.assert_replays("longitudinal-kalman-smooth");
    assert_eq!(result["format"], "marklab.linear_gaussian_state_space");
    for (actual, expected) in [
        (
            result["filtered_states"][0]["mean"][0].as_f64().unwrap(),
            0.0,
        ),
        (
            result["filtered_states"][1]["mean"][0].as_f64().unwrap(),
            2.0,
        ),
        (
            result["smoothed_states"][0]["mean"][0].as_f64().unwrap(),
            1.0,
        ),
        (
            result["smoothed_states"][0]["mean"][1].as_f64().unwrap(),
            1.0,
        ),
        (
            result["smoothed_states"][0]["covariance"][0][1]
                .as_f64()
                .unwrap(),
            -1.0 / 3.0,
        ),
        (
            result["smoothed_states"][0]["covariance"][1][1]
                .as_f64()
                .unwrap(),
            2.0 / 3.0,
        ),
    ] {
        assert!(
            (actual - expected).abs() <= 1.0e-9,
            "{actual} != {expected}"
        );
    }
}
