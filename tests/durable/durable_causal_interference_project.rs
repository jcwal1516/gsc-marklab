#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn randomized_interference_replays_with_exact_assignment_probabilities() {
    let inputs = InputFiles::new(&[(
        "--input",
        r#"{"design_provenance":"synthetic_line_randomized_v1","graph_provenance":"prespecified_line_before_outcomes","units":[{"unit_id":"u1","cluster_id":"cluster","treatment":true,"treatment_time":0.0,"outcome":3.0,"outcome_time":1.0,"eligible":true,"baseline_covariates":[{"name":"baseline","value":0.0,"measurement_time":-1.0}]},{"unit_id":"u2","cluster_id":"cluster","treatment":true,"treatment_time":0.0,"outcome":3.0,"outcome_time":1.0,"eligible":true,"baseline_covariates":[{"name":"baseline","value":0.0,"measurement_time":-1.0}]},{"unit_id":"u3","cluster_id":"cluster","treatment":false,"treatment_time":0.0,"outcome":1.0,"outcome_time":1.0,"eligible":true,"baseline_covariates":[{"name":"baseline","value":0.0,"measurement_time":-1.0}]},{"unit_id":"u4","cluster_id":"cluster","treatment":false,"treatment_time":0.0,"outcome":0.0,"outcome_time":1.0,"eligible":true,"baseline_covariates":[{"name":"baseline","value":0.0,"measurement_time":-1.0}]}],"graph_edges":[{"left_unit":"u1","right_unit":"u2"},{"left_unit":"u2","right_unit":"u3"},{"left_unit":"u3","right_unit":"u4"}],"cluster_assignments":[{"cluster_id":"cluster","treated_units":2}],"test_exposure_high":{"own_treated":true,"neighbor_any_treated":true},"test_exposure_low":{"own_treated":false,"neighbor_any_treated":false},"permutations":199,"seed":20260825,"maximum_assignment_states":100,"maximum_unit_assignment_evaluations":10000}"#,
    )]);
    let result = inputs.assert_replays("causal-randomized-interference");
    assert_eq!(result["format"], "marklab.randomized_binary_interference");
    assert_eq!(result["assignment_states"], 6);
    let endpoint_probability = result["exposure_probabilities"][0]["probabilities"]
        ["treated_neighbor_treated"]
        .as_f64()
        .unwrap();
    assert!((endpoint_probability - 1.0 / 6.0).abs() <= 1.0e-12);
    assert_eq!(
        result["randomization_test"]["null_values"]
            .as_array()
            .unwrap()
            .len(),
        199
    );
    assert_eq!(result["claim_status"], "randomized_design_mechanics_only");
}
