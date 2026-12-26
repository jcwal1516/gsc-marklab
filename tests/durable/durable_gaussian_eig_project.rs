#![cfg(feature = "cli")]

use crate::support::input_files::InputFiles;

#[test]
fn gaussian_design_utility_replays_with_the_analytic_oracle_intact() {
    let inputs = InputFiles::new(&[(
        "--input",
        r#"{"candidate_id":"unit_sensitivity","prior_mean":0.0,"prior_sd":1.0,"sensitivity":1.0,"noise_sd":1.0,"outer_samples":200,"inner_samples":100,"seed":20260825,"maximum_likelihood_evaluations":30000}"#,
    )]);
    let result = inputs.assert_replays("gaussian-eig");
    let analytic = result["analytic_eig"].as_f64().unwrap();
    assert!((analytic - 0.5 * 2.0_f64.ln()).abs() <= 1.0e-15);
    assert_eq!(result["likelihood_evaluations"], 20200);
    assert_eq!(
        result["claim_status"],
        "analytic_scalar_design_utility_only"
    );
}
