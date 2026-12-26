#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::gridded_lgcp::{two_by_two_events, TWO_BY_TWO, TWO_BY_TWO_GRID},
    input_files::InputFiles,
};

#[test]
fn gridded_lgcp_reports_one_at_a_time_prior_and_kernel_sensitivity() {
    let inputs = InputFiles::new(&[
        ("--events", &two_by_two_events()),
        ("--grid", TWO_BY_TWO_GRID),
    ]);
    let result = inputs.run(&format!(
        "bayes gridded-lgcp-sensitivity {TWO_BY_TWO} --lower-scale-multiplier 0.5 \
         --upper-scale-multiplier 2 --material-standardized-shift 0.60"
    ));
    assert_eq!(
        result["format"],
        "marklab.bayesian_gridded_lgcp_sensitivity"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["scenarios"].as_array().unwrap().len(), 9);
    assert_eq!(result["scenarios"][0]["scenario_id"], "baseline");
    assert!(result["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .all(|scenario| {
            scenario["fit_state"] == "complete"
                && scenario["maximum_absolute_standardized_shift"]
                    .as_f64()
                    .unwrap()
                    .is_finite()
        }));
    assert_eq!(
        result["sensitivity_state"],
        "sensitive_within_declared_grid"
    );
    let changed_prior = result["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .find(|scenario| scenario["scenario_id"] == "coefficient_sd_lower")
        .expect("declared prior scenario");
    let shift = changed_prior["coefficient_shift_standardized"]
        .as_f64()
        .unwrap();
    assert!(
        (-1.1..=-0.65).contains(&shift),
        "unexpected signed shift: {shift}"
    );
    assert_eq!(
        result["claim_status"],
        "experimental_prior_kernel_sensitivity"
    );
}
