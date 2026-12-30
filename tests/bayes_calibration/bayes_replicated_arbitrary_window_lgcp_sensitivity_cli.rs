#![cfg(feature = "cli")]

use serde_json::json;

use crate::support::{
    bayes_inputs::replicated_patterns::{separated_groups, DESIGN, PRIORS},
    command::run,
};

#[test]
fn replicated_lgcp_runs_prespecified_hierarchy_and_kernel_sensitivity_grid() {
    let result = run(
        &format!(
            "bayes replicated-arbitrary-window-lgcp-sensitivity {DESIGN} {PRIORS} \
             --field-amplitude 0.1 --field-length-scale-um 1 --chains 2 --tune 1500 \
             --draws 1500 --target-accept 0.95 --seed 16201 --maximum-total-events 1000 \
             --maximum-total-draw-node-work 1728000 --material-standardized-shift 0.75 \
             --timeout-seconds 240"
        ),
        separated_groups(),
    );
    assert_eq!(
        result["format"],
        "marklab.replicated_arbitrary_window_lgcp_sensitivity"
    );
    let scenarios = result["scenarios"].as_array().unwrap();
    let priors = scenarios.iter().map(|row| {
        json!([
            row["name"],
            row["patient_sd_prior_scale"],
            row["pattern_sd_prior_scale"],
            row["field_amplitude"],
            row["field_length_scale_um"]
        ])
    });
    assert_eq!(
        priors.collect::<Vec<_>>(),
        [
            json!(["baseline", 0.5, 0.5, 0.1, 1.0]),
            json!(["patient_sd_prior_lower", 0.25, 0.5, 0.1, 1.0]),
            json!(["patient_sd_prior_upper", 1.0, 0.5, 0.1, 1.0]),
            json!(["pattern_sd_prior_lower", 0.5, 0.25, 0.1, 1.0]),
            json!(["pattern_sd_prior_upper", 0.5, 1.0, 0.1, 1.0]),
            json!(["field_amplitude_lower", 0.5, 0.5, 0.05, 1.0]),
            json!(["field_amplitude_upper", 0.5, 0.5, 0.2, 1.0]),
            json!(["field_length_scale_lower", 0.5, 0.5, 0.1, 0.5]),
            json!(["field_length_scale_upper", 0.5, 0.5, 0.1, 2.0]),
        ]
    );
    assert_eq!(result["all_fits_complete"], true, "{result}");
    assert_eq!(result["total_draw_node_work"], 1_728_000);
    assert_eq!(scenarios[0]["maximum_standardized_shift"], 0.0);
    assert!(scenarios.iter().all(|scenario| {
        scenario["fit"]["backend"]["name"] == "pymc"
            && scenario["fit"]["request_sha256"].as_str().unwrap().len() == 64
            && scenario["fit"]["pattern_posterior_predictive"]
                .as_array()
                .is_some_and(|rows| rows.len() == 16)
            && scenario["maximum_standardized_shift"]
                .as_f64()
                .is_some_and(f64::is_finite)
    }));
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(
        result["claim_status"],
        "experimental_hierarchy_and_kernel_sensitivity"
    );
}
