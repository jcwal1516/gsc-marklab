#![cfg(feature = "cli")]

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
    assert_eq!(scenarios.len(), 9);
    assert_eq!(result["all_fits_complete"], true, "{result}");
    assert_eq!(result["total_draw_node_work"], 1_728_000);
    assert_eq!(scenarios[0]["name"], "baseline");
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
