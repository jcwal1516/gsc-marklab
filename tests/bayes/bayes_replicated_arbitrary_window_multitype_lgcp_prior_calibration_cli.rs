#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{one_event_per_type, DESIGN, TYPES},
    command::run,
};

#[test]
fn replicated_multitype_lgcp_prior_generator_matches_analytic_oracles() {
    let result = run(
        &format!(
            "bayes replicated-arbitrary-window-multitype-lgcp-prior-calibration {DESIGN} \
             {TYPES} --intercept-prior-mean 0 --intercept-prior-sd 0.25 \
             --group-effect-prior-sd 0.25 --covariate-effect-prior-sd 0.25 \
             --patient-sd-prior-scale 0.1 --pattern-sd-prior-scale 0.1 --field-amplitude 0.05 \
             --field-length-scale-um 1 --chains 2 --tune 500 --draws 500 --target-accept 0.95 \
             --seed 20260829 --maximum-total-node-type-rows 192 --maximum-total-events 1000 \
             --maximum-draw-node-type-work 192000 --timeout-seconds 300 --replicates 4096 \
             --maximum-simulation-node-type-work 786432 --maximum-working-bytes 536870912 \
             --maximum-mean-error-sd 0.06 --maximum-relative-sd-error 0.06 \
             --maximum-field-covariance-rmse-scale 0.08 --maximum-poisson-residual-mean 0.03 \
             --maximum-poisson-residual-second-moment-error 0.08"
        ),
        one_event_per_type(-1),
    );
    assert_eq!(
        result["format"],
        "marklab.replicated_arbitrary_window_multitype_lgcp_prior_calibration"
    );
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["moment_checks"].as_array().unwrap().len(), 5);
    assert!(result["moment_checks"]
        .as_array()
        .unwrap()
        .iter()
        .all(|row| row["passes"] == true));
    assert_eq!(result["field_oracle"]["passes"], true);
    assert_eq!(result["poisson_oracle"]["passes"], true);
    assert_eq!(result["statistical_unit"], "patient");
}
