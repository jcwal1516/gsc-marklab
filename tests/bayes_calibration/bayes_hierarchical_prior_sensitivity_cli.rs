#![cfg(feature = "cli")]

use std::collections::HashSet;

use crate::support::{
    bayes_inputs::patient_models::{HIERARCHICAL_NORMAL, HIERARCHICAL_NORMAL_CSV},
    command::run,
};

#[test]
fn patient_hierarchy_reports_one_at_a_time_prior_sensitivity() {
    let result = run(
        &format!(
            "bayes hierarchical-normal-prior-sensitivity {HIERARCHICAL_NORMAL} \
             --lower-scale-multiplier 0.75 --upper-scale-multiplier 1.5 \
             --material-standardized-shift 0.5 --tune 2000 --draws 2000 --target-accept 0.99 \
             --seed 20260825"
        ),
        HIERARCHICAL_NORMAL_CSV,
    );
    assert_eq!(
        result["format"],
        "marklab.bayesian_hierarchical_prior_sensitivity"
    );
    assert_eq!(result["version"], 1);
    assert_eq!(result["fit_state"], "complete", "{result}");
    assert_eq!(result["base_scenario"], "baseline");
    let scenarios = result["scenarios"].as_array().expect("scenarios");
    assert_eq!(scenarios.len(), 5);
    assert_eq!(result["material_standardized_shift"], 0.5);
    let baseline = &scenarios[0]["posterior"];
    let mut requests = HashSet::new();
    let mut material = Vec::new();
    for (scenario, (name, global_sd, between_sd)) in scenarios.iter().zip([
        ("baseline", 5.0, 2.0),
        ("between_patient_sd_lower", 5.0, 1.5),
        ("between_patient_sd_upper", 5.0, 3.0),
        ("global_sd_lower", 3.75, 2.0),
        ("global_sd_upper", 7.5, 2.0),
    ]) {
        assert_eq!(scenario["scenario_id"], name);
        assert_eq!(scenario["global_prior_sd"], global_sd);
        assert_eq!(scenario["between_patient_sd_prior"], between_sd);
        assert_eq!(scenario["fit_state"], "complete");
        assert_eq!(scenario["diagnostics"]["divergences"], 0);
        // Relabeling one baseline fit would reuse its request identity.
        assert!(requests.insert(scenario["request_sha256"].as_str().unwrap()));
        let mut maximum = 0.0_f64;
        for (parameter, field) in [
            ("global_mean", "global_mean_shift_standardized"),
            (
                "between_patient_sd",
                "between_patient_sd_shift_standardized",
            ),
        ] {
            let scale = baseline[parameter]["sd"].as_f64().unwrap();
            assert!(scale > 0.0);
            let shift = (scenario["posterior"][parameter]["mean"].as_f64().unwrap()
                - baseline[parameter]["mean"].as_f64().unwrap())
                / scale;
            assert!(
                (scenario[field].as_f64().unwrap() - shift).abs() < 1e-12,
                "{name}, {parameter}"
            );
            maximum = maximum.max(shift.abs());
        }
        assert!(
            (scenario["maximum_absolute_standardized_shift"]
                .as_f64()
                .unwrap()
                - maximum)
                .abs()
                < 1e-12
        );
        assert_eq!(scenario["material_shift"], maximum >= 0.5);
        if maximum >= 0.5 {
            material.push(name);
        }
    }
    assert_eq!(
        result["material_shift_scenarios"],
        serde_json::json!(material)
    );
    assert_eq!(
        result["sensitivity_state"],
        if material.is_empty() {
            "stable_within_declared_prior_grid"
        } else {
            "sensitive_within_declared_prior_grid"
        }
    );
    assert_eq!(result["claim_status"], "experimental_prior_sensitivity");
}
