#![cfg(feature = "cli")]

use super::fixtures::on_path;
use crate::support::command::run;

#[test]
fn scattering_and_declared_stability_match_path_signal_oracles() {
    let result = run(
        "graph scattering",
        on_path(serde_json::json!({
            "scales": [1.0, 2.0],
            "maximum_order": 1,
            "stability_ratio_tolerance": 1.0,
            "perturbations": [
              {"id": "constant-shift", "signal_delta": [0.1, 0.1, 0.1]}
            ]
        })),
    );
    assert_eq!(result["format"], "marklab.graph_scattering");
    let features = result["features"].as_array().unwrap();
    assert_eq!(features[0]["path"], serde_json::json!([]));
    assert!(features[0]["value"].as_f64().unwrap().abs() < 1e-10);
    assert_eq!(features[1]["path"], serde_json::json!([1.0]));
    let expected = 2.0 * (-1.0_f64).exp() / 3.0;
    assert!((features[1]["value"].as_f64().unwrap() - expected).abs() < 1e-10);
    let stability = &result["stability"][0];
    assert!((stability["feature_delta"].as_f64().unwrap() - 0.1).abs() < 1e-10);
    assert!(
        (stability["perturbation_magnitude"].as_f64().unwrap() - 0.03_f64.sqrt()).abs() < 1e-10
    );
    assert!(stability["passed"].as_bool().unwrap());
}
