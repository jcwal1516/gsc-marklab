#![cfg(feature = "cli")]

use super::fixtures::on_path;
use crate::support::command::run;

#[test]
fn path_signal_wavelet_energy_matches_its_single_eigenmode_oracle() {
    let result = run(
        "graph wavelet",
        on_path(serde_json::json!({
            "scales": [1.0, 2.0],
            "lowpass_scale": 1.0
        })),
    );
    assert_eq!(result["format"], "marklab.graph_spectral_wavelet");
    assert_eq!(result["kernel"], "x_exp_minus_x");
    let expected_scale_one_energy = 2.0 * (-2.0_f64).exp();
    assert!(
        (result["scales"][0]["energy"].as_f64().unwrap() - expected_scale_one_energy).abs() < 1e-10
    );
    assert!((result["scaling_energy"].as_f64().unwrap() - expected_scale_one_energy).abs() < 1e-10);
    assert!(result["scales"][1]["energy"].as_f64().unwrap() < expected_scale_one_energy);
    assert_eq!(result["nodes"][0]["id"], "a");
}
