#![cfg(feature = "cli")]

use super::fixtures::on_path;
use crate::support::command::run;

#[test]
fn adaptive_chebyshev_heat_matches_the_exact_path_eigenmode() {
    let result = run(
        "graph chebyshev-heat",
        on_path(serde_json::json!({
            "time": 1.0,
            "tolerance": 0.00000001,
            "maximum_order": 32
        })),
    );
    assert_eq!(result["format"], "marklab.graph_chebyshev_heat");
    assert!(result["selected_order"].as_u64().unwrap() <= 32);
    assert!(result["verified_grid_error"].as_f64().unwrap() <= 1e-8);
    assert_eq!(
        result["error_bound_kind"],
        "dense_grid_plus_truncated_reference_tail"
    );
    assert!(result["maximum_signal_error"].as_f64().unwrap() <= 1e-8);
    let expected = (-1.0_f64).exp();
    let applied = result["approximate_signal"].as_array().unwrap();
    assert!((applied[0].as_f64().unwrap() - expected).abs() <= 1e-8);
    assert!(applied[1].as_f64().unwrap().abs() <= 1e-8);
    assert!((applied[2].as_f64().unwrap() + expected).abs() <= 1e-8);
    assert_eq!(result["algorithm"], "adaptive_chebyshev_heat");
}
