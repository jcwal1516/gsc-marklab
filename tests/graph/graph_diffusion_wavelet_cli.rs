#![cfg(feature = "cli")]

use super::fixtures::on_path;
use crate::support::command::run;

#[test]
fn diffusion_wavelet_separates_the_path_lambda_one_signal_at_level_two() {
    let result = run(
        "graph diffusion-wavelet",
        on_path(serde_json::json!({
            "tolerance": 0.5,
            "maximum_levels": 4
        })),
    );
    assert_eq!(result["format"], "marklab.graph_diffusion_wavelet");
    let levels = result["tree"]["levels"].as_array().unwrap();
    assert_eq!(levels.len(), 2);
    assert_eq!(levels[0]["retained_rank"], 2);
    assert_eq!(levels[1]["retained_rank"], 1);
    assert_eq!(
        result["transform"]["detail_by_level"][0]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let second_detail = result["transform"]["detail_by_level"][1]
        .as_array()
        .unwrap();
    assert_eq!(second_detail.len(), 1);
    assert!((second_detail[0].as_f64().unwrap().abs() - 2.0_f64.sqrt()).abs() < 1e-10);
    assert!(result["transform"]["coarse"][0].as_f64().unwrap().abs() < 1e-10);
    assert!(
        result["transform"]["reconstruction_max_abs_error"]
            .as_f64()
            .unwrap()
            < 1e-10
    );
}
