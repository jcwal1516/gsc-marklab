#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn declared_single_pixel_segmentation_perturbation_is_replayed_and_quantified() {
    let result = run(
        "topology stability",
        r#"{
  "base_mask":[
    [false,false,false,false,false],
    [false,false,false,false,false],
    [false,false,true,false,false],
    [false,false,false,false,false],
    [false,false,false,false,false]
  ],
  "pixel_size_um":1.0,
  "perturbation_generator":{
    "kind":"toggle_declared_pixels",
    "candidate_pixels":[[2,3]],
    "toggles_per_repetition":1
  },
  "scales_um":[0.0,1.0],
  "repetitions":1,
  "seed":99,
  "timeout_seconds":30
}"#,
    );
    assert_eq!(result["format"], "marklab.topology_stability");
    assert_eq!(result["seed"], 99);
    assert_eq!(result["results"].as_array().unwrap().len(), 1);
    assert_eq!(
        result["results"][0]["toggled_pixels"],
        serde_json::json!([[2, 3]])
    );
    assert_eq!(result["results"][0]["euler_curve_linf"], 0.0);
    assert!(
        (result["results"][0]["minkowski_relative_error"]
            .as_f64()
            .unwrap()
            - 1.0)
            .abs()
            < 1e-12
    );
    assert_eq!(result["results"][0]["critical_radius_shift_um"], 1.0);
    // Both masks are one connected component without holes, so neither has a finite interval.
    assert_eq!(result["results"][0]["diagram_bottleneck"], 0.0);
    assert_eq!(result["results"][0]["landscape_l2"], 0.0);
    assert_eq!(
        result["claim_status"],
        "experimental_declared_segmentation_perturbations"
    );
}
