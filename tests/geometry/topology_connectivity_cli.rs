#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn three_point_line_connectivity_transition_matches_union_find_oracle() {
    let result = run(
        "topology connectivity",
        r#"{
  "points":[
    {"id":"a","coordinates_um":[0.0,0.0]},
    {"id":"b","coordinates_um":[1.0,0.0]},
    {"id":"c","coordinates_um":[2.0,0.0]}
  ],
  "radii_um":[0.5,1.0,2.0],
  "window":{"minimum_um":[0.0,-0.5],"maximum_um":[2.0,0.5]},
  "boundary_tolerance_um":0.000000000001,
  "maximum_pairs":100
}"#,
    );
    assert_eq!(result["format"], "marklab.connectivity_transition");
    assert_eq!(result["curves"][0]["component_count"], 3);
    assert!((result["curves"][0]["largest_fraction"].as_f64().unwrap() - 1.0 / 3.0).abs() < 1e-12);
    assert!((result["curves"][0]["susceptibility"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(result["curves"][0]["spans_left_right"], false);
    assert_eq!(result["curves"][1]["component_count"], 1);
    assert_eq!(result["curves"][1]["largest_fraction"], 1.0);
    assert_eq!(result["curves"][1]["spans_left_right"], true);
    assert_eq!(result["critical_radius_um"], 1.0);
    assert_eq!(
        result["critical_radius_rule"],
        "first_declared_boundary_spanning_radius"
    );
    assert_eq!(
        result["claim_status"],
        "experimental_finite_size_connectivity"
    );
}
