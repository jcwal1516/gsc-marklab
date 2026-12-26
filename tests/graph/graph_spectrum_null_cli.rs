#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn constant_signal_matches_the_complete_tie_erl_oracle() {
    let result = run(
        "graph spectrum-null",
        r#"{
  "graph": {
    "nodes": [
      {"id":"a","coordinates_um":[0.0,0.0],"signal":1.0},
      {"id":"b","coordinates_um":[1.0,0.0],"signal":1.0},
      {"id":"c","coordinates_um":[2.0,0.0],"signal":1.0},
      {"id":"d","coordinates_um":[3.0,0.0],"signal":1.0}
    ],
    "radius_um":1.1,
    "weight":"binary",
    "laplacian":"combinatorial",
    "bands":[
      {"id":"low","minimum":0.0,"maximum":0.5},
      {"id":"high","minimum":0.5,"maximum":4.1}
    ],
    "maximum_pairs":100
  },
  "node_strata":[
    {"node_id":"a","stratum":"all"},
    {"node_id":"b","stratum":"all"},
    {"node_id":"c","stratum":"all"},
    {"node_id":"d","stratum":"all"}
  ],
  "permutations":39,
  "alpha":0.05,
  "seed":123
}"#,
    );
    assert_eq!(result["format"], "marklab.graph_spectrum_null");
    assert_eq!(result["p_global"], 1.0);
    assert_eq!(result["low_frequency_p_value"], 1.0);
    assert!((result["bands"][0]["observed"].as_f64().unwrap() - 4.0).abs() < 1e-10);
    assert!(result["bands"][1]["observed"].as_f64().unwrap().abs() < 1e-10);
    assert_eq!(result["bands"][0]["lower"], result["bands"][0]["observed"]);
    assert_eq!(result["bands"][0]["upper"], result["bands"][0]["observed"]);
    assert_eq!(result["permutations_completed"], 39);
    assert_eq!(
        result["permutation_unit"],
        "complete_signal_rows_within_declared_strata"
    );
}
