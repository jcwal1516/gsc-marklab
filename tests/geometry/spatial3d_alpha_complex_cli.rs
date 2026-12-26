#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn gudhi_3d_alpha_complex_recovers_regular_tetrahedron_filtration() {
    let fixture = serde_json::json!({
        "coordinate_frame":"volume_um",
        "points":[
            {"point_id":"a","coordinates_um":[0.0,0.0,0.0]},
            {"point_id":"b","coordinates_um":[2.0,0.0,0.0]},
            {"point_id":"c","coordinates_um":[1.0,3.0_f64.sqrt(),0.0]},
            {"point_id":"d","coordinates_um":[1.0,3.0_f64.sqrt()/3.0,2.0*(2.0_f64/3.0).sqrt()]}
        ],
        "maximum_squared_alpha_um2":2.0,
        "maximum_homology_dimension":2,
        "timeout_seconds":60
    });
    let result = run("spatial3d alpha-complex", fixture.to_string());
    assert_eq!(result["format"], "marklab.alpha_complex_3d");
    assert_eq!(result["backend"]["version"], "gudhi-3.13.0");
    assert_eq!(
        result["simplex_counts_by_dimension"],
        serde_json::json!([4, 6, 4, 1])
    );
    assert!(
        (result["tetrahedra"][0]["squared_alpha_um2"]
            .as_f64()
            .unwrap()
            - 1.5)
            .abs()
            < 1e-10
    );
    assert_eq!(result["maximum_simplex_dimension"], 3);
    assert_eq!(result["boundary_squared_max_absolute"], 0);
    assert_eq!(
        result["claim_status"],
        "experimental_synthetic_exact_3d_alpha_complex"
    );

    // Cutting before edges, faces, or the filling tetrahedron must retain the
    // essential features in the actual highest dimension of the complex.
    for (cutoff, dimension, counts) in [
        (0.5, 0, [4, 0, 0]),
        (1.1, 1, [4, 3, 0]),
        (1.4, 2, [4, 3, 1]),
    ] {
        let mut truncated = fixture.clone();
        truncated["maximum_squared_alpha_um2"] = serde_json::json!(cutoff);
        let result = run("spatial3d alpha-complex", truncated.to_string());
        assert_eq!(result["maximum_simplex_dimension"], dimension);
        for (homology, count) in counts.into_iter().enumerate() {
            let intervals = result["persistence_diagrams"][homology.to_string()]
                .as_array()
                .unwrap();
            assert_eq!(intervals.len(), count, "cutoff {cutoff}, H{homology}");
            if homology == dimension as usize {
                assert!(intervals.iter().all(|interval| {
                    interval["essential"] == true && interval["death_squared_alpha_um2"].is_null()
                }));
            }
        }
    }
}
