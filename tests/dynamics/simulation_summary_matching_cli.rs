#![cfg(feature = "cli")]

use crate::support::command::run;

#[test]
fn soft_pair_histogram_matches_the_gaussian_oracle_and_is_permutation_invariant() {
    let mut specification = serde_json::json!({
        "window": {"xmin_um": 0.0, "ymin_um": 0.0, "xmax_um": 3.0, "ymax_um": 3.0},
        "observed": [{"point_id": "o1", "x_um": 0.0, "y_um": 0.0}, {"point_id": "o2", "x_um": 1.0, "y_um": 0.0}],
        "generated": [{"point_id": "g1", "x_um": 0.0, "y_um": 0.0}, {"point_id": "g2", "x_um": 1.5, "y_um": 0.0}],
        "radius_centers_um": [1.0, 2.0],
        "summary_weights": [1.0, 2.0],
        "bandwidth_um": 0.5,
        "normalization": "pair_probability_density",
        "maximum_pair_bin_visits": 100
    });
    let result = run("simulate summary-matching", specification.to_string());
    let peak = 1.0 / (0.5 * (2.0 * std::f64::consts::PI).sqrt());
    assert!((result["observed"]["bins"][0]["value"].as_f64().unwrap() - peak).abs() < 1e-12);
    // The remaining references evaluate the Gaussian densities in 30-digit arithmetic.
    let close = |value: &serde_json::Value, expected: f64| {
        assert!(
            (value.as_f64().unwrap() - expected).abs() < 1e-12,
            "{value} != {expected}"
        );
    };
    close(&result["loss"]["total"], 0.381_251_392_784_246_84);
    close(
        &result["observed"]["bins"][1]["derivative_sum_wrt_pair_distance"],
        0.431_927_732_105_504_4,
    );
    assert_eq!(result["observed"]["pair_count"], 1);
    assert_eq!(result["generated"]["pair_count"], 1);
    assert_eq!(
        result["differentiability"],
        "analytic_in_pair_distances_away_from_coincident_points"
    );

    // A third point gives pair distances 1, 2 and sqrt(5), averaged over three pairs.
    specification["observed"] = serde_json::json!([
        {"point_id": "o1", "x_um": 0.0, "y_um": 0.0},
        {"point_id": "o2", "x_um": 1.0, "y_um": 0.0},
        {"point_id": "o3", "x_um": 0.0, "y_um": 2.0}
    ]);
    let averaged = run("simulate summary-matching", specification.to_string());
    let bins = &averaged["observed"]["bins"];
    close(&bins[0]["value"], 0.314_479_206_690_881_8);
    close(&bins[1]["value"], 0.539_866_213_285_726_2);
    close(
        &bins[0]["derivative_sum_wrt_pair_distance"],
        -0.205_896_532_072_599_56,
    );
    close(&averaged["loss"]["total"], 0.034_972_610_093_673_956);

    specification["generated"] = specification["observed"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .cloned()
        .collect::<Vec<_>>()
        .into();
    let identical = run("simulate summary-matching", specification.to_string());
    assert!(identical["loss"]["total"].as_f64().unwrap().abs() < 1e-15);
}
