#![cfg(feature = "cli")]

use crate::support::{
    bayes_inputs::replicated_patterns::{correlated_types, CORRELATED_TYPES},
    command::run,
};

#[test]
fn correlated_multitype_lgcp_exposes_identified_cross_type_covariance_and_spatial_ppc() {
    // The reference type leads the pairs, so choose one that does not sort first.
    let options = CORRELATED_TYPES.replace("--reference-type A", "--reference-type B");
    assert_ne!(options, CORRELATED_TYPES);
    let result = run(
        &format!("bayes fit-correlated-replicated-arbitrary-window-multitype-lgcp {options}"),
        correlated_types(),
    );
    assert_eq!(
        result["format"],
        "marklab.correlated_replicated_arbitrary_window_multitype_lgcp"
    );
    assert_eq!(result["statistical_unit"], "patient");
    assert_eq!(result["type_count"], 3);
    assert_eq!(
        result["cross_type_correlations"].as_array().unwrap().len(),
        3
    );
    assert_eq!(
        result["correlation_parameterization"],
        "lower_triangular_lkj_cholesky_with_positive_marginal_field_scales"
    );
    assert!(
        result["coregionalization_oracle"]["maximum_absolute_error"]
            .as_f64()
            .unwrap()
            < 1e-12
    );
    assert_eq!(
        result["pattern_type_posterior_predictive"]
            .as_array()
            .unwrap()
            .len(),
        48
    );
    let correlations = result["cross_type_correlations"].as_array().unwrap();
    for row in correlations {
        let summary = &row["correlation"];
        assert!((-1.0..=1.0).contains(&summary["mean"].as_f64().unwrap()));
        assert!((-1.0..=1.0).contains(&summary["interval_lower"].as_f64().unwrap()));
        assert!((-1.0..=1.0).contains(&summary["interval_upper"].as_f64().unwrap()));
    }
    let mean_for = |left: &str, right: &str| {
        correlations
            .iter()
            .find(|row| row["type_a"] == left && row["type_b"] == right)
            .unwrap()["correlation"]["mean"]
            .as_f64()
            .unwrap()
    };
    assert!(mean_for("B", "A") > 0.1, "{correlations:?}");
    assert!(mean_for("A", "C") < -0.1, "{correlations:?}");
    let matrix = result["posterior_mean_correlation_matrix"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(matrix.len(), 9);
    for index in 0..3 {
        assert!((matrix[index * 3 + index] - 1.0).abs() < 1e-12);
        for other in 0..3 {
            assert!((matrix[index * 3 + other] - matrix[other * 3 + index]).abs() < 1e-12);
        }
    }
    let determinant = matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7])
        - matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6])
        + matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
    assert!(determinant > 0.0, "{matrix:?}");
    assert_eq!(result["backend"]["name"], "numpyro");
    assert!(matches!(
        result["fit_state"].as_str().unwrap(),
        "complete" | "nonconverged"
    ));
}
