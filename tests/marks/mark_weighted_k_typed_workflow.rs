use approx::assert_abs_diff_eq;
use marklab::marks::{
    continuous_mark_weighted_k, MarkWeightedKConfig, MarkWeightedKError, MarkWeightedKLimits,
    MarkWeightedKPointStatus, ScalarMarkId,
};

use super::pair_fixtures::nucleus_area_fixture;
use crate::support::mark_columns::declared_input;

fn config(mark_id: ScalarMarkId, seed: u64) -> MarkWeightedKConfig {
    MarkWeightedKConfig::new(
        mark_id,
        vec![0.5, 1.1],
        31,
        seed,
        0.05,
        MarkWeightedKLimits::new(16, 16, 64, 64 * 31, 1 << 20).expect("limits"),
    )
    .expect("configuration")
}

#[test]
fn cumulative_weighted_and_unweighted_k_match_hand_oracles() {
    let ((fixture, pattern, table, window), mark_id) = nucleus_area_fixture([1.0, 2.0, 3.0, 4.0]);
    let input = declared_input(&fixture, &pattern, &table);
    let result = continuous_mark_weighted_k(&input, &window, &config(mark_id.clone(), 20260827))
        .expect("weighted K");
    let replay = continuous_mark_weighted_k(&input, &window, &config(mark_id, 20260827))
        .expect("deterministic replay");
    assert_eq!(result, replay);
    assert_eq!(
        result.weight_function,
        marklab::marks::WeightFunction::ProductOverGlobalArithmeticMeanSquared
    );
    assert_eq!(
        result.edge_correction,
        marklab::spatial::EdgeCorrection::StandardBorderReducedSample
    );
    assert_abs_diff_eq!(result.global_mark_mean, 2.5);
    assert_abs_diff_eq!(result.expected_random_label_weight, 14.0 / 15.0);
    assert_eq!(result.geometry.directed_pair_count, 6);

    let first = &result.curve[0];
    assert_eq!(first.status, MarkWeightedKPointStatus::Available);
    assert_eq!(first.eligible_centers, 4);
    assert_eq!(first.directed_pairs, 0);
    assert_eq!(first.weighted_k, Some(0.0));
    assert_eq!(first.unweighted_k, Some(0.0));

    let radius = &result.curve[1];
    assert_eq!(radius.status, MarkWeightedKPointStatus::Available);
    assert_eq!(radius.eligible_centers, 4);
    assert_eq!(radius.directed_pairs, 6);
    assert_abs_diff_eq!(radius.mark_product_sum, 40.0);
    assert_abs_diff_eq!(radius.normalized_weight_sum, 6.4);
    assert_abs_diff_eq!(radius.unweighted_k.expect("unweighted K"), 10.5);
    assert_abs_diff_eq!(
        radius.weighted_k.expect("weighted K"),
        11.2,
        epsilon = 1.0e-12
    );
    assert_abs_diff_eq!(
        radius
            .expected_random_label_weighted_k
            .expect("expected weighted K"),
        9.8,
        epsilon = 1.0e-12
    );
    assert_abs_diff_eq!(radius.theoretical_k, std::f64::consts::PI * 1.1_f64.powi(2));
    assert!(radius.inference_eligible);
    assert_eq!(result.inference.permutations_requested, 31);
    assert!(result.inference.weighted_k.is_some());
}

#[test]
fn independent_python_cumulative_pair_fixture_matches() {
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../fixtures/mark_weighted_k/python_line_oracle.json"
    ))
    .expect("Python oracle JSON");
    let ((fixture, pattern, table, window), mark_id) = nucleus_area_fixture([1.0, 2.0, 3.0, 4.0]);
    let input = declared_input(&fixture, &pattern, &table);
    let result = continuous_mark_weighted_k(&input, &window, &config(mark_id, 20260827))
        .expect("weighted K");
    for (observed, expected) in result
        .curve
        .iter()
        .zip(oracle["curve"].as_array().expect("curve"))
    {
        assert_eq!(
            observed.eligible_centers as u64,
            expected["eligible_centers"].as_u64().expect("eligible")
        );
        assert_eq!(
            observed.directed_pairs as u64,
            expected["directed_pairs"].as_u64().expect("pairs")
        );
        assert_abs_diff_eq!(
            observed.mark_product_sum,
            expected["mark_product_sum"].as_f64().expect("product")
        );
        assert_abs_diff_eq!(
            observed.weighted_k.expect("weighted"),
            expected["weighted_k"].as_f64().expect("weighted"),
            epsilon = 1.0e-12
        );
        assert_abs_diff_eq!(
            observed.unweighted_k.expect("unweighted"),
            expected["unweighted_k"].as_f64().expect("unweighted"),
            epsilon = 1.0e-12
        );
    }
}

#[test]
fn constant_marks_missing_identity_and_one_short_resources_fail() {
    assert!(MarkWeightedKConfig::new(
        ScalarMarkId::new("nucleus_area_um2").expect("ID"),
        vec![f64::MAX],
        31,
        7,
        0.05,
        MarkWeightedKLimits::new(16, 16, 64, 64 * 31, 1 << 20).expect("limits"),
    )
    .is_err());
    let ((fixture, pattern, table, window), mark_id) = nucleus_area_fixture([2.0, 2.0, 2.0, 2.0]);
    let input = declared_input(&fixture, &pattern, &table);
    assert!(matches!(
        continuous_mark_weighted_k(&input, &window, &config(mark_id, 7)),
        Err(MarkWeightedKError::ZeroMarkVariance)
    ));
    let missing = config(ScalarMarkId::new("different_continuous").expect("ID"), 7);
    assert!(matches!(
        continuous_mark_weighted_k(&input, &window, &missing),
        Err(MarkWeightedKError::MissingContinuousMark)
    ));

    let ((fixture, pattern, table, window), mark_id) = nucleus_area_fixture([1.0, 2.0, 3.0, 4.0]);
    let input = declared_input(&fixture, &pattern, &table);
    let baseline = continuous_mark_weighted_k(&input, &window, &config(mark_id.clone(), 11))
        .expect("baseline estimate");
    let one_short = MarkWeightedKConfig::new(
        mark_id,
        vec![0.5, 1.1],
        31,
        11,
        0.05,
        MarkWeightedKLimits::new(
            16,
            16,
            64,
            64 * 31,
            baseline.geometry.estimated_storage_bytes - 1,
        )
        .expect("limits"),
    )
    .expect("config");
    assert!(matches!(
        continuous_mark_weighted_k(&input, &window, &one_short),
        Err(MarkWeightedKError::RetainedByteLimitExceeded { required, maximum })
            if required == baseline.geometry.estimated_storage_bytes && required == maximum + 1
    ));
}

#[test]
fn adjacent_similar_marks_raise_weighted_k_without_changing_unweighted_k() {
    let run = |areas| {
        let ((fixture, pattern, table, window), mark_id) = nucleus_area_fixture(areas);
        let input = declared_input(&fixture, &pattern, &table);
        continuous_mark_weighted_k(&input, &window, &config(mark_id, 59)).expect("weighted K")
    };
    let adjacent = run([1.0, 2.0, 3.0, 4.0]);
    let alternating = run([1.0, 4.0, 2.0, 3.0]);
    assert!(adjacent.curve[1].weighted_k > alternating.curve[1].weighted_k);
    assert_eq!(
        adjacent.curve[1].unweighted_k,
        alternating.curve[1].unweighted_k
    );
}
