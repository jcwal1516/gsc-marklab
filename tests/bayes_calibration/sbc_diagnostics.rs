use serde_json::Value;

pub const ACCEPTANCE: &str = "--replicates 20 --minimum-rank-uniformity-p-value 0.001 \
    --minimum-coverage-90 0.7 --maximum-coverage-90 1";

#[track_caller]
pub fn assert_every_replicate_is_ranked(diagnostic: &Value) {
    assert_eq!(
        diagnostic["rank_histogram"]
            .as_array()
            .unwrap()
            .iter()
            .map(|count| count.as_u64().unwrap())
            .sum::<u64>(),
        20,
        "{diagnostic}"
    );
}

#[track_caller]
pub fn assert_calibrated(diagnostic: &Value, minimum_coverage_90: f64) {
    assert_every_replicate_is_ranked(diagnostic);
    assert!(
        diagnostic["rank_uniformity_p_value"].as_f64().unwrap() >= 0.001,
        "{diagnostic}"
    );
    assert!(
        (minimum_coverage_90..=1.0).contains(&diagnostic["coverage_90"].as_f64().unwrap()),
        "{diagnostic}"
    );
}
