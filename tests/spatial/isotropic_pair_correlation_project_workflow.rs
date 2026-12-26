use super::fixtures::{unmarked_pattern, window, SQUARE};
use crate::support::durable_node::run_in_memory;
use approx::assert_abs_diff_eq;
use marklab::{
    spatial::{
        IsotropicPairCorrelationAnalysisNode, IsotropicPairCorrelationConfig,
        IsotropicPairCorrelationResult, IsotropicSpatialLimits, SpatialResultDocument,
    },
    workflow::{CacheStatus, MarklabProject, NodeId, WorkflowNode},
    Pattern,
};

type Document = SpatialResultDocument<IsotropicPairCorrelationResult>;

fn pattern() -> Pattern {
    unmarked_pattern("isotropic-g-workflow", &[1.0, 3.0], &[5.0, 5.0])
}

fn config(maximum_arc_segment_tests: usize) -> IsotropicPairCorrelationConfig {
    IsotropicPairCorrelationConfig::new(
        vec![2.0],
        0.5,
        19,
        71,
        0.05,
        IsotropicSpatialLimits::new(
            16,
            8,
            1_000,
            2_000,
            maximum_arc_segment_tests,
            100_000,
            100_000,
            1 << 20,
        )
        .expect("limits"),
    )
    .expect("config")
}

#[test]
fn isotropic_g_node_misses_hits_round_trips_and_invalidates_arc_limits() {
    let pattern = pattern();
    let window = window(SQUARE);
    let base = config(200_000);
    let mut project = MarklabProject::new();
    let node = IsotropicPairCorrelationAnalysisNode::new(
        &mut project,
        NodeId::new("isotropic-pair-correlation").expect("ID"),
        &pattern,
        &window,
        &base,
    )
    .expect("node");
    let miss = run_in_memory(&mut project, &node);
    assert_eq!(miss.cache_status, CacheStatus::Miss);
    let hit = run_in_memory(&mut project, &node);
    assert_eq!(hit.cache_status, CacheStatus::Hit);
    assert_eq!(hit.output, miss.output);
    assert_eq!(project.successful_run_count(), 1);

    let direct = node.execute().expect("direct");
    assert_abs_diff_eq!(
        miss.output.curve[0].g.unwrap(),
        direct.curve[0].g.unwrap(),
        epsilon = f64::EPSILON * 128.0
    );
    let encoded = Document::new(direct)
        .and_then(|document| document.to_json_pretty())
        .expect("JSON");
    assert_eq!(
        encoded,
        include_str!("../fixtures/edge_estimators/isotropic_pair_correlation.json")
    );
    assert!(encoded.contains("\"format\": \"marklab.isotropic_pair_correlation\""));
    assert_eq!(
        Document::from_json(&encoded)
            .expect("decode")
            .to_json_pretty()
            .expect("stable"),
        encoded
    );
    let mut corrupt: serde_json::Value = serde_json::from_str(&encoded).expect("value");
    corrupt["analysis"]["curve"][0]["inverse_visible_arc_weighted_kernel_sum"] =
        serde_json::json!(0.0);
    assert!(Document::from_json(&corrupt.to_string()).is_err());

    let changed_config = config(199_999);
    let changed = IsotropicPairCorrelationAnalysisNode::new(
        &mut project,
        NodeId::new("isotropic-pair-correlation").expect("ID"),
        &pattern,
        &window,
        &changed_config,
    )
    .expect("changed");
    let changed_run = run_in_memory(&mut project, &changed);
    assert_eq!(changed_run.cache_status, CacheStatus::Miss);
    assert_ne!(changed_run.cache_key, miss.cache_key);
}
