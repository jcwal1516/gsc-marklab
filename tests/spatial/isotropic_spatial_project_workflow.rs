use super::fixtures::{unmarked_pattern, window, SQUARE};
use crate::support::durable_node::run_in_memory;
use approx::assert_abs_diff_eq;
use marklab::{
    spatial::{
        IsotropicSpatialAnalysisNode, IsotropicSpatialConfig, IsotropicSpatialLimits,
        IsotropicSpatialResult, SpatialResultDocument,
    },
    workflow::{CacheStatus, MarklabProject, NodeId, WorkflowNode},
    Pattern,
};

type Document = SpatialResultDocument<IsotropicSpatialResult>;

fn pattern() -> Pattern {
    unmarked_pattern("isotropic-workflow-case", &[1.0, 3.0], &[5.0, 5.0])
}

fn config(maximum_arc_segment_tests: usize) -> IsotropicSpatialConfig {
    IsotropicSpatialConfig::new(
        vec![2.0],
        19,
        83,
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
fn isotropic_node_misses_hits_round_trips_and_invalidates_arc_limits() {
    let pattern = pattern();
    let window = window(SQUARE);
    let base_config = config(200_000);
    let mut project = MarklabProject::new();
    let node = IsotropicSpatialAnalysisNode::new(
        &mut project,
        NodeId::new("isotropic-spatial").expect("node ID"),
        &pattern,
        &window,
        &base_config,
    )
    .expect("node");
    let miss = run_in_memory(&mut project, &node);
    assert_eq!(miss.cache_status, CacheStatus::Miss);
    let hit = run_in_memory(&mut project, &node);
    assert_eq!(hit.cache_status, CacheStatus::Hit);
    assert_eq!(hit.output, miss.output);
    assert_eq!(project.successful_run_count(), 1);

    let direct = node.execute().expect("direct result");
    assert_eq!(miss.output.case_id, direct.case_id);
    assert_eq!(miss.output.correction, direct.correction);
    assert_eq!(miss.output.curve[0].directed_pairs, 2);
    assert_abs_diff_eq!(
        miss.output.curve[0].k.expect("canonical K"),
        direct.curve[0].k.expect("direct K"),
        epsilon = f64::EPSILON * 128.0
    );
    let document = Document::new(direct).expect("document");
    let encoded = document.to_json_pretty().expect("JSON");
    assert_eq!(
        encoded,
        include_str!("../fixtures/edge_estimators/isotropic_spatial.json")
    );
    assert!(encoded.contains("\"format\": \"marklab.isotropic_spatial\""));
    assert_eq!(
        Document::from_json(&encoded)
            .expect("decode")
            .to_json_pretty()
            .expect("normalized"),
        encoded
    );
    let mut unknown: serde_json::Value = serde_json::from_str(&encoded).expect("JSON value");
    unknown["unexpected"] = serde_json::json!(true);
    assert!(Document::from_json(&unknown.to_string()).is_err());
    let mut corrupted: serde_json::Value = serde_json::from_str(&encoded).expect("JSON value");
    corrupted["analysis"]["curve"][0]["inverse_visible_arc_fraction_sum"] = serde_json::json!(0.0);
    assert!(Document::from_json(&corrupted.to_string()).is_err());
    let mut uppercase: serde_json::Value = serde_json::from_str(&encoded).expect("JSON value");
    let digest = uppercase["analysis"]["geometry"]["logical_digest"]
        .as_str()
        .expect("geometry digest")
        .to_ascii_uppercase();
    uppercase["analysis"]["geometry"]["logical_digest"] = serde_json::json!(digest);
    let error = Document::from_json(&uppercase.to_string())
        .expect_err("an uppercase digest is not canonical");
    assert!(
        error
            .to_string()
            .contains("isotropic estimator identity or configuration is invalid"),
        "{error}"
    );

    let changed_config = config(199_999);
    let changed = IsotropicSpatialAnalysisNode::new(
        &mut project,
        NodeId::new("isotropic-spatial").expect("node ID"),
        &pattern,
        &window,
        &changed_config,
    )
    .expect("changed node");
    let changed_run = run_in_memory(&mut project, &changed);
    assert_eq!(changed_run.cache_status, CacheStatus::Miss);
    assert_ne!(changed_run.cache_key, miss.cache_key);
}
