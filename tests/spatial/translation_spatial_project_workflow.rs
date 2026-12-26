use super::fixtures::{unmarked_pattern, window, L_SHAPE};
use crate::support::durable_node::run_in_memory;
use marklab::{
    spatial::{
        SpatialResultDocument, TranslationSpatialAnalysisNode, TranslationSpatialConfig,
        TranslationSpatialLimits, TranslationSpatialResult,
    },
    workflow::{CacheStatus, MarklabProject, NodeId, WorkflowNode},
    Pattern,
};

type Document = SpatialResultDocument<TranslationSpatialResult>;

fn pattern() -> Pattern {
    unmarked_pattern("translation-workflow-case", &[0.5, 1.5], &[0.5, 0.5])
}

fn config(seed: u64, maximum_overlap_evaluations: usize) -> TranslationSpatialConfig {
    TranslationSpatialConfig::new(
        vec![1.0],
        19,
        seed,
        0.05,
        TranslationSpatialLimits::new(
            16,
            8,
            1_000,
            maximum_overlap_evaluations,
            100_000,
            1_000,
            100_000,
            1 << 20,
        )
        .expect("limits"),
    )
    .expect("config")
}

#[test]
fn translation_node_misses_hits_round_trips_and_invalidates_overlap_limits() {
    let pattern = pattern();
    let window = window(L_SHAPE);
    let base_config = config(71, 1_000);
    let mut project = MarklabProject::new();
    let node = TranslationSpatialAnalysisNode::new(
        &mut project,
        NodeId::new("translation-spatial").expect("node ID"),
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
    assert_eq!(miss.output, direct);
    let document = Document::new(direct).expect("document");
    let encoded = document.to_json_pretty().expect("JSON");
    assert_eq!(
        encoded,
        include_str!("../fixtures/edge_estimators/translation_spatial.json")
    );
    assert!(encoded.contains("\"format\": \"marklab.translation_spatial\""));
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
    corrupted["analysis"]["curve"][0]["translation_weight_sum"] = serde_json::json!(0.0);
    assert!(Document::from_json(&corrupted.to_string()).is_err());
    let mut corrupt_work: serde_json::Value = serde_json::from_str(&encoded).expect("JSON value");
    corrupt_work["analysis"]["geometry"]["total_overlap_candidate_work"] = serde_json::json!(0);
    assert!(Document::from_json(&corrupt_work.to_string()).is_err());

    let changed_config = config(71, 999);
    let changed = TranslationSpatialAnalysisNode::new(
        &mut project,
        NodeId::new("translation-spatial").expect("node ID"),
        &pattern,
        &window,
        &changed_config,
    )
    .expect("changed node");
    let changed_run = run_in_memory(&mut project, &changed);
    assert_eq!(changed_run.cache_status, CacheStatus::Miss);
    assert_ne!(changed_run.cache_key, miss.cache_key);
}
