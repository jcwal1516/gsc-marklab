use marklab::{
    marks::{
        ProbabilityPairAnalysisNode, ProbabilityPairConfig, ProbabilityPairLimits,
        ProbabilityPairResult,
    },
    workflow::{CacheStatus, NodeId, WorkflowNode},
};

use super::pair_fixtures::probability_fixture;
use crate::support::{
    durable_node::{assert_reopens, open_and_execute},
    mark_columns::declared_input,
};

fn run_once(
    project_path: &std::path::Path,
    seed: u64,
) -> (CacheStatus, ProbabilityPairResult, usize) {
    let ((mut fixture, pattern, table, window), mark_id) =
        probability_fixture([1.0, 0.5, 0.0, 1.0]);
    let input = declared_input(&fixture, &pattern, &table);
    let config = ProbabilityPairConfig::new(
        mark_id,
        vec![0.5, 1.1],
        31,
        seed,
        0.05,
        ProbabilityPairLimits::new(16, 16, 64, 64 * 31, 1 << 20).expect("limits"),
    )
    .expect("config");
    let node = ProbabilityPairAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("probability-pair").expect("node ID"),
        &input,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        project_path,
        &mut fixture.project,
        &node,
        ("marklab.probability_pair", 1),
        Some(&fixture.store),
    )
}

#[test]
fn probability_pair_reopens_as_a_verified_hit_and_seed_change_misses() {
    assert_reopens(run_once, 20260827, [20260828]);
}

#[test]
fn many_tiny_probabilities_beside_a_large_one_decode() {
    // Each 1e-16 is lost when added to 1 one at a time, but their sum is not.
    let mut probabilities = [1.0e-16_f32; 64];
    probabilities[0] = 1.0;
    let ((mut fixture, pattern, table, window), mark_id) = probability_fixture(probabilities);
    let input = declared_input(&fixture, &pattern, &table);
    let config = ProbabilityPairConfig::new(
        mark_id,
        vec![1.1],
        31,
        7,
        0.05,
        ProbabilityPairLimits::new(64, 16, 256, 256 * 31, 1 << 20).expect("limits"),
    )
    .expect("config");
    let node = ProbabilityPairAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("probability-pair").expect("node ID"),
        &input,
        &window,
        &config,
    )
    .expect("node");
    let result = node.execute().expect("result");
    let encoded = node.encode_output(&result).expect("encoded result");
    node.decode_output(&encoded).expect("own result");

    let mut altered: serde_json::Value = serde_json::from_slice(&encoded).expect("result JSON");
    altered["effective_positive_mass"] = serde_json::json!(1.0);
    let altered = serde_json::to_vec(&altered).expect("altered JSON");
    assert!(node.decode_output(&altered).is_err());
}
