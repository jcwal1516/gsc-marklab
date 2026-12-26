use marklab::{
    marks::{
        CategoricalPairAnalysisNode, CategoricalPairConfig, CategoricalPairLimits,
        CategoricalPairResult,
    },
    workflow::{CacheStatus, NodeId, WorkflowNode},
};

use super::pair_fixtures::compartment_fixture;
use crate::support::{
    durable_node::{assert_reopens, open_and_execute},
    mark_columns::declared_input,
};

fn run_once(
    project_path: &std::path::Path,
    seed: u64,
) -> (CacheStatus, CategoricalPairResult, usize) {
    let (mut fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let config = CategoricalPairConfig::new(
        vec![0.5, 1.1],
        "tumor",
        "stroma",
        31,
        seed,
        0.05,
        CategoricalPairLimits::new(16, 16, 64, 64 * 31, 1 << 20).expect("limits"),
    )
    .expect("config");
    let node = CategoricalPairAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("categorical-pair").expect("node ID"),
        &input,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        project_path,
        &mut fixture.project,
        &node,
        ("marklab.categorical_pair", 2),
        Some(&fixture.store),
    )
}

#[test]
fn categorical_pair_reopens_as_a_verified_hit_and_seed_change_misses() {
    assert_reopens(run_once, 20260827, [20260828]);
}

#[test]
fn connection_envelopes_outside_the_unit_interval_are_refused() {
    let (mut fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let config = CategoricalPairConfig::new(
        vec![1.1],
        "tumor",
        "stroma",
        31,
        7,
        0.05,
        CategoricalPairLimits::new(16, 16, 64, 64 * 31, 1 << 20).expect("limits"),
    )
    .expect("config");
    let node = CategoricalPairAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("categorical-pair").expect("node ID"),
        &input,
        &window,
        &config,
    )
    .expect("node");
    let result = node.execute().expect("result");
    let encoded = node.encode_output(&result).expect("encoded result");
    node.decode_output(&encoded).expect("own result");
    let stored: serde_json::Value = serde_json::from_slice(&encoded).expect("result JSON");
    for (field, value) in [("lower_connection", -0.5), ("upper_connection", 1.5)] {
        let mut altered = stored.clone();
        assert!(altered["curve"][0][field].is_number());
        altered["curve"][0][field] = serde_json::json!(value);
        let altered = serde_json::to_vec(&altered).expect("altered JSON");
        assert!(node.decode_output(&altered).is_err(), "{field}");
    }
}
