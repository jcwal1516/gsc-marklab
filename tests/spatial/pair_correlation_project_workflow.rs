use super::fixtures::{unmarked_pattern, window, SQUARE};
use crate::support::durable_node::{assert_reopens, open_and_execute};
use marklab::{
    spatial::{
        ClassicalSpatialLimits, HomogeneousPairCorrelationAnalysisNode,
        HomogeneousPairCorrelationConfig, HomogeneousPairCorrelationResult,
    },
    workflow::{CacheStatus, MarklabProject, NodeId},
};

fn run_once(
    project_path: &std::path::Path,
    seed: u64,
) -> (CacheStatus, HomogeneousPairCorrelationResult, usize) {
    let pattern = unmarked_pattern(
        "durable-pair-correlation",
        &[3.0, 4.0, 7.0],
        &[5.0, 5.0, 5.0],
    );
    let window = window(SQUARE);
    let config = HomogeneousPairCorrelationConfig::new(
        vec![1.0, 2.0],
        0.5,
        19,
        seed,
        0.05,
        ClassicalSpatialLimits::new(16, 16, 100_000, 100_000, 1 << 20).expect("limits"),
    )
    .expect("config");
    let mut project = MarklabProject::new();
    let node = HomogeneousPairCorrelationAnalysisNode::new(
        &mut project,
        NodeId::new("pair-correlation").expect("node ID"),
        &pattern,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        project_path,
        &mut project,
        &node,
        ("marklab.homogeneous_pair_correlation", 1),
        None,
    )
}

#[test]
fn pair_correlation_reopens_as_a_verified_hit_and_seed_change_misses() {
    assert_reopens(run_once, 20260827, [20260828]);
}
