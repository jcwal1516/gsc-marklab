use marklab::{
    marks::{
        ContinuousMarkCorrelationAnalysisNode, ContinuousMarkCorrelationConfig,
        ContinuousMarkCorrelationLimits, ContinuousMarkCorrelationResult,
    },
    workflow::{CacheStatus, NodeId},
};

use super::pair_fixtures::nucleus_area_fixture;
use crate::support::{
    durable_node::{assert_reopens, open_and_execute},
    mark_columns::declared_input,
};

fn run_once(
    project_path: &std::path::Path,
    seed: u64,
) -> (CacheStatus, ContinuousMarkCorrelationResult, usize) {
    let ((mut fixture, pattern, table, window), mark_id) =
        nucleus_area_fixture([1.0, 2.0, 3.0, 4.0]);
    let input = declared_input(&fixture, &pattern, &table);
    let config = ContinuousMarkCorrelationConfig::new(
        mark_id,
        vec![0.5, 1.1],
        31,
        seed,
        0.05,
        ContinuousMarkCorrelationLimits::new(16, 16, 64, 64 * 31, 1 << 20).expect("limits"),
    )
    .expect("config");
    let node = ContinuousMarkCorrelationAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("continuous-mark-correlation").expect("node ID"),
        &input,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        project_path,
        &mut fixture.project,
        &node,
        ("marklab.continuous_mark_correlation", 1),
        Some(&fixture.store),
    )
}

#[test]
fn continuous_correlation_reopens_as_a_verified_hit_and_seed_change_misses() {
    assert_reopens(run_once, 20260827, [20260828]);
}
