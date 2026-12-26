use marklab::{
    marks::{
        MarkWeightedKAnalysisNode, MarkWeightedKConfig, MarkWeightedKLimits, MarkWeightedKResult,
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
) -> (CacheStatus, MarkWeightedKResult, usize) {
    let ((mut fixture, pattern, table, window), mark_id) =
        nucleus_area_fixture([1.0, 2.0, 3.0, 4.0]);
    let input = declared_input(&fixture, &pattern, &table);
    let config = MarkWeightedKConfig::new(
        mark_id,
        vec![0.5, 1.1],
        31,
        seed,
        0.05,
        MarkWeightedKLimits::new(16, 16, 64, 64 * 31, 1 << 20).expect("limits"),
    )
    .expect("config");
    let node = MarkWeightedKAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("mark-weighted-k").expect("node ID"),
        &input,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        project_path,
        &mut fixture.project,
        &node,
        ("marklab.mark_weighted_k", 1),
        Some(&fixture.store),
    )
}

#[test]
fn weighted_k_reopens_as_a_verified_hit_and_seed_change_misses() {
    assert_reopens(run_once, 20260827, [20260828]);
}
