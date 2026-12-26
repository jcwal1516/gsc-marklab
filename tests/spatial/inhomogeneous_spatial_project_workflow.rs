use super::fixtures::{unmarked_pattern, window, SQUARE};
use crate::support::durable_node::{assert_reopens, open_and_execute};
use marklab::{
    spatial::{
        InhomogeneousSpatialAnalysisNode, InhomogeneousSpatialConfig, InhomogeneousSpatialLimits,
        InhomogeneousSpatialResult,
    },
    workflow::{CacheStatus, MarklabProject, NodeId},
};

fn run_once(path: &std::path::Path, seed: u64) -> (CacheStatus, InhomogeneousSpatialResult, usize) {
    let pattern = unmarked_pattern(
        "durable-inhomogeneous",
        &[2.0, 3.0, 7.0, 9.0],
        &[2.0, 2.0, 7.0, 7.0],
    );
    let window = window(SQUARE);
    let config = InhomogeneousSpatialConfig::new(
        vec![1.1],
        2.0,
        [10, 10],
        19,
        seed,
        0.05,
        1e-12,
        InhomogeneousSpatialLimits::new(16, 16, 1_000, 1_000_000, 1_000_000, 1_000_000, 1 << 20)
            .expect("limits"),
    )
    .expect("config");
    let mut project = MarklabProject::new();
    let node = InhomogeneousSpatialAnalysisNode::new(
        &mut project,
        NodeId::new("inhomogeneous-spatial").expect("node ID"),
        &pattern,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut project,
        &node,
        ("marklab.inhomogeneous_spatial", 1),
        None,
    )
}

#[test]
fn inhomogeneous_spatial_reopens_as_a_verified_hit_and_seed_change_misses() {
    assert_reopens(run_once, 20260827, [20260828]);
}
