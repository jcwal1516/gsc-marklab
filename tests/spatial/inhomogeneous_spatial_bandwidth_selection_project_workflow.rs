use super::fixtures::{unmarked_pattern, window, SQUARE};
use crate::support::durable_node::{assert_reopens, open_and_execute};
use marklab::{
    spatial::{
        GaussianBandwidthSelectedSpatialAnalysisNode, GaussianBandwidthSelectionConfig,
        GaussianBandwidthSelectionLimits, InhomogeneousSpatialLimits,
        SelectedInhomogeneousSpatialResult,
    },
    workflow::{CacheStatus, MarklabProject, NodeId},
};

fn run_once(
    path: &std::path::Path,
    candidates: Vec<f64>,
) -> (CacheStatus, SelectedInhomogeneousSpatialResult, usize) {
    let pattern = unmarked_pattern(
        "durable-bandwidth-selection",
        &[2.0, 3.0, 7.0, 9.0],
        &[2.0, 2.0, 7.0, 7.0],
    );
    let window = window(SQUARE);
    let config = GaussianBandwidthSelectionConfig::new(
        vec![1.1],
        candidates,
        [10, 10],
        19,
        20260829,
        0.05,
        1e-12,
        InhomogeneousSpatialLimits::new(16, 8, 1_000, 1_000_000, 1_000_000, 1_000_000, 1 << 20)
            .expect("analysis limits"),
        GaussianBandwidthSelectionLimits::new(8, 1_000_000).expect("selection limits"),
    )
    .expect("config");
    let mut project = MarklabProject::new();
    let node = GaussianBandwidthSelectedSpatialAnalysisNode::new(
        &mut project,
        NodeId::new("gaussian-bandwidth-selected-spatial").expect("node ID"),
        &pattern,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut project,
        &node,
        ("marklab.gaussian_bandwidth_selected_spatial", 1),
        None,
    )
}

#[test]
fn bandwidth_selected_spatial_reopens_as_hit_and_candidate_change_misses() {
    assert_reopens(run_once, vec![1.0, 2.0, 3.0], [vec![1.0, 2.0, 4.0]]);
}
