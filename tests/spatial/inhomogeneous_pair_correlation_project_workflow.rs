use super::fixtures::{unmarked_pattern, window, SQUARE};
use crate::support::durable_node::{assert_reopens, open_and_execute};
use marklab::{
    spatial::{
        InhomogeneousPairCorrelationAnalysisNode, InhomogeneousPairCorrelationConfig,
        InhomogeneousPairCorrelationResult, InhomogeneousSpatialConfig, InhomogeneousSpatialLimits,
    },
    workflow::{CacheStatus, MarklabProject, NodeId, WorkflowNode},
};

fn run_once(
    path: &std::path::Path,
    seed: u64,
) -> (CacheStatus, InhomogeneousPairCorrelationResult, usize) {
    let pattern = unmarked_pattern(
        "durable-inhomogeneous-g",
        &[2.0, 3.0, 7.0, 9.0],
        &[2.0, 2.0, 7.0, 7.0],
    );
    let window = window(SQUARE);
    let intensity = InhomogeneousSpatialConfig::new(
        vec![1.0],
        2.0,
        [10, 10],
        19,
        seed,
        0.05,
        1e-12,
        InhomogeneousSpatialLimits::new(16, 16, 1_000, 1_000_000, 1_000_000, 1_000_000, 1 << 20)
            .expect("limits"),
    )
    .expect("intensity config");
    let config =
        InhomogeneousPairCorrelationConfig::new(intensity, 0.5).expect("pair configuration");
    let mut project = MarklabProject::new();
    let node = InhomogeneousPairCorrelationAnalysisNode::new(
        &mut project,
        NodeId::new("inhomogeneous-pair-correlation").expect("node ID"),
        &pattern,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut project,
        &node,
        ("marklab.inhomogeneous_pair_correlation", 1),
        None,
    )
}

#[test]
fn inhomogeneous_g_reopens_as_a_verified_hit_and_seed_change_misses() {
    assert_reopens(run_once, 20260827, [20260828]);
}

#[test]
fn cross_fit_folds_are_recorded_in_the_policy_and_configuration() {
    let pattern = unmarked_pattern("g-folds", &[2.0, 3.0, 7.0, 9.0], &[2.0, 2.0, 7.0, 7.0]);
    let window = window(SQUARE);
    let limits =
        InhomogeneousSpatialLimits::new(16, 16, 1_000, 1_000_000, 1_000_000, 1_000_000, 1 << 20)
            .expect("limits");
    let record = |intensity| {
        let config = InhomogeneousPairCorrelationConfig::new(intensity, 0.5).expect("config");
        let node = InhomogeneousPairCorrelationAnalysisNode::new(
            &mut MarklabProject::new(),
            NodeId::new("inhomogeneous-pair-correlation").expect("node ID"),
            &pattern,
            &window,
            &config,
        )
        .expect("node");
        let policy = String::from_utf8(node.cache_key_material().execution_policy.to_vec());
        (
            policy.expect("policy text"),
            node.input_artifacts()[2].byte_len(),
        )
    };
    let (radii, grid) = (vec![1.0], [10, 10]);
    let (plain_policy, plain_bytes) = record(
        InhomogeneousSpatialConfig::new(radii.clone(), 2.0, grid, 19, 7, 0.05, 1e-12, limits)
            .expect("leave-one-out config"),
    );
    let (folded_policy, folded_bytes) = record(
        InhomogeneousSpatialConfig::new_cross_fitted(
            radii, 2.0, grid, 2, 19, 7, 0.05, 1e-12, limits,
        )
        .expect("cross-fitted config"),
    );
    assert_eq!(
        folded_policy,
        plain_policy.replace(
            "leave-one-out-n-over-n-minus-one",
            "balanced-cell-id-rank-2-fold"
        )
    );
    assert_ne!(folded_policy, plain_policy);
    assert_eq!(
        folded_bytes - plain_bytes,
        r#""cross_fit_folds":2,"#.len() as u64
    );
}
