use super::fixtures::{framed_window, unmarked_pattern};
use crate::support::durable_node::{assert_reopens, open_and_execute};
use marklab::{
    compartments::{BinaryCompartmentPartition2D, CompartmentPartitionLimits},
    spatial::{
        PiecewiseCompartmentPairCorrelationAnalysisNode, PiecewiseCompartmentPairCorrelationConfig,
        PiecewiseCompartmentPairCorrelationResult, PiecewiseCompartmentSpatialAnalysisNode,
        PiecewiseCompartmentSpatialConfig, PiecewiseCompartmentSpatialLimits,
        PiecewiseCompartmentSpatialResult,
    },
    workflow::{CacheStatus, MarklabProject, NodeId},
    CoordinateFrame, CoordinateFrameId, CoordinateRegistry, CoordinateSpace, CoordinateUnit,
    Pattern, SpatialAxis,
};

fn fixture(swap_roles: bool) -> (Pattern, BinaryCompartmentPartition2D) {
    let frame = CoordinateFrameId::new("piecewise-compartment-project-xy").expect("frame ID");
    let registry = CoordinateRegistry::new(
        vec![CoordinateFrame::new(
            frame.clone(),
            vec![SpatialAxis::X, SpatialAxis::Y],
            CoordinateUnit::Micrometer,
            CoordinateSpace::Physical,
        )
        .expect("frame")],
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("registry");
    let observation = framed_window(
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[10,0],[10,10],[5,10],[0,10],[0,0]]]]}"#,
        &registry,
        &frame,
    );
    let stroma = framed_window(
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[5,10],[0,10],[0,0]]]]}"#,
        &registry,
        &frame,
    );
    let tumor = framed_window(
        r#"{"type":"MultiPolygon","coordinates":[[[[5,0],[10,0],[10,10],[5,10],[5,0]]]]}"#,
        &registry,
        &frame,
    );
    let (negative_id, negative, positive_id, positive) = if swap_roles {
        ("tumor", tumor, "stroma", stroma)
    } else {
        ("stroma", stroma, "tumor", tumor)
    };
    let partition = BinaryCompartmentPartition2D::new(
        observation,
        negative_id,
        negative,
        positive_id,
        positive,
        CompartmentPartitionLimits::new(64).expect("partition limits"),
    )
    .expect("partition");
    let pattern = unmarked_pattern(
        "durable-piecewise-compartment",
        &[2.0, 4.0, 6.0, 8.0, 9.0],
        &[5.0; 5],
    );
    (pattern, partition)
}

fn run_once(
    path: &std::path::Path,
    (seed, swap_roles): (u64, bool),
) -> (CacheStatus, PiecewiseCompartmentSpatialResult, usize) {
    let (pattern, partition) = fixture(swap_roles);
    let config = PiecewiseCompartmentSpatialConfig::new(
        vec![1.1, 2.1],
        19,
        seed,
        0.05,
        PiecewiseCompartmentSpatialLimits::new(16, 8, 16, 1_000_000, 1_000_000, 1 << 20)
            .expect("limits"),
    )
    .expect("config");
    let mut project = MarklabProject::new();
    let node = PiecewiseCompartmentSpatialAnalysisNode::new(
        &mut project,
        NodeId::new("piecewise-compartment-spatial").expect("node ID"),
        &pattern,
        &partition,
        &config,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut project,
        &node,
        ("marklab.piecewise_compartment_spatial", 1),
        None,
    )
}

fn run_g_once(
    path: &std::path::Path,
    pair_bandwidth_um: f64,
) -> (
    CacheStatus,
    PiecewiseCompartmentPairCorrelationResult,
    usize,
) {
    let (pattern, partition) = fixture(false);
    let base = PiecewiseCompartmentSpatialConfig::new(
        vec![2.0],
        19,
        20260829,
        0.05,
        PiecewiseCompartmentSpatialLimits::new(16, 8, 16, 1_000_000, 1_000_000, 1 << 20)
            .expect("limits"),
    )
    .expect("base config");
    let config =
        PiecewiseCompartmentPairCorrelationConfig::new(base, pair_bandwidth_um).expect("g config");
    let mut project = MarklabProject::new();
    let node = PiecewiseCompartmentPairCorrelationAnalysisNode::new(
        &mut project,
        NodeId::new("piecewise-compartment-pair-correlation").expect("node ID"),
        &pattern,
        &partition,
        &config,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut project,
        &node,
        ("marklab.piecewise_compartment_pair_correlation", 1),
        None,
    )
}

#[test]
fn piecewise_compartment_spatial_reopens_as_a_verified_hit_and_seed_change_misses() {
    let outputs = assert_reopens(
        run_once,
        (20260829, false),
        [(20260830, false), (20260829, true)],
    );
    assert_eq!(outputs[2].intensity.negative.compartment_id, "tumor");
}

#[test]
fn piecewise_compartment_g_reopens_as_a_verified_hit_and_bandwidth_change_misses() {
    assert_reopens(run_g_once, 0.5, [0.4]);
}
