use std::path::Path;

use approx::assert_abs_diff_eq;
use marklab::{
    marks::{CategoricalPairLimits, DeclaredScalarPatternInput},
    spatial::{
        categorical_cross_pair_correlation, isotropic_categorical_cross_pair_correlation,
        translation_categorical_cross_pair_correlation,
        CategoricalCrossPairCorrelationAnalysisNode, CategoricalCrossPairCorrelationConfig,
        CategoricalCrossPairCorrelationResult,
        IsotropicCategoricalCrossPairCorrelationAnalysisNode,
        IsotropicCategoricalCrossPairCorrelationConfig, IsotropicSpatialLimits,
        PairCorrelationKernel, PairCorrelationPointStatus,
        TranslationCategoricalCrossPairCorrelationAnalysisNode,
        TranslationCategoricalCrossPairCorrelationConfig, TranslationSpatialLimits,
    },
    workflow::{NodeId, WorkflowNode},
    ObservationWindow2D, ObservationWindowLimits,
};

use super::pair_fixtures::compartment_fixture;
use crate::support::{
    durable_node::{assert_reopens, open_and_execute, DurableRun},
    mark_columns::{declared_input, framed_window},
};

const PYTHON_ORACLE: &str =
    include_str!("../fixtures/categorical_cross_pair_correlation/python_line_oracle.json");

fn config(seed: u64) -> CategoricalCrossPairCorrelationConfig {
    config_with_bytes(seed, 1 << 20)
}

fn config_with_bytes(
    seed: u64,
    maximum_retained_bytes: usize,
) -> CategoricalCrossPairCorrelationConfig {
    CategoricalCrossPairCorrelationConfig::new(
        vec![1.0],
        0.5,
        "tumor",
        "stroma",
        31,
        seed,
        0.05,
        CategoricalPairLimits::new(16, 16, 64, 64 * 31, maximum_retained_bytes).expect("limits"),
    )
    .expect("configuration")
}

#[test]
fn empty_cross_kernel_is_zero_for_each_edge_correction() {
    let (fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
    let input = DeclaredScalarPatternInput::from_mark_table(
        &fixture.project,
        &pattern,
        &table,
        fixture.slide_id.clone(),
        fixture.frame_id.clone(),
    )
    .unwrap();
    let base = CategoricalCrossPairCorrelationConfig::new(
        vec![0.5],
        0.25,
        "tumor",
        "stroma",
        31,
        7,
        0.05,
        config(7).limits(),
    )
    .unwrap();
    let border = categorical_cross_pair_correlation(&input, &window, &base).unwrap();
    let translation = translation_categorical_cross_pair_correlation(
        &input,
        &window,
        &TranslationCategoricalCrossPairCorrelationConfig::new(
            base.clone(),
            TranslationSpatialLimits::new(16, 16, 64, 64, 2_048, 64, 1, 1 << 20).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let isotropic = isotropic_categorical_cross_pair_correlation(
        &input,
        &window,
        &IsotropicCategoricalCrossPairCorrelationConfig::new(
            base,
            IsotropicSpatialLimits::new(16, 16, 64, 128, 512, 1_024, 1, 1 << 20).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    for (g, eligible, p) in [
        (
            border.curve[0].cross_g,
            border.curve[0].inference_eligible,
            border.inference.p_global,
        ),
        (
            translation.curve[0].cross_g,
            translation.curve[0].inference_eligible,
            translation.inference.p_global,
        ),
        (
            isotropic.curve[0].cross_g,
            isotropic.curve[0].inference_eligible,
            isotropic.inference.p_global,
        ),
    ] {
        assert_eq!(g, Some(0.0));
        assert!(eligible);
        assert_eq!(p, Some(1.0)); // Every labeling has the same zero kernel sum.
    }
}

#[test]
fn border_inference_requires_centers_in_every_labeling() {
    let (fixture, pattern, table, _) = compartment_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    // The two inner cells are exactly 1.5 µm from the boundary. The observed
    // labels have one eligible source, but a shuffle can put both sources outside it.
    let window = ObservationWindow2D::from_geojson_str(
        r#"{"type":"MultiPolygon","coordinates":[[[[-0.5,-2],[3.5,-2],[3.5,2],[-0.5,2],[-0.5,-2]]]]}"#,
        ObservationWindowLimits::default(),
    )
    .unwrap()
    .with_coordinate_frame(fixture.project.coordinate_registry().unwrap(), fixture.frame_id.clone())
    .unwrap();
    let result = categorical_cross_pair_correlation(&input, &window, &config(7)).unwrap();
    let point = &result.curve[0];
    assert_eq!(point.eligible_source_centers, 1);
    assert!(point.cross_g.is_some());
    assert!(!point.inference_eligible);
    assert_eq!(result.inference.eligible_radius_count, 0);
    assert_eq!(result.inference.p_global, None);
}

#[test]
fn directed_epanechnikov_cross_g_matches_the_hand_oracle() {
    let (fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);

    let result = categorical_cross_pair_correlation(&input, &window, &config(20260827))
        .expect("cross-g result");
    let replay = categorical_cross_pair_correlation(&input, &window, &config(20260827))
        .expect("deterministic replay");
    assert_eq!(result, replay);
    assert_eq!(result.kernel, PairCorrelationKernel::Epanechnikov);
    assert_eq!(result.source_level, "tumor");
    assert_eq!(result.target_level, "stroma");
    assert_eq!(result.source_count, 2);
    assert_eq!(result.target_count, 2);
    assert_eq!(
        result.measurement_status,
        marklab::MeasurementStatus::ImportedPrediction
    );
    assert_eq!(result.configuration_digest.len(), 64);

    let point = &result.curve[0];
    assert_eq!(point.status, PairCorrelationPointStatus::Available);
    assert_eq!(point.eligible_source_centers, 2);
    assert_eq!(point.directed_source_target_pairs_in_support, 1);
    assert_abs_diff_eq!(point.kernel_weight_sum, 1.5, epsilon = 1e-12);
    assert_abs_diff_eq!(
        point.cross_g.expect("cross g"),
        28.0 * 1.5 / (2.0 * std::f64::consts::PI * 1.0 * 2.0 * 2.0),
        epsilon = 1e-12
    );
    assert_eq!(point.theoretical_cross_g, 1.0);
    assert_eq!(result.inference.permutations_completed, 31);
}

#[test]
fn direct_python_pair_loop_and_directional_control_agree() {
    let oracle: serde_json::Value = serde_json::from_str(PYTHON_ORACLE).expect("oracle JSON");
    let run = |codes| {
        let (fixture, pattern, table, window) = compartment_fixture(codes);
        let input = declared_input(&fixture, &pattern, &table);
        categorical_cross_pair_correlation(&input, &window, &config(59)).expect("cross-g result")
    };
    let segregated = run([0, 0, 1, 1]);
    let alternating = run([0, 1, 0, 1]);
    let point = &segregated.curve[0];
    assert_eq!(
        point.eligible_source_centers,
        oracle["eligible_source_centers"].as_u64().expect("centers") as usize
    );
    assert_eq!(
        point.directed_source_target_pairs_in_support,
        oracle["directed_source_target_pairs_in_support"]
            .as_u64()
            .expect("pairs") as usize
    );
    assert_abs_diff_eq!(
        point.kernel_weight_sum,
        oracle["kernel_weight_sum"].as_f64().expect("weight"),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        point.cross_g.expect("cross g"),
        oracle["cross_g"].as_f64().expect("oracle cross g"),
        epsilon = 1e-12
    );
    assert!(
        alternating.curve[0].cross_g.expect("alternating cross g")
            > segregated.curve[0].cross_g.expect("segregated cross g")
    );
}

#[test]
fn invalid_support_unknown_levels_and_one_short_memory_fail() {
    let limits = CategoricalPairLimits::new(16, 16, 64, 64 * 31, 1 << 20).expect("limits");
    assert!(CategoricalCrossPairCorrelationConfig::new(
        vec![0.5],
        0.5,
        "tumor",
        "stroma",
        31,
        7,
        0.05,
        limits
    )
    .is_err());
    assert!(CategoricalCrossPairCorrelationConfig::new(
        vec![1.0],
        0.5,
        "tumor",
        "tumor",
        31,
        7,
        0.05,
        limits
    )
    .is_err());

    let (fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let unknown = CategoricalCrossPairCorrelationConfig::new(
        vec![1.0],
        0.5,
        "immune",
        "stroma",
        31,
        7,
        0.05,
        limits,
    )
    .expect("unknown-level config");
    assert!(matches!(
        categorical_cross_pair_correlation(&input, &window, &unknown),
        Err(marklab::spatial::CategoricalCrossPairCorrelationError::MissingLevel(level))
            if level == "immune"
    ));

    let baseline =
        categorical_cross_pair_correlation(&input, &window, &config(7)).expect("baseline result");
    let one_short = config_with_bytes(7, baseline.estimated_storage_bytes - 1);
    assert!(matches!(
        categorical_cross_pair_correlation(&input, &window, &one_short),
        Err(marklab::spatial::CategoricalCrossPairCorrelationError::RetainedByteLimitExceeded {
            required,
            maximum
        }) if required == maximum + 1
    ));
}

fn durable_run(path: &Path, seed: u64) -> DurableRun<CategoricalCrossPairCorrelationResult> {
    let (mut fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let config = config(seed);
    let node = CategoricalCrossPairCorrelationAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("categorical-cross-g").expect("node ID"),
        &input,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut fixture.project,
        &node,
        ("marklab.categorical_cross_pair_correlation", 1),
        Some(&fixture.store),
    )
}

#[test]
fn categorical_cross_g_reopens_as_a_store_verified_hit() {
    assert_reopens(durable_run, 20260827, [20260828]);
}

#[test]
fn translation_corrected_directed_cross_g_matches_the_rectangle_overlap_oracle() {
    let (fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let config = TranslationCategoricalCrossPairCorrelationConfig::new(
        config(20260829),
        TranslationSpatialLimits::new(16, 16, 64, 64, 2_048, 64, 1, 1 << 20)
            .expect("translation limits"),
    )
    .expect("translation cross-g config");

    let result = translation_categorical_cross_pair_correlation(&input, &window, &config)
        .expect("translation cross-g");
    let point = &result.curve[0];
    assert_eq!(
        result.edge_correction,
        marklab::spatial::EdgeCorrection::Translation
    );
    assert_eq!(point.directed_source_target_pairs_in_support, 1);
    assert_eq!(point.overlap_evaluations, 1);
    assert_abs_diff_eq!(
        point.translation_overlap_area_sum_um2,
        24.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        point.translation_weighted_kernel_sum,
        7.0 / 4.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        point.cross_g.expect("cross g"),
        49.0 / (8.0 * std::f64::consts::PI),
        epsilon = 1e-12
    );
}

fn translation_config(seed: u64) -> TranslationCategoricalCrossPairCorrelationConfig {
    TranslationCategoricalCrossPairCorrelationConfig::new(
        config(seed),
        TranslationSpatialLimits::new(16, 16, 64, 64, 2_048, 64, 1, 1 << 20)
            .expect("translation limits"),
    )
    .expect("translation config")
}

#[test]
fn translation_cross_g_reopens_as_a_store_verified_hit() {
    let run_once = |path: &Path, seed| {
        let (mut fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
        let input = declared_input(&fixture, &pattern, &table);
        let config = translation_config(seed);
        let node = TranslationCategoricalCrossPairCorrelationAnalysisNode::new(
            &mut fixture.project,
            NodeId::new("translation-categorical-cross-g").expect("ID"),
            &input,
            &window,
            &config,
        )
        .expect("node");
        open_and_execute(
            path,
            &mut fixture.project,
            &node,
            ("marklab.translation_categorical_cross_g", 1),
            Some(&fixture.store),
        )
    };
    assert_reopens(run_once, 20260829, [20260830]);
}

#[test]
fn isotropic_directed_cross_g_uses_the_source_centered_visible_fraction() {
    let (fixture, pattern, table, _) = compartment_fixture([0, 1, 1, 0]);
    let window = framed_window(
        &fixture,
        r#"{"type":"MultiPolygon","coordinates":[[[[0,-2],[4,-2],[4,2],[0,2],[0,-2]]]]}"#,
    );
    let input = declared_input(&fixture, &pattern, &table);
    let config = IsotropicCategoricalCrossPairCorrelationConfig::new(
        config(20260829),
        IsotropicSpatialLimits::new(16, 16, 64, 128, 512, 1_024, 1, 1 << 20)
            .expect("isotropic limits"),
    )
    .expect("isotropic cross-g config");

    let result = isotropic_categorical_cross_pair_correlation(&input, &window, &config)
        .expect("isotropic cross-g");
    let point = &result.curve[0];
    assert_eq!(
        result.edge_correction,
        marklab::spatial::EdgeCorrection::Isotropic
    );
    assert_eq!(point.directed_source_target_pairs_in_support, 2);
    assert_eq!(point.visible_arc_evaluations, 2);
    assert_abs_diff_eq!(point.visible_arc_fraction_sum, 1.5, epsilon = 1e-12);
    assert_abs_diff_eq!(
        point.inverse_visible_arc_weighted_kernel_sum,
        4.5,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        point.cross_g.expect("cross g"),
        9.0 / std::f64::consts::PI,
        epsilon = 1e-12
    );
}

fn isotropic_config(seed: u64) -> IsotropicCategoricalCrossPairCorrelationConfig {
    IsotropicCategoricalCrossPairCorrelationConfig::new(
        config(seed),
        IsotropicSpatialLimits::new(16, 16, 64, 128, 512, 1_024, 1, 1 << 20)
            .expect("isotropic limits"),
    )
    .expect("isotropic config")
}

#[test]
fn isotropic_cross_g_reopens_as_a_store_verified_hit() {
    let run_once = |path: &Path, seed| {
        let (mut fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
        let input = declared_input(&fixture, &pattern, &table);
        let config = isotropic_config(seed);
        let node = IsotropicCategoricalCrossPairCorrelationAnalysisNode::new(
            &mut fixture.project,
            NodeId::new("isotropic-categorical-cross-g").expect("ID"),
            &input,
            &window,
            &config,
        )
        .expect("node");
        open_and_execute(
            path,
            &mut fixture.project,
            &node,
            ("marklab.isotropic_categorical_cross_g", 1),
            Some(&fixture.store),
        )
    };
    assert_reopens(run_once, 20260829, [20260830]);
}

/// Every edge correction must refuse a stored result whose shared fields do not fit the request.
#[track_caller]
fn assert_altered_results_are_refused<N: WorkflowNode<Output: std::fmt::Debug + PartialEq>>(
    node: &N,
) {
    let output = node.execute().expect("cross-g");
    let encoded = node.encode_output(&output).expect("encoded result");
    assert_eq!(node.decode_output(&encoded).expect("own result"), output);
    let stored: serde_json::Value = serde_json::from_slice(&encoded).expect("result JSON");
    for (field, value) in [
        ("/mark_id", serde_json::json!("mmr_loss")),
        ("/measurement_status", serde_json::json!("measured")),
        ("/coordinate_frame_id", serde_json::json!("other-frame")),
        ("/window/logical_digest", serde_json::json!("0".repeat(64))),
        ("/source_count", serde_json::json!(1)),
        ("/target_count", serde_json::json!(3)),
        ("/curve/0/lower_cross_g", serde_json::Value::Null),
        ("/inference/p_global", serde_json::Value::Null),
        ("/inference/eligible_radius_count", serde_json::json!(0)),
        (
            "/inference/permutation_pair_evaluations",
            serde_json::json!(1),
        ),
    ] {
        let mut altered = stored.clone();
        *altered.pointer_mut(field).expect(field) = value;
        let altered = serde_json::to_vec(&altered).expect("altered JSON");
        assert!(node.decode_output(&altered).is_err(), "{field}");
    }
}

#[test]
fn altered_results_are_refused_for_each_edge_correction() {
    let (mut fixture, pattern, table, window) = compartment_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let id = |id| NodeId::new(id).expect("node ID");
    let border = config(7);
    let node = CategoricalCrossPairCorrelationAnalysisNode::new(
        &mut fixture.project,
        id("border"),
        &input,
        &window,
        &border,
    )
    .expect("border node");
    assert_altered_results_are_refused(&node);
    let translation = translation_config(7);
    let node = TranslationCategoricalCrossPairCorrelationAnalysisNode::new(
        &mut fixture.project,
        id("translation"),
        &input,
        &window,
        &translation,
    )
    .expect("translation node");
    assert_altered_results_are_refused(&node);
    let mut unbounded = node.execute().expect("translation cross-g");
    unbounded.curve[0].upper_cross_g = Some(f64::INFINITY);
    assert!(node.encode_output(&unbounded).is_err());
    let isotropic = isotropic_config(7);
    let node = IsotropicCategoricalCrossPairCorrelationAnalysisNode::new(
        &mut fixture.project,
        id("isotropic"),
        &input,
        &window,
        &isotropic,
    )
    .expect("isotropic node");
    assert_altered_results_are_refused(&node);
    let mut unbounded = node.execute().expect("isotropic cross-g");
    unbounded.curve[0].upper_cross_g = Some(f64::INFINITY);
    assert!(node.encode_output(&unbounded).is_err());
}
