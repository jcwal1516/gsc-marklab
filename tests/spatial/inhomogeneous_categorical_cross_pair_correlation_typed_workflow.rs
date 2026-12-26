use std::path::Path;

use approx::assert_abs_diff_eq;
use marklab::{
    marks::{DeclaredScalarPatternInput, MarkTable},
    spatial::{
        inhomogeneous_categorical_cross_pair_correlation,
        InhomogeneousCategoricalCrossPairCorrelationAnalysisNode,
        InhomogeneousCategoricalCrossPairCorrelationConfig,
        InhomogeneousCategoricalCrossPairCorrelationResult, InhomogeneousSpatialConfig,
        InhomogeneousSpatialLimits, IsotropicSpatialLimits, PairCorrelationPointStatus,
        TranslationSpatialLimits,
    },
    workflow::{NodeId, WorkflowNode},
    MeasurementStatus, ObservationWindow2D,
};

use crate::support::declared_scalar as support;
use crate::support::{
    durable_node::{assert_reopens, open_and_execute, DurableRun},
    mark_columns::{
        compartment_column, declared_input, framed_window, mark_table, mmr_loss_column,
    },
};
use support::*;

fn input_fixture(codes: [u32; 4]) -> (Fixture, marklab::Pattern, MarkTable, ObservationWindow2D) {
    let mut fixture = fixture();
    let mut pattern = marklab::Pattern::from_arrays(
        vec![9.0, 10.0, 14.0, 15.0],
        vec![10.0, 10.0, 10.0, 10.0],
        vec![0; 4],
        fixture.pattern.meta.clone(),
    )
    .expect("pattern");
    pattern.categorical_strata.insert(
        "histologic_compartment".into(),
        Vec::from(codes).into_boxed_slice(),
    );
    fixture.pattern.mark = pattern.mark.clone();
    let columns = vec![
        mmr_loss_column(&mut fixture, b"inhomogeneous-cross-g-binary-provenance"),
        compartment_column(
            &mut fixture,
            b"inhomogeneous-cross-g-category-provenance",
            MeasurementStatus::ImportedPrediction,
            &["tumor", "stroma"],
            &pattern.categorical_strata["histologic_compartment"],
        ),
    ];
    let table = mark_table(&fixture, columns);
    let window = framed_window(
        &fixture,
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[20,0],[20,20],[0,20],[0,0]]]]}"#,
    );
    (fixture, pattern, table, window)
}

fn config(seed: u64) -> InhomogeneousCategoricalCrossPairCorrelationConfig {
    config_with_bytes(seed, 1 << 20)
}

fn config_with_bytes(
    seed: u64,
    maximum_retained_bytes: usize,
) -> InhomogeneousCategoricalCrossPairCorrelationConfig {
    let intensity = InhomogeneousSpatialConfig::new(
        vec![5.0],
        2.0,
        [20, 20],
        19,
        seed,
        0.05,
        1e-12,
        InhomogeneousSpatialLimits::new(
            16,
            16,
            10_000,
            2_000_000,
            1_000_000,
            1_000_000,
            maximum_retained_bytes,
        )
        .expect("limits"),
    )
    .expect("intensity configuration");
    InhomogeneousCategoricalCrossPairCorrelationConfig::new(intensity, 1.0, "tumor", "stroma")
        .expect("cross-g configuration")
}

fn gaussian_intensity_at_event(event: (f64, f64), other: (f64, f64), bandwidth: f64) -> f64 {
    let mut boundary_mass = 0.0;
    let cell_area = 1.0;
    for y in 0..20 {
        for x in 0..20 {
            let probe = (x as f64 + 0.5, y as f64 + 0.5);
            let dx = event.0 - probe.0;
            let dy = event.1 - probe.1;
            boundary_mass += (-(dx * dx + dy * dy) / (2.0 * bandwidth * bandwidth)).exp()
                / (2.0 * std::f64::consts::PI * bandwidth * bandwidth)
                * cell_area;
        }
    }
    let dx = event.0 - other.0;
    let dy = event.1 - other.1;
    let leave_one_out = (-(dx * dx + dy * dy) / (2.0 * bandwidth * bandwidth)).exp()
        / (2.0 * std::f64::consts::PI * bandwidth * bandwidth);
    2.0 * leave_one_out / boundary_mass
}

#[test]
fn empty_cross_kernel_is_zero_for_each_edge_correction() {
    let (fixture, pattern, table, window) = input_fixture([0, 0, 1, 1]);
    let input = DeclaredScalarPatternInput::from_mark_table(
        &fixture.project,
        &pattern,
        &table,
        fixture.slide_id.clone(),
        fixture.frame_id.clone(),
    )
    .unwrap();
    let intensity = InhomogeneousSpatialConfig::new(
        vec![0.5],
        2.0,
        [20, 20],
        19,
        7,
        0.05,
        1e-12,
        config(7).intensity_config().limits(),
    )
    .unwrap();
    let base =
        InhomogeneousCategoricalCrossPairCorrelationConfig::new(intensity, 0.25, "tumor", "stroma")
            .unwrap();
    let translation = base
        .clone()
        .with_translation_correction(
            TranslationSpatialLimits::new(
                16,
                16,
                1_000_000,
                1_000_000,
                100_000_000,
                10_000,
                1,
                1 << 20,
            )
            .unwrap(),
        )
        .unwrap();
    let isotropic = base
        .clone()
        .with_isotropic_correction(
            IsotropicSpatialLimits::new(
                16,
                16,
                1_000_000,
                1_000_000,
                100_000_000,
                100_000_000,
                1,
                1 << 20,
            )
            .unwrap(),
        )
        .unwrap();
    for config in [base, translation, isotropic] {
        let result =
            inhomogeneous_categorical_cross_pair_correlation(&input, &window, &config).unwrap();
        assert_eq!(result.curve[0].cross_g, Some(0.0));
        assert!(result.curve[0].inference_eligible);
        assert!(result.inference.p_global.is_some());
    }
}

#[test]
fn type_specific_leave_one_out_intensities_flow_into_directed_cross_g() {
    let (fixture, pattern, table, window) = input_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);

    let result =
        inhomogeneous_categorical_cross_pair_correlation(&input, &window, &config(20260829))
            .expect("inhomogeneous categorical cross-g");
    let replay =
        inhomogeneous_categorical_cross_pair_correlation(&input, &window, &config(20260829))
            .expect("deterministic replay");
    assert_eq!(result, replay);
    assert_eq!(result.source_level, "tumor");
    assert_eq!(result.target_level, "stroma");
    assert_eq!(result.source_count, 2);
    assert_eq!(result.target_count, 2);
    assert_eq!(result.source_intensity.point_values.len(), 2);
    assert_eq!(result.target_intensity.point_values.len(), 2);

    let source_intensities = [
        gaussian_intensity_at_event((9.0, 10.0), (10.0, 10.0), 2.0),
        gaussian_intensity_at_event((10.0, 10.0), (9.0, 10.0), 2.0),
    ];
    let target_intensities = [
        gaussian_intensity_at_event((14.0, 10.0), (15.0, 10.0), 2.0),
        gaussian_intensity_at_event((15.0, 10.0), (14.0, 10.0), 2.0),
    ];
    let expected_kernel_sum = 0.75 / (source_intensities[0] * target_intensities[0])
        + 0.75 / (source_intensities[1] * target_intensities[1]);
    let expected_center_sum = 1.0 / source_intensities[0] + 1.0 / source_intensities[1];
    let expected_cross_g =
        expected_kernel_sum / (2.0 * std::f64::consts::PI * 5.0 * expected_center_sum);
    let point = &result.curve[0];
    assert_eq!(point.status, PairCorrelationPointStatus::Available);
    assert_eq!(point.eligible_source_centers, 2);
    assert_eq!(point.directed_source_target_pairs_in_support, 2);
    assert_abs_diff_eq!(
        point.inverse_intensity_kernel_sum,
        expected_kernel_sum,
        epsilon = 1e-9
    );
    assert_abs_diff_eq!(
        point.eligible_source_inverse_intensity_sum,
        expected_center_sum,
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(
        point.cross_g.expect("cross-g value"),
        expected_cross_g,
        epsilon = 1e-12
    );
    assert_eq!(
        result.inference.null_model,
        marklab::spatial::InhomogeneousNullModel::IndependentFixedGriddedTypeSpecificInhomogeneousBinomial
    );
    assert_eq!(result.inference.simulations_completed, 19);
}

#[test]
fn translation_and_isotropic_corrections_match_independent_inhomogeneous_oracles() {
    let (fixture, pattern, table, window) = input_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let source = [
        gaussian_intensity_at_event((9.0, 10.0), (10.0, 10.0), 2.0),
        gaussian_intensity_at_event((10.0, 10.0), (9.0, 10.0), 2.0),
    ];
    let target = [
        gaussian_intensity_at_event((14.0, 10.0), (15.0, 10.0), 2.0),
        gaussian_intensity_at_event((15.0, 10.0), (14.0, 10.0), 2.0),
    ];
    let inverse_intensity_kernel = 0.75 / (source[0] * target[0]) + 0.75 / (source[1] * target[1]);
    let bytes = 1 << 20;
    let translation = config_with_bytes(20260901, bytes)
        .with_translation_correction(
            TranslationSpatialLimits::new(
                16,
                16,
                1_000_000,
                1_000_000,
                100_000_000,
                10_000,
                1,
                bytes,
            )
            .expect("translation limits"),
        )
        .expect("translation configuration");
    let translated =
        inhomogeneous_categorical_cross_pair_correlation(&input, &window, &translation)
            .expect("translation result");
    assert_abs_diff_eq!(
        translated.curve[0].cross_g.expect("translation g"),
        inverse_intensity_kernel / 300.0 / (2.0 * std::f64::consts::PI * 5.0),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        translated.curve[0].edge_measure_sum.expect("overlap sum"),
        600.0,
        epsilon = 1e-12
    );
    assert_eq!(
        translated
            .edge_work
            .as_ref()
            .expect("translation work")
            .correction,
        marklab::spatial::EdgeCorrection::Translation
    );

    let isotropic = config_with_bytes(20260901, bytes)
        .with_isotropic_correction(
            IsotropicSpatialLimits::new(
                16,
                16,
                1_000_000,
                1_000_000,
                100_000_000,
                100_000_000,
                1,
                bytes,
            )
            .expect("isotropic limits"),
        )
        .expect("isotropic configuration");
    let isotropic_result =
        inhomogeneous_categorical_cross_pair_correlation(&input, &window, &isotropic)
            .expect("isotropic result");
    assert_abs_diff_eq!(
        isotropic_result.curve[0].cross_g.expect("isotropic g"),
        inverse_intensity_kernel / 400.0 / (2.0 * std::f64::consts::PI * 5.0),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        isotropic_result.curve[0]
            .edge_measure_sum
            .expect("fraction sum"),
        2.0,
        epsilon = 1e-12
    );
    assert_eq!(
        isotropic_result
            .edge_work
            .as_ref()
            .expect("isotropic work")
            .correction,
        marklab::spatial::EdgeCorrection::Isotropic
    );
}

#[test]
fn sparse_type_and_one_short_retained_memory_fail_before_output() {
    let (fixture, pattern, table, window) = input_fixture([0, 0, 0, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    assert!(matches!(
        inhomogeneous_categorical_cross_pair_correlation(&input, &window, &config(7)),
        Err(marklab::spatial::InhomogeneousCategoricalCrossPairCorrelationError::SparseLevel {
            level,
            count: 1
        }) if level == "stroma"
    ));

    let (fixture, pattern, table, window) = input_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let baseline = inhomogeneous_categorical_cross_pair_correlation(&input, &window, &config(7))
        .expect("baseline");
    assert!(matches!(
        inhomogeneous_categorical_cross_pair_correlation(
            &input,
            &window,
            &config_with_bytes(7, baseline.estimated_storage_bytes - 1)
        ),
        Err(marklab::spatial::InhomogeneousCategoricalCrossPairCorrelationError::RetainedByteLimitExceeded {
            required,
            maximum
        }) if required == maximum + 1
    ));
}

fn durable_run(
    path: &Path,
    seed: u64,
) -> DurableRun<InhomogeneousCategoricalCrossPairCorrelationResult> {
    let (mut fixture, pattern, table, window) = input_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let config = config(seed);
    let node = InhomogeneousCategoricalCrossPairCorrelationAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("inhomogeneous-categorical-cross-g").expect("node ID"),
        &input,
        &window,
        &config,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut fixture.project,
        &node,
        (
            "marklab.inhomogeneous_categorical_cross_pair_correlation",
            1,
        ),
        Some(&fixture.store),
    )
}

#[test]
fn durable_node_reopens_as_a_verified_hit_and_seed_invalidates() {
    assert_reopens(durable_run, 20260829, [20260830]);
}

#[test]
fn non_finite_curve_sums_are_refused() {
    let (mut fixture, pattern, table, window) = input_fixture([0, 0, 1, 1]);
    let input = declared_input(&fixture, &pattern, &table);
    let config = config(20260829);
    let node = InhomogeneousCategoricalCrossPairCorrelationAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("inhomogeneous-categorical-cross-g").expect("node ID"),
        &input,
        &window,
        &config,
    )
    .expect("node");
    let result = node.execute().expect("cross-g");
    assert_eq!(
        result.curve[0].status,
        PairCorrelationPointStatus::Available
    );
    node.encode_output(&result).expect("finite result");

    let mut kernel = result.clone();
    kernel.curve[0].inverse_intensity_kernel_sum = f64::INFINITY;
    assert!(node.encode_output(&kernel).is_err());
    let mut centers = result;
    centers.curve[0].eligible_source_inverse_intensity_sum = f64::INFINITY;
    assert!(node.encode_output(&centers).is_err());
}
