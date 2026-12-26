use approx::assert_abs_diff_eq;
use marklab::{
    autocorrelation::{
        global_geary_permutation, global_moran_permutation, scalar_semivariogram,
        scalar_semivariogram_permutation, GlobalGearyAlternative, GlobalGearyDesign,
        GlobalGearyLimits, GlobalMoranAlternative, GlobalMoranDesign, GlobalMoranError,
        GlobalMoranLimits, GlobalMoranWeightPolicy, ScalarVariogramAnalysisNode,
        ScalarVariogramBin, ScalarVariogramInferenceDesign, ScalarVariogramInferenceLimits,
        ScalarVariogramLimits,
    },
    marks::{
        HistologicCompartmentMarkDeclaration, MissingnessPolicy, ScalarMarkColumn, ScalarMarkId,
        ScalarMarkModality, ScalarMarkUnit,
    },
    workflow::{CacheStatus, NodeId},
    MeasurementStatus, ObservationWindow2D, ObservationWindowError, ObservationWindowLimits,
};
use marklab_cohort::{InferenceAlternative, InferenceDesign};

use crate::support::declared_scalar as support;
use crate::support::{
    durable_node,
    mark_columns::{
        compartment_column, declared_input, framed_window, mark_table, mmr_loss_column,
        nucleus_area_column, publish_mark,
    },
};
use support::*;

#[test]
fn observation_window_rejects_noncanonical_physical_frame_axes() {
    let fixture = fixture_with_frame(Some(FrameProfile::PhysicalYxMicrometer));
    let window = ObservationWindow2D::from_geojson_str(
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[1,0],[1,1],[0,1],[0,0]]]]}"#,
        ObservationWindowLimits::default(),
    )
    .expect("window");
    assert_eq!(
        window.with_coordinate_frame(
            fixture.project.coordinate_registry().expect("registry"),
            fixture.frame_id.clone(),
        ),
        Err(ObservationWindowError::InvalidCoordinateFrame {
            frame: fixture.frame_id,
        })
    );
}

#[test]
fn typed_frame_mark_and_compartment_design_drive_global_moran_inference() {
    let mut fixture = fixture();
    let areas = [1.0, 2.0, 8.0, 9.0];
    let codes = [0_u32, 0, 1, 1];
    fixture.pattern.nucleus_area_um2 = Some(Box::new(areas));
    fixture
        .pattern
        .categorical_strata
        .insert("histologic_compartment".into(), Box::new(codes));
    let levels = ["tumor", "stroma"];
    let provenance = publish_mark(
        &mut fixture,
        b"moran-compartment-declaration",
        histologic_compartment_metadata(MeasurementStatus::Measured, &levels),
    );
    let compartment = HistologicCompartmentMarkDeclaration::new(
        levels.map(String::from).to_vec(),
        MeasurementStatus::Measured,
        provenance,
    )
    .expect("compartment declaration");
    assert!(matches!(
        ScalarMarkColumn::histologic_compartment(
            compartment.clone(),
            ScalarMarkModality::Histology,
            ScalarMarkUnit::Categorical,
            MissingnessPolicy::NotPermitted,
            vec![0_u32, 0, 1, 2],
        ),
        Err(
            marklab::marks::DeclaredScalarInputError::InvalidCategoricalValue {
                row: 3,
                code: 2,
                level_count: 2,
            }
        )
    ));

    assert!(matches!(
        ScalarMarkColumn::histologic_compartment(
            compartment.clone(),
            ScalarMarkModality::Morphology,
            ScalarMarkUnit::Categorical,
            MissingnessPolicy::NotPermitted,
            vec![0_u32, 0, 1, 1],
        ),
        Err(marklab::marks::DeclaredScalarInputError::UnitMismatch)
    ));
    let columns = vec![
        mmr_loss_column(&mut fixture, b"moran-binary-provenance"),
        nucleus_area_column(&mut fixture, b"moran-area-provenance", &areas),
        compartment_column(
            &mut fixture,
            b"moran-compartment-provenance",
            MeasurementStatus::Measured,
            &levels,
            &codes,
        ),
    ];
    let table = mark_table(&fixture, columns);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let window = framed_window(
        &fixture,
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[4,-1],[4,1],[-1,1],[-1,-1]]]]}"#,
    );
    let result = global_moran_permutation(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        1.1,
        GlobalMoranWeightPolicy::BinarySymmetric,
        &GlobalMoranDesign::histologic_compartment_random_labeling(
            31,
            20260826,
            GlobalMoranAlternative::Greater,
        )
        .expect("design"),
        GlobalMoranLimits::new(4, 6, 6 * 31).expect("limits"),
    )
    .expect("global Moran workflow");

    assert_abs_diff_eq!(result.statistic, 0.4, epsilon = 1e-12);
    assert_abs_diff_eq!(result.null_expectation, 47.0 / 150.0, epsilon = 1e-12);
    assert_eq!(result.directed_edge_count, 6);
    assert_eq!(result.stratum_count, 2);
    assert_eq!(
        result
            .conditioning_mark_id
            .as_ref()
            .expect("conditioning mark")
            .as_str(),
        "histologic_compartment"
    );
    assert_eq!(
        result.conditioning_measurement_status,
        Some(MeasurementStatus::Measured)
    );
    assert_eq!(result.permutations_requested, 31);
    assert_eq!(result.coordinate_frame_id, fixture.frame_id);
    assert_eq!(result.mark_id.as_str(), "nucleus_area_um2");
    assert_eq!(result.measurement_status, MeasurementStatus::Measured);
    assert!(result.p_value > 0.0 && result.p_value <= 1.0);

    let replay = global_moran_permutation(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        1.1,
        GlobalMoranWeightPolicy::BinarySymmetric,
        &GlobalMoranDesign::histologic_compartment_random_labeling(
            31,
            20260826,
            GlobalMoranAlternative::Greater,
        )
        .expect("design"),
        GlobalMoranLimits::new(4, 6, 6 * 31).expect("limits"),
    )
    .expect("deterministic replay");
    assert_eq!(result, replay);

    let row_standardized = global_moran_permutation(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        1.1,
        GlobalMoranWeightPolicy::RowStandardized,
        &GlobalMoranDesign::histologic_compartment_random_labeling(
            31,
            20260826,
            GlobalMoranAlternative::Greater,
        )
        .expect("design"),
        GlobalMoranLimits::new(4, 6, 6 * 31).expect("limits"),
    )
    .expect("row-standardized workflow");
    assert_abs_diff_eq!(row_standardized.statistic, 0.54, epsilon = 1e-12);

    let geary = global_geary_permutation(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        1.1,
        GlobalMoranWeightPolicy::BinarySymmetric,
        &GlobalGearyDesign::histologic_compartment_random_labeling(
            31,
            20260826,
            GlobalGearyAlternative::Less,
        )
        .expect("Geary design"),
        GlobalGearyLimits::new(4, 6, 6 * 31).expect("Geary limits"),
    )
    .expect("global Geary workflow");
    assert_abs_diff_eq!(geary.statistic, 0.38, epsilon = 1e-12);
    assert_abs_diff_eq!(geary.null_expectation, 0.515, epsilon = 1e-12);
    assert_eq!(geary.weights_digest, result.weights_digest);
    assert_eq!(geary.stratum_count, 2);
    assert_eq!(geary.permutations_requested, 31);
    assert!(geary.p_value > 0.0 && geary.p_value <= 1.0);

    let two_sided_moran = global_moran_permutation(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        1.1,
        GlobalMoranWeightPolicy::BinarySymmetric,
        &GlobalMoranDesign::histologic_compartment_random_labeling(
            31,
            20260826,
            GlobalMoranAlternative::TwoSided,
        )
        .expect("two-sided Moran design"),
        GlobalMoranLimits::new(4, 6, 6 * 31).expect("Moran limits"),
    )
    .expect("two-sided Moran workflow");
    let two_sided_geary = global_geary_permutation(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        1.1,
        GlobalMoranWeightPolicy::BinarySymmetric,
        &GlobalGearyDesign::histologic_compartment_random_labeling(
            31,
            20260826,
            GlobalGearyAlternative::TwoSided,
        )
        .expect("two-sided Geary design"),
        GlobalGearyLimits::new(4, 6, 6 * 31).expect("Geary limits"),
    )
    .expect("two-sided Geary workflow");
    let schedule = InferenceDesign::stratified_random_labeling(
        &[0_u32, 0, 1, 1],
        31,
        20260826,
        InferenceAlternative::TwoSided,
    )
    .expect("independent permutation schedule");
    let values = [1.0_f64, 2.0, 8.0, 9.0];
    let edges = [(0_usize, 1_usize), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)];
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let denominator = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>();
    let statistics = |indices: &[usize]| {
        let moran_numerator = edges
            .iter()
            .map(|(left, right)| (values[indices[*left]] - mean) * (values[indices[*right]] - mean))
            .sum::<f64>();
        let geary_numerator = edges
            .iter()
            .map(|(left, right)| (values[indices[*left]] - values[indices[*right]]).powi(2))
            .sum::<f64>();
        (
            values.len() as f64 * moran_numerator / (edges.len() as f64 * denominator),
            (values.len() as f64 - 1.0) * geary_numerator
                / (2.0 * edges.len() as f64 * denominator),
        )
    };
    let mut moran_extreme = 0_usize;
    let mut geary_extreme = 0_usize;
    for replicate in 0..31 {
        let indices = schedule
            .permuted_indices(replicate)
            .expect("scheduled permutation");
        let (moran, geary) = statistics(&indices);
        moran_extreme += usize::from(
            (moran - 47.0 / 150.0).abs() >= (two_sided_moran.statistic - 47.0 / 150.0).abs(),
        );
        geary_extreme +=
            usize::from((geary - 0.515).abs() >= (two_sided_geary.statistic - 0.515).abs());
    }
    assert_abs_diff_eq!(
        two_sided_moran.p_value,
        (moran_extreme + 1) as f64 / 32.0,
        epsilon = 1.0e-12
    );
    assert_abs_diff_eq!(
        two_sided_geary.p_value,
        (geary_extreme + 1) as f64 / 32.0,
        epsilon = 1.0e-12
    );

    let geary_row_standardized = global_geary_permutation(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        1.1,
        GlobalMoranWeightPolicy::RowStandardized,
        &GlobalGearyDesign::histologic_compartment_random_labeling(
            31,
            20260826,
            GlobalGearyAlternative::Less,
        )
        .expect("Geary design"),
        GlobalGearyLimits::new(4, 6, 6 * 31).expect("Geary limits"),
    )
    .expect("row-standardized Geary workflow");
    assert_abs_diff_eq!(geary_row_standardized.statistic, 0.2925, epsilon = 1e-12);

    let lag_bins = [
        ScalarVariogramBin::new(0.0, 1.5).expect("first lag bin"),
        ScalarVariogramBin::new(1.5, 2.5).expect("second lag bin"),
        ScalarVariogramBin::new(2.5, 3.5).expect("third lag bin"),
    ];
    let variogram = scalar_semivariogram(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        &lag_bins,
        ScalarVariogramLimits::new(4, 6).expect("variogram limits"),
    )
    .expect("scalar semivariogram");
    assert_eq!(variogram.pair_visits, 6);
    assert_eq!(
        variogram
            .curve
            .iter()
            .map(|row| row.pair_count)
            .collect::<Vec<_>>(),
        vec![3, 2, 1]
    );
    assert_abs_diff_eq!(
        variogram.curve[0].semivariance.expect("first bin"),
        19.0 / 3.0,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        variogram.curve[1].semivariance.expect("second bin"),
        24.5,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        variogram.curve[2].semivariance.expect("third bin"),
        32.0,
        epsilon = 1e-12
    );
    assert!(matches!(
        scalar_semivariogram(
            &input,
            &window,
            &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
            &lag_bins,
            ScalarVariogramLimits::new(4, 5).expect("bounded variogram limits"),
        ),
        Err(
            marklab::autocorrelation::ScalarVariogramError::PairVisitLimitExceeded {
                observed: 6,
                maximum: 5,
            }
        )
    ));

    let variogram_inference = scalar_semivariogram_permutation(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        &lag_bins,
        &ScalarVariogramInferenceDesign::histologic_compartment_random_labeling(31, 20260826, 0.25)
            .expect("variogram inference design"),
        ScalarVariogramInferenceLimits::new(4, 6, 6 * 31).expect("inference limits"),
    )
    .expect("scalar semivariogram inference");
    assert_eq!(variogram_inference.observed, variogram);
    assert_eq!(variogram_inference.permutations_requested, 31);
    assert_eq!(variogram_inference.eligible_bin_count, 3);
    assert_eq!(
        variogram_inference
            .conditioning_mark_id
            .as_ref()
            .expect("variogram conditioning mark")
            .as_str(),
        "histologic_compartment"
    );
    assert_eq!(
        variogram_inference.conditioning_measurement_status,
        Some(MeasurementStatus::Measured)
    );
    assert!(variogram_inference.p_global > 0.0 && variogram_inference.p_global <= 1.0);
    assert!(variogram_inference.curve.iter().all(|row| {
        row.lower_global_envelope.is_some_and(f64::is_finite)
            && row.upper_global_envelope.is_some_and(f64::is_finite)
    }));
    let variogram_replay = scalar_semivariogram_permutation(
        &input,
        &window,
        &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
        &lag_bins,
        &ScalarVariogramInferenceDesign::histologic_compartment_random_labeling(31, 20260826, 0.25)
            .expect("variogram inference design"),
        ScalarVariogramInferenceLimits::new(4, 6, 6 * 31).expect("inference limits"),
    )
    .expect("deterministic variogram replay");
    assert_eq!(variogram_replay, variogram_inference);

    let variogram_mark_id = ScalarMarkId::new("nucleus_area_um2").expect("area mark ID");
    let variogram_design =
        ScalarVariogramInferenceDesign::histologic_compartment_random_labeling(31, 20260826, 0.25)
            .expect("variogram inference design");
    let variogram_limits =
        ScalarVariogramInferenceLimits::new(4, 6, 6 * 31).expect("inference limits");
    assert!(ScalarVariogramAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("scalar-variogram-too-small").expect("node ID"),
        &input,
        &window,
        &variogram_mark_id,
        &lag_bins,
        &variogram_design,
        variogram_limits,
        1,
    )
    .is_err());
    let node = ScalarVariogramAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("scalar-variogram").expect("node ID"),
        &input,
        &window,
        &variogram_mark_id,
        &lag_bins,
        &variogram_design,
        variogram_limits,
        1 << 20,
    )
    .expect("variogram node");
    let schema = ("marklab.scalar_variogram_inference", 1);
    let project_path = tempfile::tempdir().expect("durable root");
    let mut durable = durable_node::open(project_path.path());
    let miss = durable_node::execute(
        &mut durable,
        &mut fixture.project,
        &node,
        schema,
        Some(&fixture.store),
    );
    assert_eq!(miss.cache_status, CacheStatus::Miss);
    assert_eq!(miss.output, variogram_inference);
    drop(durable);
    let mut durable = durable_node::open(project_path.path());
    let hit = durable_node::execute(
        &mut durable,
        &mut fixture.project,
        &node,
        schema,
        Some(&fixture.store),
    );
    assert_eq!(hit.cache_status, CacheStatus::Hit);
    assert_eq!(hit.output, variogram_inference);
    assert_eq!(durable.execution_count(), 1);
    let changed_design =
        ScalarVariogramInferenceDesign::histologic_compartment_random_labeling(31, 20260827, 0.25)
            .expect("changed variogram design");
    let changed_node = ScalarVariogramAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("scalar-variogram").expect("node ID"),
        &input,
        &window,
        &variogram_mark_id,
        &lag_bins,
        &changed_design,
        variogram_limits,
        1 << 20,
    )
    .expect("changed variogram node");
    let changed = durable_node::execute(
        &mut durable,
        &mut fixture.project,
        &changed_node,
        schema,
        Some(&fixture.store),
    );
    assert_eq!(changed.cache_status, CacheStatus::Miss);
    assert_eq!(durable.execution_count(), 2);
    assert!(matches!(
        scalar_semivariogram_permutation(
            &input,
            &window,
            &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
            &lag_bins,
            &ScalarVariogramInferenceDesign::random_labeling(31, 20260826, 0.25)
                .expect("variogram inference design"),
            ScalarVariogramInferenceLimits::new(4, 6, 6 * 31 - 1)
                .expect("bounded inference limits"),
        ),
        Err(
            marklab::autocorrelation::ScalarVariogramError::PermutationWorkExceeded {
                observed: 186,
                maximum: 185,
            }
        )
    ));
    assert_eq!(
        ScalarVariogramInferenceDesign::random_labeling(1, 7, 0.25),
        Err(marklab::autocorrelation::ScalarVariogramError::InvalidInferenceDesign)
    );

    let unbound = ObservationWindow2D::from_geojson_str(
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[4,-1],[4,1],[-1,1],[-1,-1]]]]}"#,
        ObservationWindowLimits::default(),
    )
    .expect("unbound window");
    assert_eq!(
        global_moran_permutation(
            &input,
            &unbound,
            &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
            1.1,
            GlobalMoranWeightPolicy::BinarySymmetric,
            &GlobalMoranDesign::random_labeling(7, 1, GlobalMoranAlternative::TwoSided)
                .expect("design"),
            GlobalMoranLimits::new(4, 6, 6 * 7).expect("limits"),
        ),
        Err(GlobalMoranError::UnboundObservationWindow)
    );

    let wrong_frame = ObservationWindow2D::from_geojson_str(
        r#"{"type":"MultiPolygon","coordinates":[[[[-1,-1],[4,-1],[4,1],[-1,1],[-1,-1]]]]}"#,
        ObservationWindowLimits::default(),
    )
    .expect("window")
    .with_coordinate_frame(
        fixture.project.coordinate_registry().expect("registry"),
        fixture.alternate_frame_id.clone(),
    )
    .expect("alternate framed window");
    assert!(matches!(
        global_moran_permutation(
            &input,
            &wrong_frame,
            &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
            1.1,
            GlobalMoranWeightPolicy::BinarySymmetric,
            &GlobalMoranDesign::random_labeling(7, 1, GlobalMoranAlternative::TwoSided)
                .expect("design"),
            GlobalMoranLimits::new(4, 6, 6 * 7).expect("limits"),
        ),
        Err(GlobalMoranError::CoordinateFrameMismatch { .. })
    ));
    assert!(matches!(
        global_moran_permutation(
            &input,
            &window,
            &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
            0.5,
            GlobalMoranWeightPolicy::BinarySymmetric,
            &GlobalMoranDesign::random_labeling(7, 1, GlobalMoranAlternative::TwoSided)
                .expect("design"),
            GlobalMoranLimits::new(4, 6, 6 * 7).expect("limits"),
        ),
        Err(GlobalMoranError::IsolatedPoint { row: 0 })
    ));
    assert_eq!(
        global_moran_permutation(
            &input,
            &window,
            &ScalarMarkId::new("nucleus_area_um2").expect("area mark ID"),
            1.1,
            GlobalMoranWeightPolicy::BinarySymmetric,
            &GlobalMoranDesign::random_labeling(31, 1, GlobalMoranAlternative::TwoSided)
                .expect("design"),
            GlobalMoranLimits::new(4, 6, 6 * 31 - 1).expect("limits"),
        ),
        Err(GlobalMoranError::PermutationWorkExceeded {
            observed: 6 * 31,
            maximum: 6 * 31 - 1,
        })
    );
}
