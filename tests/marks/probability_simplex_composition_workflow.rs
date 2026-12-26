use crate::support::declared_scalar as support;

use std::collections::BTreeMap;

use crate::support::{
    durable_node::{assert_reopens, open_and_execute},
    mark_columns::{declared_input, mark_table, mmr_loss_column, simplex_column},
};
use marklab::{
    marks::{
        soft_class_composition, MarkTable, MissingnessPolicy, ProbabilitySimplexMarkDeclaration,
        ScalarMarkColumn, ScalarMarkId, ScalarMarkModality, ScalarMarkUnit,
        SoftClassCompositionAnalysisNode, SoftClassCompositionError, SoftClassCompositionLimits,
        SoftClassCompositionResult,
    },
    workflow::{CacheStatus, NodeId, WorkflowNode},
    MeasurementStatus,
};
use support::{fixture, publish_record, MARK_SCHEMA};

const PYTHON_ORACLE: &str =
    include_str!("../fixtures/probability_simplex/python_composition_oracle.json");

fn simplex_metadata(levels: &[&str]) -> BTreeMap<String, String> {
    let digest =
        marklab::workflow::ContentDigest::from_framed(levels.iter().map(|level| level.as_bytes()));
    BTreeMap::from([
        ("levels_count".into(), levels.len().to_string()),
        ("levels_digest".into(), digest.to_string()),
        ("mark_id".into(), "cellvit_annotation_probabilities".into()),
        (
            "mark_label".into(),
            "CellViT annotation probabilities".into(),
        ),
        ("measurement_status".into(), "morphology_prediction".into()),
        ("modality".into(), "morphology".into()),
        ("unit".into(), "probability_simplex".into()),
        ("value_kind".into(), "probability_simplex".into()),
    ])
}

fn limits(bytes: usize) -> SoftClassCompositionLimits {
    SoftClassCompositionLimits::new(4, 3, 12, bytes).expect("composition limits")
}

fn table(fixture: &mut support::Fixture) -> (MarkTable, ScalarMarkId) {
    table_with_rows(
        fixture,
        &["neoplastic", "inflammatory", "connective"],
        vec![
            vec![1.0, 0.0, 0.0],
            vec![0.5, 0.5, 0.0],
            vec![0.0, 0.25, 0.75],
            vec![0.0, 0.0, 1.0],
        ],
    )
}

fn table_with_rows(
    fixture: &mut support::Fixture,
    levels: &[&str],
    simplex_rows: Vec<Vec<f32>>,
) -> (MarkTable, ScalarMarkId) {
    let simplex_id =
        ScalarMarkId::new("cellvit_annotation_probabilities").expect("simplex mark ID");
    let columns = vec![
        mmr_loss_column(fixture, b"simplex-binary-provenance"),
        simplex_column(
            fixture,
            b"simplex-provenance",
            &simplex_id,
            "CellViT annotation probabilities",
            levels,
            simplex_rows,
        ),
    ];
    let table = mark_table(fixture, columns);
    (table, simplex_id)
}

#[test]
fn uniform_f32_simplex_rows_preserve_raw_means_and_saturate_entropy_roundoff() {
    for class_count in [2_usize, 3, 5] {
        let mut fixture = fixture();
        let levels = (0..class_count)
            .map(|index| format!("class-{index}"))
            .collect::<Vec<_>>();
        let level_refs = levels.iter().map(String::as_str).collect::<Vec<_>>();
        let uniform = 1.0_f32 / class_count as f32;
        let (table, simplex_id) = table_with_rows(
            &mut fixture,
            &level_refs,
            vec![vec![uniform; class_count]; 4],
        );
        let input = declared_input(&fixture, &fixture.pattern, &table);
        let limits = SoftClassCompositionLimits::new(4, class_count, 4 * class_count, 1 << 20)
            .expect("uniform limits");
        let result =
            soft_class_composition(&input, &simplex_id, &limits).expect("uniform soft composition");
        let node = SoftClassCompositionAnalysisNode::new(
            &mut fixture.project,
            NodeId::new("uniform-soft-class-composition").expect("node ID"),
            &input,
            &simplex_id,
            &limits,
        )
        .expect("node");

        let encoded = node
            .encode_output(&result)
            .expect("uniform composition encodes");
        assert_eq!(
            node.decode_output(&encoded)
                .expect("uniform composition decodes"),
            result
        );
        let raw_probability = f64::from(uniform);
        assert!(result
            .classes
            .iter()
            .all(|class| class.mean_probability.to_bits() == raw_probability.to_bits()));
        assert_eq!(
            result.maximum_row_sum_absolute_error.to_bits(),
            (raw_probability * class_count as f64 - 1.0).abs().to_bits()
        );
        let maximum_entropy = (class_count as f64).ln();
        assert!(result.mean_row_entropy_nats <= maximum_entropy);
        assert!((result.mean_row_entropy_nats - maximum_entropy).abs() <= 1e-6);
        assert!(result.aggregate_composition_entropy_nats <= maximum_entropy);
        assert!((result.aggregate_composition_entropy_nats - maximum_entropy).abs() <= 1e-6);
        assert!(result.effective_class_count <= class_count as f64);
        assert!((result.effective_class_count - class_count as f64).abs() <= 1e-6);
        let mut impossible_entropy = result.clone();
        impossible_entropy.aggregate_composition_entropy_nats = (class_count as f64).ln() + 1.0;
        impossible_entropy.effective_class_count = class_count as f64;
        assert!(node.encode_output(&impossible_entropy).is_err());
        if class_count == 2 {
            let legacy_entropy = maximum_entropy.next_up();
            let legacy_effective_count = legacy_entropy.exp();
            if legacy_effective_count <= class_count as f64 {
                let mut legacy_rounding = result.clone();
                legacy_rounding.aggregate_composition_entropy_nats = legacy_entropy;
                legacy_rounding.effective_class_count = legacy_effective_count;
                assert!(node.encode_output(&legacy_rounding).is_ok());
            }
        }
    }
}

fn run_once(
    path: &std::path::Path,
    maximum_bytes: usize,
) -> (CacheStatus, SoftClassCompositionResult, usize) {
    let mut fixture = fixture();
    let (table, mark_id) = table(&mut fixture);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let limits = SoftClassCompositionLimits::new(4, 3, 12, maximum_bytes).expect("limits");
    let node = SoftClassCompositionAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("soft-class-composition").expect("node ID"),
        &input,
        &mark_id,
        &limits,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut fixture.project,
        &node,
        ("marklab.soft_class_composition", 1),
        Some(&fixture.store),
    )
}

#[test]
fn complete_probability_rows_flow_to_soft_composition_and_entropy_without_thresholding() {
    let mut fixture = fixture();
    let (table, simplex_id) = table(&mut fixture);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let result =
        soft_class_composition(&input, &simplex_id, &limits(1 << 20)).expect("soft composition");
    let replay = soft_class_composition(&input, &simplex_id, &limits(1 << 20))
        .expect("deterministic replay");
    assert_eq!(result, replay);
    let oracle: serde_json::Value = serde_json::from_str(PYTHON_ORACLE).expect("Python oracle");
    assert_eq!(result.mark_id, simplex_id.as_str());
    assert_eq!(
        result.measurement_status,
        marklab::MeasurementStatus::MorphologyPrediction
    );
    assert_eq!(result.row_count, 4);
    assert_eq!(result.class_count, 3);
    assert_eq!(result.classes.len(), 3);
    for (class, expected) in result.classes.iter().zip(
        oracle["mean_probabilities"]
            .as_array()
            .expect("mean probabilities"),
    ) {
        assert_eq!(
            class.mean_probability,
            expected.as_f64().expect("probability")
        );
    }
    assert_eq!(
        result.mean_row_entropy_nats,
        oracle["mean_row_entropy_nats"]
            .as_f64()
            .expect("row entropy")
    );
    assert_eq!(
        result.aggregate_composition_entropy_nats,
        oracle["aggregate_composition_entropy_nats"]
            .as_f64()
            .expect("aggregate entropy")
    );
    assert_eq!(result.maximum_row_sum_absolute_error, 0.0);
    assert!(matches!(
        soft_class_composition(
            &input,
            &simplex_id,
            &limits(result.estimated_storage_bytes - 1),
        ),
        Err(SoftClassCompositionError::RetainedByteLimitExceeded {
            required,
            maximum,
        }) if required == maximum + 1
    ));
    assert!(matches!(
        soft_class_composition(
            &input,
            &simplex_id,
            &SoftClassCompositionLimits::new(3, 3, 9, 1 << 20).expect("point limit"),
        ),
        Err(SoftClassCompositionError::PointLimitExceeded {
            observed: 4,
            maximum: 3,
        })
    ));
    assert!(matches!(
        soft_class_composition(
            &input,
            &simplex_id,
            &SoftClassCompositionLimits::new(4, 2, 8, 1 << 20).expect("class limit"),
        ),
        Err(SoftClassCompositionError::ClassLimitExceeded {
            observed: 3,
            maximum: 2,
        })
    ));
}

#[test]
fn malformed_simplex_rows_and_actual_resource_ceilings_fail() {
    let declaration = |artifact| {
        ProbabilitySimplexMarkDeclaration::new(
            ScalarMarkId::new("cellvit_annotation_probabilities").expect("mark ID"),
            "CellViT annotation probabilities",
            vec!["a".into(), "b".into()],
            MeasurementStatus::MorphologyPrediction,
            artifact,
        )
        .expect("declaration")
    };
    let mut fixture = fixture();
    let provenance = publish_record(
        &mut fixture,
        b"invalid-simplex-provenance",
        MARK_SCHEMA,
        1,
        None,
        Vec::new(),
        simplex_metadata(&["a", "b"]),
    );
    assert!(matches!(
        ScalarMarkColumn::probability_simplex(
            declaration(provenance),
            ScalarMarkModality::Morphology,
            ScalarMarkUnit::ProbabilitySimplex,
            MissingnessPolicy::NotPermitted,
            vec![vec![0.8, 0.3]],
        ),
        Err(marklab::marks::DeclaredScalarInputError::InvalidProbabilitySimplexRow { row: 0, .. })
    ));
    assert!(matches!(
        ScalarMarkColumn::probability_simplex(
            declaration(provenance),
            ScalarMarkModality::Morphology,
            ScalarMarkUnit::ProbabilitySimplex,
            MissingnessPolicy::NotPermitted,
            vec![vec![1.0]],
        ),
        Err(
            marklab::marks::DeclaredScalarInputError::InvalidProbabilitySimplexShape {
                row: 0,
                expected: 2,
                observed: 1,
            }
        )
    ));
    assert_eq!(
        SoftClassCompositionLimits::new(4, 3, 11, 1 << 20),
        Err(SoftClassCompositionError::InvalidResourceLimit)
    );
}

#[test]
fn soft_composition_reopens_as_a_hit_and_limits_change_identity() {
    assert_reopens(run_once, 1 << 20, [(1 << 20) + 1]);
}
