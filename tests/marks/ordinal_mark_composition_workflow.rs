use crate::support::declared_scalar as support;

use std::collections::BTreeMap;

use crate::support::{
    durable_node::{assert_reopens, open_and_execute, DurableRun},
    mark_columns::{declared_input, mark_table, mmr_loss_column},
};
use marklab::{
    marks::{
        ordinal_class_composition, MarkTable, MissingnessPolicy,
        OrdinalClassCompositionAnalysisNode, OrdinalClassCompositionConfig,
        OrdinalClassCompositionError, OrdinalClassCompositionLimits, OrdinalClassCompositionResult,
        OrdinalMarkDeclaration, ScalarMarkColumn, ScalarMarkId, ScalarMarkModality, ScalarMarkUnit,
    },
    workflow::NodeId,
    MeasurementStatus,
};
use support::{fixture, publish_record, MARK_SCHEMA};

const PYTHON_ORACLE: &str = include_str!("../fixtures/ordinal_composition/python_oracle.json");

fn ordinal_metadata(mark_id: &str, levels: &[&str]) -> BTreeMap<String, String> {
    let digest =
        marklab::workflow::ContentDigest::from_framed(levels.iter().map(|level| level.as_bytes()));
    BTreeMap::from([
        ("levels_count".into(), levels.len().to_string()),
        ("levels_digest".into(), digest.to_string()),
        ("mark_id".into(), mark_id.into()),
        ("mark_label".into(), "Ordinal IHC intensity".into()),
        ("measurement_status".into(), "measured".into()),
        ("modality".into(), "immunohistochemistry".into()),
        ("unit".into(), "ordinal".into()),
        ("value_kind".into(), "ordinal".into()),
    ])
}

fn make_table(fixture: &mut support::Fixture, values: Vec<u32>) -> (MarkTable, ScalarMarkId) {
    let levels = ["negative", "weak", "moderate", "strong"];
    let mark_id = ScalarMarkId::new("ihc_intensity_grade").expect("ordinal mark ID");
    let ordinal_provenance = publish_record(
        fixture,
        b"ordinal-mark",
        MARK_SCHEMA,
        1,
        None,
        Vec::new(),
        ordinal_metadata(mark_id.as_str(), &levels),
    );
    let columns = vec![
        mmr_loss_column(fixture, b"ordinal-binary"),
        ScalarMarkColumn::ordinal(
            OrdinalMarkDeclaration::new(
                mark_id.clone(),
                "Ordinal IHC intensity",
                levels.iter().map(|level| (*level).into()).collect(),
                MeasurementStatus::Measured,
                ordinal_provenance,
            )
            .expect("ordinal declaration"),
            ScalarMarkModality::Immunohistochemistry,
            ScalarMarkUnit::Ordinal,
            MissingnessPolicy::NotPermitted,
            values,
        )
        .expect("ordinal column"),
    ];
    let table = mark_table(fixture, columns);
    (table, mark_id)
}

fn limits(bytes: usize) -> OrdinalClassCompositionLimits {
    OrdinalClassCompositionLimits::new(4, 4, bytes).expect("ordinal limits")
}

fn run_once(
    path: &std::path::Path,
    maximum_bytes: usize,
) -> DurableRun<OrdinalClassCompositionResult> {
    let mut fixture = fixture();
    let (table, mark_id) = make_table(&mut fixture, vec![0, 1, 1, 3]);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let config = OrdinalClassCompositionConfig::new(limits(maximum_bytes));
    let node = OrdinalClassCompositionAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("ordinal-class-composition").expect("node ID"),
        &input,
        &mark_id,
        &config,
    )
    .expect("ordinal node");
    open_and_execute(
        path,
        &mut fixture.project,
        &node,
        ("marklab.ordinal_class_composition", 1),
        Some(&fixture.store),
    )
}

#[test]
fn ordered_rows_produce_counts_cdf_entropy_and_median_interval_without_interval_arithmetic() {
    let mut fixture = fixture();
    let (table, mark_id) = make_table(&mut fixture, vec![0, 1, 1, 3]);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let result = ordinal_class_composition(
        &input,
        &mark_id,
        &OrdinalClassCompositionConfig::new(limits(1 << 20)),
    )
    .expect("ordinal composition");
    let oracle: serde_json::Value = serde_json::from_str(PYTHON_ORACLE).expect("Python oracle");
    assert_eq!(
        serde_json::to_value(&result.level_ids).unwrap(),
        oracle["levels"]
    );
    assert_eq!(
        serde_json::to_value(&result.counts).unwrap(),
        oracle["counts"]
    );
    assert_eq!(
        serde_json::to_value(&result.proportions).unwrap(),
        oracle["proportions"]
    );
    assert_eq!(
        serde_json::to_value(&result.cumulative_proportions).unwrap(),
        oracle["cumulative_proportions"]
    );
    assert_eq!(result.lower_median_level, oracle["lower_median_level"]);
    assert_eq!(result.upper_median_level, oracle["upper_median_level"]);
    assert!((result.entropy_nats - oracle["entropy_nats"].as_f64().unwrap()).abs() < 1e-15);
    assert_eq!(
        result.normalized_entropy,
        oracle["normalized_entropy"].as_f64().unwrap()
    );
    assert_eq!(
        result.effective_level_count,
        oracle["effective_level_count"].as_f64().unwrap()
    );

    assert!(matches!(
        ScalarMarkColumn::ordinal(
            OrdinalMarkDeclaration::new(
                ScalarMarkId::new("bad_ordinal").expect("mark ID"),
                "Bad ordinal",
                vec!["low".into(), "high".into()],
                MeasurementStatus::Measured,
                "0000000000000000000000000000000000000000000000000000000000000000"
                    .parse()
                    .expect("artifact ID"),
            )
            .expect("declaration"),
            ScalarMarkModality::Immunohistochemistry,
            ScalarMarkUnit::Ordinal,
            MissingnessPolicy::NotPermitted,
            vec![0, 2, 0, 1],
        ),
        Err(marklab::marks::DeclaredScalarInputError::InvalidOrdinalValue { row: 1, .. })
    ));
    assert!(matches!(
        OrdinalMarkDeclaration::new(
            ScalarMarkId::new("duplicate_ordinal").expect("mark ID"),
            "Duplicate ordinal",
            vec!["low".into(), "low".into()],
            MeasurementStatus::Measured,
            "0000000000000000000000000000000000000000000000000000000000000000"
                .parse()
                .expect("artifact ID"),
        ),
        Err(marklab::marks::DeclaredScalarInputError::InvalidOrdinalLevels)
    ));
    assert!(matches!(
        ordinal_class_composition(
            &input,
            &mark_id,
            &OrdinalClassCompositionConfig::new(
                OrdinalClassCompositionLimits::new(3, 4, 1 << 20).expect("point limits"),
            ),
        ),
        Err(OrdinalClassCompositionError::PointLimitExceeded {
            observed: 4,
            maximum: 3,
        })
    ));
    assert!(matches!(
        ordinal_class_composition(
            &input,
            &mark_id,
            &OrdinalClassCompositionConfig::new(
                OrdinalClassCompositionLimits::new(4, 3, 1 << 20).expect("level limits"),
            ),
        ),
        Err(OrdinalClassCompositionError::LevelLimitExceeded {
            observed: 4,
            maximum: 3,
        })
    ));
    assert!(matches!(
        ordinal_class_composition(
            &input,
            &mark_id,
            &OrdinalClassCompositionConfig::new(limits(result.estimated_storage_bytes - 1)),
        ),
        Err(OrdinalClassCompositionError::RetainedByteLimitExceeded { required, maximum })
            if required == maximum + 1
    ));
}

#[test]
fn ordinal_composition_reopens_as_a_hit_and_limit_changes_identity() {
    assert_reopens(run_once, 1 << 20, [(1 << 20) - 1]);
}
