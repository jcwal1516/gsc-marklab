use crate::support::declared_scalar as support;

use super::cell_fixtures::{classify_line, line_window};
use crate::support::{
    durable_node,
    mark_columns::{declared_input, mark_table, mmr_loss_column, probability_column},
};
use marklab::{
    marks::{
        top1_pair_mixing_bounds, MarkTable, ScalarMarkId, ScalarMarkModality,
        Top1PairMixingBoundsAnalysisNode, Top1PairMixingBoundsConfig, Top1PairMixingBoundsError,
        Top1PairMixingBoundsLimits,
    },
    workflow::{CacheStatus, NodeId},
    MeasurementStatus,
};
use support::{fixture, Fixture};

fn table(fixture: &mut Fixture) -> MarkTable {
    let codes = vec![0, 1, 1, 2];
    let probabilities = vec![0.6, 0.5, 0.7, 0.4];
    fixture.pattern.mark_prob = Some(probabilities.clone().into_boxed_slice());
    let columns = vec![
        mmr_loss_column(fixture, b"top1-binary"),
        probability_column(
            fixture,
            b"top1-confidence",
            "cellvit_winning_class_confidence",
            MeasurementStatus::MorphologyPrediction,
            ScalarMarkModality::Histology,
            &probabilities,
        ),
        classify_line(fixture, b"top1-categorical", &codes),
    ];
    mark_table(fixture, columns)
}

#[test]
fn top1_confidence_produces_conservative_multiclass_pair_bounds() {
    let mut fixture = fixture();
    let table = table(&mut fixture);
    let window = line_window(&fixture);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let categorical_mark_id = ScalarMarkId::new("histologic_compartment").expect("class mark");
    let confidence_mark_id =
        ScalarMarkId::new("cellvit_winning_class_confidence").expect("confidence mark");
    let config = Top1PairMixingBoundsConfig::new(
        1.6,
        3,
        Top1PairMixingBoundsLimits::new(4, 3, 6, 54, 1 << 20).expect("limits"),
    )
    .expect("config");
    let result = top1_pair_mixing_bounds(
        &input,
        &window,
        &categorical_mark_id,
        &confidence_mark_id,
        &config,
    )
    .expect("bounds");

    assert_eq!(
        result.class_ids,
        ["neoplastic", "inflammatory", "connective"]
    );
    assert_eq!(result.directed_pair_visits, 6);
    assert_eq!(result.bound_product_evaluations, 54);
    assert_eq!(result.matrix.len(), 9);
    for cell in &result.matrix {
        assert!(cell.lower_expected_pair_mass <= cell.upper_expected_pair_mass);
        assert!(cell.lower_pair_fraction <= cell.upper_pair_fraction);
    }
    let neoplastic_to_inflammatory = &result.matrix[1];
    assert!((neoplastic_to_inflammatory.lower_expected_pair_mass - 0.44).abs() < 1e-6);
    assert!((neoplastic_to_inflammatory.upper_expected_pair_mass - 1.4).abs() < 1e-6);
    assert!(matches!(
        top1_pair_mixing_bounds(
            &input,
            &window,
            &categorical_mark_id,
            &confidence_mark_id,
            &Top1PairMixingBoundsConfig::new(
                1.6,
                3,
                Top1PairMixingBoundsLimits::new(4, 3, 6, 53, 1 << 20).expect("limits"),
            )
            .expect("one-short config"),
        ),
        Err(Top1PairMixingBoundsError::BoundProductLimitExceeded {
            observed: 54,
            maximum: 53
        })
    ));

    let node = Top1PairMixingBoundsAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("top1-pair-bounds").expect("node ID"),
        &input,
        &window,
        &categorical_mark_id,
        &confidence_mark_id,
        &config,
    )
    .expect("node");
    let root = tempfile::tempdir().expect("durable root");
    let mut durable = durable_node::open(root.path());
    let mut run = || {
        durable_node::execute(
            &mut durable,
            &mut fixture.project,
            &node,
            ("marklab.top1_pair_mixing_bounds", 1),
            Some(&fixture.store),
        )
    };
    let first = run();
    let second = run();
    assert_eq!(first.cache_status, CacheStatus::Miss);
    assert_eq!(second.cache_status, CacheStatus::Hit);
    assert_eq!(first.output, second.output);
    assert_eq!(durable.execution_count(), 1);
}
