use crate::support::declared_scalar as support;

use super::cell_fixtures::halved_square;
use crate::support::{
    durable_node::{assert_reopens, open_and_execute},
    mark_columns::{compartment_column, declared_input, mark_table, mmr_loss_column},
};
use marklab::{
    compartments::{
        analyze_compartment_cell_mixing, CompartmentCellMixingAnalysisNode,
        CompartmentCellMixingConfig, CompartmentCellMixingError, CompartmentCellMixingLimits,
        CompartmentCellMixingResult,
    },
    marks::MarkTable,
    workflow::{CacheStatus, NodeId},
    MeasurementStatus,
};
use support::{fixture, Fixture};

const PYTHON_ORACLE: &str =
    include_str!("../fixtures/compartment_cell_mixing/python_radius_graph_oracle.json");

fn table(fixture: &mut Fixture, codes: Vec<u32>) -> MarkTable {
    fixture.pattern.x_um = vec![2.0, 4.0, 6.0, 8.0].into_boxed_slice();
    fixture.pattern.y_um = vec![5.0; 4].into_boxed_slice();
    fixture.pattern.categorical_strata.insert(
        "histologic_compartment".into(),
        codes.clone().into_boxed_slice(),
    );
    let columns = vec![
        mmr_loss_column(fixture, b"mixing-binary-provenance"),
        compartment_column(
            fixture,
            b"mixing-compartment-provenance",
            MeasurementStatus::Measured,
            &["stroma", "tumor"],
            &codes,
        ),
    ];
    mark_table(fixture, columns)
}

fn limits(pair_visits: usize, bytes: usize) -> CompartmentCellMixingLimits {
    CompartmentCellMixingLimits::new(4, 4, pair_visits, bytes).expect("mixing limits")
}

fn config(radius: f64, pair_visits: usize, bytes: usize) -> CompartmentCellMixingConfig {
    CompartmentCellMixingConfig::new(radius, limits(pair_visits, bytes)).expect("mixing config")
}

fn run_once(
    path: &std::path::Path,
    radius: f64,
) -> (CacheStatus, CompartmentCellMixingResult, usize) {
    let mut fixture = fixture();
    let partition = halved_square(&fixture);
    let table = table(&mut fixture, vec![0, 0, 1, 1]);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let config = config(radius, 64, 1 << 20);
    let node = CompartmentCellMixingAnalysisNode::new(
        &mut fixture.project,
        NodeId::new("compartment-cell-mixing").expect("node ID"),
        &input,
        &partition,
        &config,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut fixture.project,
        &node,
        ("marklab.compartment_cell_mixing", 1),
        Some(&fixture.store),
    )
}

#[test]
fn physical_radius_graph_has_exact_cross_edge_fraction_and_entropy() {
    let mut fixture = fixture();
    let partition = halved_square(&fixture);
    let table = table(&mut fixture, vec![0, 0, 1, 1]);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    let result = analyze_compartment_cell_mixing(&input, &partition, &config(2.1, 64, 1 << 20))
        .expect("mixing result");
    let oracle: serde_json::Value = serde_json::from_str(PYTHON_ORACLE).expect("Python oracle");
    assert_eq!(result.radius_um, 2.1);
    assert_eq!(result.point_count, 4);
    assert_eq!(
        result.undirected_edge_count,
        oracle["undirected_edge_count"].as_u64().expect("edges") as usize
    );
    assert_eq!(
        result.directed_pair_visits,
        oracle["directed_pair_visits"].as_u64().expect("visits") as usize
    );
    assert_eq!(
        result.cross_compartment_edge_count,
        oracle["cross_compartment_edge_count"]
            .as_u64()
            .expect("cross edges") as usize
    );
    assert_eq!(
        result.cross_compartment_edge_fraction,
        oracle["cross_compartment_edge_fraction"]
            .as_f64()
            .expect("cross fraction")
    );
    assert_eq!(result.random_label_cross_edge_expectation, 2.0 / 3.0);
    assert_eq!(result.cross_edge_fraction_minus_expectation, -1.0 / 3.0);
    let entropy = oracle["edge_type_entropy_nats"]
        .as_f64()
        .expect("edge entropy");
    assert!((result.edge_type_entropy_nats - entropy).abs() < 1e-15);
    assert!((result.normalized_edge_type_entropy - entropy / 2.0_f64.ln()).abs() < 1e-15);
    for summary in [&result.negative, &result.positive] {
        assert_eq!(summary.cell_count, 2);
        assert_eq!(summary.same_compartment_neighbor_incidences, 2);
        assert_eq!(summary.cross_compartment_neighbor_incidences, 1);
        assert!((summary.neighbor_label_entropy_nats - entropy).abs() < 1e-15);
    }
}

#[test]
fn empty_graph_and_actual_work_ceilings_fail_explicitly() {
    let mut fixture = fixture();
    let partition = halved_square(&fixture);
    let table = table(&mut fixture, vec![0, 0, 1, 1]);
    let input = declared_input(&fixture, &fixture.pattern, &table);
    assert_eq!(
        analyze_compartment_cell_mixing(&input, &partition, &config(1.9, 64, 1 << 20)),
        Err(CompartmentCellMixingError::NoAdjacencyEdges)
    );
    let baseline = analyze_compartment_cell_mixing(&input, &partition, &config(2.1, 64, 1 << 20))
        .expect("baseline");
    assert!(matches!(
        analyze_compartment_cell_mixing(
            &input,
            &partition,
            &config(2.1, baseline.directed_pair_visits - 1, 1 << 20),
        ),
        Err(CompartmentCellMixingError::PairVisitLimitExceeded { .. })
    ));
    assert!(matches!(
        analyze_compartment_cell_mixing(
            &input,
            &partition,
            &config(2.1, 64, baseline.estimated_storage_bytes - 1),
        ),
        Err(CompartmentCellMixingError::RetainedByteLimitExceeded {
            required,
            maximum,
        }) if required == maximum + 1
    ));
}

#[test]
fn cell_mixing_reopens_as_a_hit_and_radius_changes_identity() {
    assert_reopens(run_once, 2.1, [2.2]);
}
