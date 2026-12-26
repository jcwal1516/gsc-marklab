use crate::support::durable_node::{assert_reopens, open_and_execute};
use approx::assert_abs_diff_eq;
use marklab::{
    compartments::{
        compartment_fragmentation, BinaryCompartmentPartition2D,
        CompartmentFragmentationAnalysisNode, CompartmentFragmentationResult,
        CompartmentPartitionLimits,
    },
    workflow::{CacheStatus, MarklabProject, NodeId, WorkflowNode},
    CoordinateFrame, CoordinateFrameId, CoordinateRegistry, CoordinateSpace, CoordinateUnit,
    ObservationWindow2D, ObservationWindowLimits, SpatialAxis,
};

const GEOS_ORACLE: &str =
    include_str!("../fixtures/compartment_fragmentation/geos_fragmentation_oracle.json");

const DOMAIN: &str =
    r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]]]]}"#;

fn partition(swapped: bool) -> BinaryCompartmentPartition2D {
    let islands = (
        "islands",
        r#"{"type":"MultiPolygon","coordinates":[
            [[[1,1],[2,1],[2,2],[1,2],[1,1]]],
            [[[4,4],[6,4],[6,6],[4,6],[4,4]]]
        ]}"#,
    );
    let background = (
        "background",
        r#"{"type":"MultiPolygon","coordinates":[[
            [[0,0],[10,0],[10,10],[0,10],[0,0]],
            [[1,1],[2,1],[2,2],[1,2],[1,1]],
            [[4,4],[6,4],[6,6],[4,6],[4,4]]
        ]]}"#,
    );
    if swapped {
        partition_of(background, islands)
    } else {
        partition_of(islands, background)
    }
}

/// A partition of `DOMAIN` into rectangular islands, given as `[left, bottom, right, top]`, and
/// their background.
fn island_partition(islands: &[[f64; 4]]) -> BinaryCompartmentPartition2D {
    let rings = islands
        .iter()
        .map(|[left, bottom, right, top]| {
            format!(
                "[[{left},{bottom}],[{right},{bottom}],[{right},{top}],[{left},{top}],[{left},{bottom}]]"
            )
        })
        .collect::<Vec<_>>();
    partition_of(
        (
            "islands",
            &format!(
                r#"{{"type":"MultiPolygon","coordinates":[[{}]]}}"#,
                rings.join("],[")
            ),
        ),
        (
            "background",
            &format!(
                r#"{{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]],{}]]}}"#,
                rings.join(",")
            ),
        ),
    )
}

fn partition_of(
    (negative_id, negative): (&str, &str),
    (positive_id, positive): (&str, &str),
) -> BinaryCompartmentPartition2D {
    let frame_id = CoordinateFrameId::new("fragmentation-frame").expect("frame ID");
    let frame = CoordinateFrame::new(
        frame_id.clone(),
        vec![SpatialAxis::X, SpatialAxis::Y],
        CoordinateUnit::Micrometer,
        CoordinateSpace::Physical,
    )
    .expect("frame");
    let registry =
        CoordinateRegistry::new(vec![frame], Vec::new(), Vec::new(), Vec::new()).expect("registry");
    let window = |text| {
        ObservationWindow2D::from_geojson_str(text, ObservationWindowLimits::default())
            .expect("window")
            .with_coordinate_frame(&registry, frame_id.clone())
            .expect("bound window")
    };
    BinaryCompartmentPartition2D::new(
        window(DOMAIN),
        negative_id,
        window(negative),
        positive_id,
        window(positive),
        CompartmentPartitionLimits::new(128).expect("partition limits"),
    )
    .expect("partition")
}

fn run_once(
    path: &std::path::Path,
    swapped: bool,
) -> (CacheStatus, CompartmentFragmentationResult, usize) {
    let partition = partition(swapped);
    let mut project = MarklabProject::new();
    let node = CompartmentFragmentationAnalysisNode::new(
        &mut project,
        NodeId::new("compartment-fragmentation").expect("node ID"),
        &partition,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut project,
        &node,
        ("marklab.compartment_fragmentation", 1),
        None,
    )
}

#[test]
fn exact_components_drive_area_concentration_entropy_and_shape_burden() {
    let result = compartment_fragmentation(&partition(false));
    let oracle: serde_json::Value = serde_json::from_str(GEOS_ORACLE).expect("GEOS oracle");
    let islands = &result.negative;
    assert_eq!(islands.compartment_id, "islands");
    assert_eq!(islands.component_count, 2);
    assert_eq!(islands.hole_count, 0);
    assert_eq!(islands.component_areas_um2, vec![1.0, 4.0]);
    assert_abs_diff_eq!(
        islands.largest_component_area_fraction,
        0.8,
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        islands.component_area_entropy_nats,
        oracle["islands_component_area_entropy_nats"]
            .as_f64()
            .expect("component entropy"),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        islands.normalized_component_area_entropy,
        oracle["islands_normalized_component_area_entropy"]
            .as_f64()
            .expect("normalized component entropy"),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(islands.perimeter_area_ratio_per_um, 2.4, epsilon = 1e-12);

    let background = &result.positive;
    assert_eq!(background.compartment_id, "background");
    assert_eq!(background.component_count, 1);
    assert_eq!(background.hole_count, 2);
    assert_eq!(background.component_areas_um2, vec![95.0]);
    assert_eq!(background.largest_component_area_fraction, 1.0);
    assert_eq!(
        background.component_area_entropy_nats.to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        background.normalized_component_area_entropy.to_bits(),
        0.0_f64.to_bits()
    );
    assert_abs_diff_eq!(
        background.perimeter_area_ratio_per_um,
        oracle["background_perimeter_area_ratio_per_um"]
            .as_f64()
            .expect("background ratio"),
        epsilon = 1e-12
    );
    assert_eq!(
        result.cell_mixing_status,
        "unavailable_requires_declared_physical_adjacency_scale_and_typed_cell_rows"
    );
}

#[test]
fn fragmentation_reopens_as_a_hit_and_orientation_changes_identity() {
    let outputs = assert_reopens(run_once, false, [true]);
    assert_eq!(outputs[1].negative.compartment_id, "background");
}

#[test]
fn shares_and_entropies_that_round_past_their_limits_are_valid_results() {
    let stored = |islands: &[[f64; 4]]| {
        let partition = island_partition(islands);
        let node = CompartmentFragmentationAnalysisNode::new(
            &mut MarklabProject::new(),
            NodeId::new("compartment-fragmentation").expect("node ID"),
            &partition,
        )
        .expect("node");
        let result = node.execute().expect("fragmentation");
        let bytes = node.encode_output(&result).expect("valid result");
        assert_eq!(node.decode_output(&bytes).expect("stored result"), result);
        result
    };
    let equal = [1.0, 2.5, 4.0, 5.5, 7.0].map(|left| [left, 1.0, left + 1.0, 2.0]);
    let islands = stored(&equal).negative;
    assert_eq!(
        islands.normalized_component_area_entropy,
        1.0 + f64::EPSILON
    );

    // Four islands leave 1.4 of 100 um2. Summed in this order, their areas leave less than in the
    // canonical order of the component areas.
    let background = stored(&[
        [5.01, 5.03, 9.99, 9.99],
        [5.02, 0.03, 9.99, 4.99],
        [0.01, 5.01, 4.98, 9.96],
        [0.01, 0.02, 4.97, 4.99],
    ])
    .positive;
    assert_eq!(background.component_count, 1);
    assert!(background.largest_component_area_fraction > 1.0);
    assert!(background.component_area_entropy_nats < 0.0);
}
