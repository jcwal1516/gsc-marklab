use crate::support::durable_node::{assert_reopens, open_and_execute};
use approx::assert_abs_diff_eq;
use marklab::{
    compartments::{
        compartment_contact_fractions, BinaryCompartmentPartition2D,
        CompartmentContactAnalysisNode, CompartmentContactResult, CompartmentPartitionLimits,
    },
    workflow::{CacheStatus, MarklabProject, NodeId, WorkflowNode},
    CoordinateFrame, CoordinateFrameId, CoordinateRegistry, CoordinateSpace, CoordinateUnit,
    ObservationWindow2D, ObservationWindowLimits, SpatialAxis,
};

const GEOS_ORACLE: &str =
    include_str!("../fixtures/compartment_partition/geos_rectangle_oracle.json");

fn partition(swapped: bool) -> BinaryCompartmentPartition2D {
    let domain = r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[10,0],[10,10],[5,10],[0,10],[0,0]]]]}"#;
    let left = r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[5,0],[5,10],[0,10],[0,0]]]]}"#;
    let right = r#"{"type":"MultiPolygon","coordinates":[[[[5,0],[10,0],[10,10],[5,10],[5,0]]]]}"#;
    if swapped {
        partition_of(domain, ("tumor", right), ("stroma", left))
    } else {
        partition_of(domain, ("stroma", left), ("tumor", right))
    }
}

fn partition_of(
    domain: &str,
    (negative_id, negative): (&str, &str),
    (positive_id, positive): (&str, &str),
) -> BinaryCompartmentPartition2D {
    let frame_id = CoordinateFrameId::new("contact-frame").expect("frame ID");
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
        window(domain),
        negative_id,
        window(negative),
        positive_id,
        window(positive),
        CompartmentPartitionLimits::new(64).expect("partition limits"),
    )
    .expect("partition")
}

fn run_once(
    path: &std::path::Path,
    swapped: bool,
) -> (CacheStatus, CompartmentContactResult, usize) {
    let partition = partition(swapped);
    let mut project = MarklabProject::new();
    let node = CompartmentContactAnalysisNode::new(
        &mut project,
        NodeId::new("compartment-contact").expect("node ID"),
        &partition,
    )
    .expect("node");
    open_and_execute(
        path,
        &mut project,
        &node,
        ("marklab.compartment_contact_fraction", 1),
        None,
    )
}

#[test]
fn shared_interface_contact_uses_complete_compartment_boundary_denominator() {
    let result = compartment_contact_fractions(&partition(false));
    let oracle: serde_json::Value = serde_json::from_str(GEOS_ORACLE).expect("GEOS oracle");
    assert_eq!(
        result.denominator,
        "complete_compartment_boundary_including_tissue_edge_and_shared_interface"
    );
    assert_eq!(result.negative.compartment_id, "stroma");
    assert_eq!(result.positive.compartment_id, "tumor");
    for contact in [&result.negative, &result.positive] {
        assert_abs_diff_eq!(
            contact.shared_interface_length_um,
            oracle["interface_length_um"].as_f64().expect("interface"),
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            contact.outer_tissue_boundary_length_um,
            oracle["compartment_outer_boundary_length_um"]
                .as_f64()
                .expect("outer boundary"),
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            contact.denominator_boundary_length_um,
            oracle["compartment_boundary_length_um"]
                .as_f64()
                .expect("denominator"),
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(contact.contact_fraction, 1.0 / 3.0, epsilon = 1e-12);
    }
}

#[test]
fn an_enclosed_compartment_in_full_contact_is_a_valid_result() {
    // The plain perimeter of this 1.2 x 1.6 um island rounds below its interface length.
    let partition = partition_of(
        r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]]]]}"#,
        (
            "stroma",
            r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[10,0],[10,10],[0,10],[0,0]],[[1,1],[2.2,1],[2.2,2.6],[1,2.6],[1,1]]]]}"#,
        ),
        (
            "tumor",
            r#"{"type":"MultiPolygon","coordinates":[[[[1,1],[2.2,1],[2.2,2.6],[1,2.6],[1,1]]]]}"#,
        ),
    );
    let node = CompartmentContactAnalysisNode::new(
        &mut MarklabProject::new(),
        NodeId::new("compartment-contact").expect("node ID"),
        &partition,
    )
    .expect("node");
    let result = node.execute().expect("contact fractions");
    assert_abs_diff_eq!(result.positive.contact_fraction, 1.0, epsilon = 1e-12);
    node.encode_output(&result).expect("valid result");
}

#[test]
fn contact_fraction_reopens_as_a_hit_and_orientation_changes_identity() {
    let outputs = assert_reopens(run_once, false, [true]);
    assert_eq!(outputs[1].negative.compartment_id, "tumor");
}
