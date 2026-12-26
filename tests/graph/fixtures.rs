use marklab_graph::{
    graph_chebyshev_heat_workflow, FrequencyBandSpec, GraphChebyshevHeatSpec, GraphNodeInput,
    GraphSpectralSpec, GraphWeightSpec, LaplacianSpec,
};
use serde_json::{json, Value};

/// `parameters` with the combinatorial path a-b-c as `graph`. Its signal 1, 0, -1 is the
/// Laplacian eigenvector of eigenvalue 1.
pub(crate) fn on_path(mut parameters: Value) -> String {
    parameters["graph"] = json!({
        "nodes": [
            {"id": "a", "coordinates_um": [0.0, 0.0], "signal": 1.0},
            {"id": "b", "coordinates_um": [1.0, 0.0], "signal": 0.0},
            {"id": "c", "coordinates_um": [2.0, 0.0], "signal": -1.0}
        ],
        "radius_um": 1.1,
        "weight": "binary",
        "laplacian": "combinatorial",
        "bands": [{"id": "all", "minimum": 0.0, "maximum": 3.5}],
        "maximum_pairs": 100
    });
    parameters.to_string()
}

pub(crate) const LINE_SIGNAL: [f64; 5] = [1.0, -0.5, 2.0, 0.25, -1.0];

/// Nodes 1 um apart on a line.
pub(crate) fn line(signal: &[f64]) -> Vec<GraphNodeInput> {
    signal
        .iter()
        .enumerate()
        .map(|(index, signal)| GraphNodeInput {
            id: format!("cell-{index}"),
            coordinates_um: [index as f64, 0.0],
            signal: *signal,
        })
        .collect()
}

/// Heat flow on `line(signal)` with radius 1.1 um from the dense workflow, the reference for the
/// sparse ones.
pub(crate) fn dense_heat(signal: &[f64], time: f64, tolerance: f64) -> Vec<f64> {
    graph_chebyshev_heat_workflow(GraphChebyshevHeatSpec {
        graph: GraphSpectralSpec {
            nodes: line(signal),
            radius_um: 1.1,
            weight: GraphWeightSpec::Binary,
            laplacian: LaplacianSpec::Combinatorial,
            bands: vec![FrequencyBandSpec {
                id: "all".into(),
                minimum: 0.0,
                maximum: 100.0,
            }],
            maximum_pairs: 10,
        },
        time,
        tolerance,
        maximum_order: 64,
    })
    .expect("dense heat")
    .exact_signal
}
