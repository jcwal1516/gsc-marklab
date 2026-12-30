use marklab_graph::{
    GraphSignalEdge, GraphSignalError, GraphSignalNode, StratifiedGraphSignalNode,
};

use super::FeatureRow;
use crate::cli_error::CliError;

pub(crate) struct GraphInput<N> {
    pub(crate) nodes: Vec<N>,
    pub(crate) feature_names: Vec<String>,
    pub(crate) edges: Vec<GraphSignalEdge>,
}

pub(crate) trait SignalNode: Sized {
    const PREFIX: &'static [&'static str];
    const HEADER_ERROR: &'static str;
    const VALUE_LABEL: &'static str;

    fn from_row(row: &FeatureRow) -> Result<Self, CliError>;
}

impl SignalNode for GraphSignalNode {
    const PREFIX: &'static [&'static str] = &["node_id"];
    const HEADER_ERROR: &'static str = "graph signal nodes require node_id and signal_* columns";
    const VALUE_LABEL: &'static str = "graph signal value in column";

    fn from_row(row: &FeatureRow) -> Result<Self, CliError> {
        Ok(Self {
            node_id: row.text(0),
            signal: row.features()?,
        })
    }
}

impl SignalNode for StratifiedGraphSignalNode {
    const PREFIX: &'static [&'static str] = &["node_id", "permutation_stratum"];
    const HEADER_ERROR: &'static str =
        "smoothness nodes require node_id,permutation_stratum and signal_* columns";
    const VALUE_LABEL: &'static str = "smoothness signal value in column";

    fn from_row(row: &FeatureRow) -> Result<Self, CliError> {
        Ok(Self {
            node_id: row.text(0),
            permutation_stratum: row.text(1),
            signal: row.features()?,
        })
    }
}

impl<N: SignalNode> GraphInput<N> {
    pub(crate) fn decode(nodes: &[u8], edges: &[u8]) -> Result<Self, CliError> {
        let (nodes, feature_names) = super::read_feature_rows(
            nodes,
            N::PREFIX,
            1,
            N::HEADER_ERROR,
            N::VALUE_LABEL,
            N::from_row,
        )?;
        Ok(Self {
            nodes,
            feature_names,
            edges: read_edges(edges)?,
        })
    }
}

fn read_edges(bytes: &[u8]) -> Result<Vec<GraphSignalEdge>, CliError> {
    let mut reader = csv::Reader::from_reader(bytes);
    if !reader
        .headers()?
        .iter()
        .eq(["left_node_id", "right_node_id", "weight"])
    {
        return Err(CliError::Input(
            "graph edge headers must be left_node_id,right_node_id,weight".into(),
        ));
    }
    let mut edges = Vec::new();
    for record in reader.records() {
        let record = record?;
        edges.push(GraphSignalEdge {
            left_node_id: record[0].to_owned(),
            right_node_id: record[1].to_owned(),
            weight: record[2]
                .parse::<f64>()
                .map_err(|_| CliError::Input("graph edge weight is invalid".into()))?,
        });
    }
    Ok(edges)
}

pub(crate) fn map_error(error: GraphSignalError) -> CliError {
    match error {
        GraphSignalError::Invalid(message) => CliError::Input(message),
        GraphSignalError::Numeric(message) => CliError::Backend(message),
    }
}
