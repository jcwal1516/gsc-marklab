use marklab_graph::{
    GraphSignalEdge, GraphSignalError, GraphSignalNode, StratifiedGraphSignalNode,
};

use crate::cli_error::CliError;

pub(crate) struct GraphInput<N> {
    pub(crate) nodes: Vec<N>,
    pub(crate) feature_names: Vec<String>,
    pub(crate) edges: Vec<GraphSignalEdge>,
}

/// Columns preceding the signal vector and their meaning for each node type.
pub(crate) trait SignalNode: Sized {
    const PREFIX: &'static [&'static str];
    const HEADER_ERROR: &'static str;
    const SIGNAL_LABEL: &'static str;

    fn from_record(record: &csv::StringRecord, signal: Vec<f64>) -> Self;
}

impl SignalNode for GraphSignalNode {
    const PREFIX: &'static [&'static str] = &["node_id"];
    const HEADER_ERROR: &'static str = "graph signal nodes require node_id and signal_* columns";
    const SIGNAL_LABEL: &'static str = "graph signal";

    fn from_record(record: &csv::StringRecord, signal: Vec<f64>) -> Self {
        Self {
            node_id: record[0].to_owned(),
            signal,
        }
    }
}

impl SignalNode for StratifiedGraphSignalNode {
    const PREFIX: &'static [&'static str] = &["node_id", "permutation_stratum"];
    const HEADER_ERROR: &'static str =
        "smoothness nodes require node_id,permutation_stratum and signal_* columns";
    const SIGNAL_LABEL: &'static str = "smoothness signal";

    fn from_record(record: &csv::StringRecord, signal: Vec<f64>) -> Self {
        Self {
            node_id: record[0].to_owned(),
            permutation_stratum: record[1].to_owned(),
            signal,
        }
    }
}

impl<N: SignalNode> GraphInput<N> {
    pub(crate) fn decode(nodes: &[u8], edges: &[u8]) -> Result<Self, CliError> {
        let mut reader = csv::Reader::from_reader(nodes);
        let headers = reader.headers()?;
        let offset = N::PREFIX.len();
        if headers.len() <= offset || !headers.iter().take(offset).eq(N::PREFIX.iter().copied()) {
            return Err(CliError::Input(N::HEADER_ERROR.into()));
        }
        let feature_names = headers
            .iter()
            .skip(offset)
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let mut nodes = Vec::new();
        for record in reader.records() {
            let record = record?;
            let signal = record
                .iter()
                .skip(offset)
                .zip(&feature_names)
                .map(|(value, name)| {
                    value.parse::<f64>().map_err(|_| {
                        CliError::Input(format!(
                            "{} value in column {name} is invalid",
                            N::SIGNAL_LABEL
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            nodes.push(N::from_record(&record, signal));
        }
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
