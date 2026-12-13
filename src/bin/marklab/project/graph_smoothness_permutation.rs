use std::{borrow::Cow, collections::BTreeMap, io};

use marklab_graph::{
    graph_smoothness_permutation_test, summarize_graph_signal_input, GraphLaplacian,
    GraphSignalNode, GraphSmoothnessPermutationResult, GraphSmoothnessPermutationSpec,
    StratifiedGraphSignalNode,
};
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;
use serde::{Deserialize, Serialize};

use super::{
    cli_schema::{GraphSignalLimits, GraphSmoothnessPermutationTestProjectArgs},
    durable::{Codec, NodeContract},
    graph_signal::{
        check_degrees, check_variation, invalid, laplacian_name, Analysis, GraphProject, Prepared,
    },
    CliError,
};
use crate::codecs::graph_signal::{map_error, GraphInput};
const OUTPUT_KIND: &str = "application/vnd.marklab.graph-smoothness-permutation+json;version=1";
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-graph-smoothness-permutation-test-node-v1";

pub(super) fn run(args: GraphSmoothnessPermutationTestProjectArgs) -> Result<(), CliError> {
    let GraphSmoothnessPermutationTestProjectArgs {
        project,
        nodes,
        edges,
        laplacian,
        permutations,
        seed,
        limits,
        out,
    } = args;
    let analysis = Analysis::Smoothness { permutations };
    let memory_bytes = analysis.memory_bytes(limits)?;
    let laplacian_value = GraphLaplacian::parse(&laplacian).map_err(map_error)?;
    GraphProject {
        project,
        nodes,
        edges,
        out,
        limits,
        analysis,
    }
    .run(
        memory_bytes,
        |input| preflight(input, laplacian_value),
        |prepared| {
            GraphSmoothness::new(
                prepared,
                laplacian,
                laplacian_value,
                permutations,
                seed,
                limits,
            )
        },
        GraphSmoothness::execute,
        |analysis, output| analysis.validate(output).map_err(NodeError::decode),
    )
}

fn preflight(
    input: &GraphInput<StratifiedGraphSignalNode>,
    laplacian: GraphLaplacian,
) -> Result<(String, usize), CliError> {
    let GraphInput {
        nodes,
        feature_names,
        edges,
    } = input;
    let mut strata = BTreeMap::<&str, usize>::new();
    for node in nodes {
        crate::cli_error::require_identifier(
            "graph permutation stratum",
            &node.permutation_stratum,
        )?;
        *strata.entry(node.permutation_stratum.as_str()).or_default() += 1;
    }
    if strata.values().any(|count| *count < 2) {
        return Err(CliError::Input(
            "every graph permutation stratum requires at least two nodes".into(),
        ));
    }
    let unstratified = nodes
        .iter()
        .map(|node| GraphSignalNode {
            node_id: node.node_id.clone(),
            signal: node.signal.clone(),
        })
        .collect::<Vec<_>>();
    let summary = summarize_graph_signal_input(&unstratified, feature_names, edges)
        .map_err(|error| CliError::Input(error.to_string()))?;
    check_degrees(&summary, laplacian)?;
    check_variation(
        nodes.iter().map(|node| node.signal.as_slice()),
        feature_names.len(),
        "graph signal sum overflowed",
        "SIGNAL normalization requires nonzero global signal variation",
    )?;
    Ok((summary.graph_digest, strata.len()))
}

struct Requirements {
    node_count: usize,
    edge_count: usize,
    dimension: usize,
    stratum_count: usize,
    component_edge_visits: u64,
    graph_digest: String,
}

struct GraphSmoothness {
    analysis: GraphSmoothnessPermutationSpec,
    requirements: Requirements,
    nodes_sha256: String,
    edges_sha256: String,
}

impl GraphSmoothness {
    fn new(
        prepared: Prepared<StratifiedGraphSignalNode, (String, usize)>,
        laplacian: String,
        laplacian_value: GraphLaplacian,
        permutations: u32,
        seed: u64,
        limits: GraphSignalLimits,
    ) -> (Self, NodeContract) {
        let GraphInput {
            nodes,
            feature_names,
            edges,
        } = prepared.input;
        let (graph_digest, stratum_count) = prepared.summary;
        let requirements = Requirements {
            node_count: nodes.len(),
            edge_count: edges.len(),
            dimension: feature_names.len(),
            stratum_count,
            component_edge_visits: prepared.component_edge_visits,
            graph_digest,
        };
        let analysis = GraphSmoothnessPermutationSpec {
            nodes,
            feature_names,
            edges,
            laplacian: laplacian_value,
            permutations,
            seed,
            maximum_component_edge_visits: limits.maximum_component_edge_visits,
        };
        let GraphSignalLimits {
            maximum_nodes,
            maximum_edges,
            maximum_dimension,
            memory_budget_mib,
            ..
        } = limits;
        let configuration_digest = ContentDigest::from_framed([
            b"marklab-graph-smoothness-permutation-configuration-v1".as_slice(),
            laplacian.as_bytes(),
            analysis.permutations.to_string().as_bytes(),
            analysis.seed.to_string().as_bytes(),
            maximum_nodes.to_string().as_bytes(),
            maximum_edges.to_string().as_bytes(),
            maximum_dimension.to_string().as_bytes(),
            analysis
                .maximum_component_edge_visits
                .to_string()
                .as_bytes(),
            memory_budget_mib.to_string().as_bytes(),
        ]);
        let execution_policy = format!(
            "serial;complete-signal-rows-within-declared-strata;low-energy-inclusive-permutation-test;laplacian={laplacian};normalization=signal;permutations={};seed={};maximum_nodes={maximum_nodes};maximum_edges={maximum_edges};maximum_dimension={maximum_dimension};maximum_component_edge_visits={};memory_budget_mib={memory_budget_mib}",
            analysis.permutations, analysis.seed, analysis.maximum_component_edge_visits
        )
        .into_bytes();
        (
            Self {
                analysis,
                requirements,
                nodes_sha256: prepared.nodes_sha256,
                edges_sha256: prepared.edges_sha256,
            },
            NodeContract {
                id: "graph-smoothness-permutation-test",
                kind: "graph_smoothness_permutation_test",
                version: 1,
                configuration_digest,
                execution_policy: Cow::Owned(execution_policy),
                implementation_identity: IMPLEMENTATION_IDENTITY,
                output_kind: OUTPUT_KIND,
                codec: Codec::ExactFloatJson,
            },
        )
    }

    fn validate(&self, output: &Output) -> io::Result<()> {
        let expected_laplacian = laplacian_name(self.analysis.laplacian);
        let expected_p =
            f64::from(output.null_at_or_below_observed + 1) / f64::from(output.permutations + 1);
        if output.nodes_sha256 != self.nodes_sha256
            || output.edges_sha256 != self.edges_sha256
            || output.format != "marklab.graph_smoothness_permutation_test"
            || output.version != 1
            || output.laplacian != expected_laplacian
            || output.normalization != "signal"
            || output.alternative != "low_energy_spatial_smoothness"
            || output.permutation_policy != "complete_signal_rows_within_declared_strata"
            || output.node_count as usize != self.requirements.node_count
            || output.edge_count as usize != self.requirements.edge_count
            || output.signal_dimension as usize != self.requirements.dimension
            || output.stratum_count as usize != self.requirements.stratum_count
            || output.permutations != self.analysis.permutations
            || output.seed != self.analysis.seed
            || output.component_edge_visits != self.requirements.component_edge_visits
            || output.component_edge_visits > self.analysis.maximum_component_edge_visits
            || output.null_at_or_below_observed > output.permutations
            || !nonnegative_finite(output.observed_numerator)
            || !positive_finite(output.signal_denominator)
            || !nonnegative_finite(output.observed_energy)
            || !nonnegative_finite(output.null_mean)
            || !nonnegative_finite(output.null_sd)
            || !nonnegative_finite(output.null_min)
            || !nonnegative_finite(output.null_max)
            || output.null_min > output.null_max
            || !positive_unit_interval(output.p_low)
            || output.p_low.to_bits() != expected_p.to_bits()
            || output.graph_digest != self.requirements.graph_digest
        {
            return Err(invalid("decoded graph smoothness result differs"));
        }
        Ok(())
    }

    fn execute(&self) -> Result<Output, NodeError> {
        let result = graph_smoothness_permutation_test(self.analysis.clone())
            .map_err(NodeError::execution)?;
        Ok(Output::from_result(
            self.nodes_sha256.clone(),
            self.edges_sha256.clone(),
            result,
        ))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Output {
    nodes_sha256: String,
    edges_sha256: String,
    format: String,
    version: u32,
    laplacian: String,
    normalization: String,
    alternative: String,
    permutation_policy: String,
    node_count: u32,
    edge_count: u64,
    signal_dimension: u32,
    stratum_count: u32,
    permutations: u32,
    seed: u64,
    component_edge_visits: u64,
    observed_numerator: f64,
    signal_denominator: f64,
    observed_energy: f64,
    null_mean: f64,
    null_sd: f64,
    null_min: f64,
    null_max: f64,
    null_at_or_below_observed: u32,
    p_low: f64,
    graph_digest: String,
}

impl Output {
    fn from_result(
        nodes_sha256: String,
        edges_sha256: String,
        result: GraphSmoothnessPermutationResult,
    ) -> Self {
        Self {
            nodes_sha256,
            edges_sha256,
            format: result.format.into(),
            version: result.version,
            laplacian: laplacian_name(result.laplacian).into(),
            normalization: "signal".into(),
            alternative: result.alternative.into(),
            permutation_policy: result.permutation_policy.into(),
            node_count: result.node_count,
            edge_count: result.edge_count,
            signal_dimension: result.signal_dimension,
            stratum_count: result.stratum_count,
            permutations: result.permutations,
            seed: result.seed,
            component_edge_visits: result.component_edge_visits,
            observed_numerator: result.observed_numerator,
            signal_denominator: result.signal_denominator,
            observed_energy: result.observed_energy,
            null_mean: result.null_mean,
            null_sd: result.null_sd,
            null_min: result.null_min,
            null_max: result.null_max,
            null_at_or_below_observed: result.null_at_or_below_observed,
            p_low: result.p_low,
            graph_digest: result.graph_digest,
        }
    }
}

fn positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn nonnegative_finite(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn positive_unit_interval(value: f64) -> bool {
    positive_finite(value) && value <= 1.0
}
