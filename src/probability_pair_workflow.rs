use crate::result_vocabulary::{
    EdgeCorrection, MarkNormalization, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
    ProbabilityContributionMode,
};
use crate::workflow_codec::{invalid, nearly_equal, unit_interval};
use crate::workflow_node::{adapter_identity, NodeAnalysis, NodeKind, TypedNode};
use std::io;

use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::{ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::mark_curve_wire::{mirror, stored_names, LimitsWire, Stored};
use crate::observation_window_artifact::frame_bound_window_artifact as window_artifact;
use crate::{
    marked_workflow::pattern_artifact,
    marks::{
        DeclaredScalarPatternInput, ProbabilityPairComponentInference, ProbabilityPairConfig,
        ProbabilityPairGeometrySummary, ProbabilityPairInferenceSummary, ProbabilityPairLimits,
        ProbabilityPairPoint, ProbabilityPairPointStatus, ProbabilityPairResult, ScalarMarkId,
    },
    probability_pair::configuration_digest,
    spatial::ClassicalWindowSummary,
    ObservationWindow2D,
};

const NODE_KIND: &str = "probability_mark_connection";
const CONFIG_KIND: &str = "application/vnd.marklab.probability-pair-config+json;version=1";
const RESULT_KIND: &str = "application/vnd.marklab.probability-pair-result+json;version=2";
const EXECUTION_POLICY: &[u8] = b"serial;exact-rstar;retained-directed-pairs;standard-border;expected-positive-positive;complete-probability-row-random-labeling;erl";
const IMPLEMENTATION: &str = "probability-pair-analysis-node-v4";

/// Exact typed probability-pair node with store-verified MarkTable provenance.
pub struct ProbabilityPairAnalysisNode<'a> {
    node: TypedNode<ProbabilityPairAnalysis<'a>>,
}

struct ProbabilityPairAnalysis<'a> {
    input: &'a DeclaredScalarPatternInput<'a>,
    window: &'a ObservationWindow2D,
    config: &'a ProbabilityPairConfig,
}

impl<'a> ProbabilityPairAnalysisNode<'a> {
    /// Bind exact typed probabilities, physical window, null controls, and limits.
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a ProbabilityPairConfig,
    ) -> Result<Self, NodeError> {
        input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let pattern = pattern_artifact(input.pattern())?;
        let declared = input.declared_artifact_ref().map_err(NodeError::input)?;
        let window_ref = window_artifact(window)?;
        let config_ref = config_artifact(config)?;
        let configuration_digest = config_ref.digest();
        let analysis = ProbabilityPairAnalysis {
            input,
            window,
            config,
        };
        let node = TypedNode::register(
            project,
            id,
            NodeKind::fixed(NODE_KIND, 1, EXECUTION_POLICY),
            analysis,
            [pattern, declared, window_ref, config_ref],
            configuration_digest,
            adapter_identity(IMPLEMENTATION),
        )?;
        Ok(Self { node })
    }

    /// Exact versioned node specification.
    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl NodeAnalysis for ProbabilityPairAnalysis<'_> {
    type Output = ProbabilityPairResult;
    type Inputs = [ArtifactRef; 4];

    fn semantic_input_artifacts(&self) -> &[marklab_project::ArtifactId] {
        self.input.semantic_artifact_ids()
    }

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        let config = || config_artifact(self.config);
        crate::workflow_node::verify_declared_window_inputs(inputs, self.input, self.window, config)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        crate::marks::probability_mark_connection(self.input, self.window, self.config)
            .map_err(NodeError::execution)
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        validate_result(output).map_err(NodeError::encoding)?;
        crate::workflow_node::pretty_json(&output.store())
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let wire: ResultWire = serde_json::from_slice(bytes).map_err(NodeError::decode)?;
        let result = ProbabilityPairResult::load(wire).map_err(NodeError::decode)?;
        validate_result(&result).map_err(NodeError::decode)?;
        let table = self
            .input
            .mark_table()
            .ok_or_else(|| NodeError::decode(invalid("typed MarkTable is absent")))?;
        let probabilities = table
            .probability_values(self.config.mark_id())
            .ok_or_else(|| NodeError::decode(invalid("cache-bound probability mark is absent")))?;
        let positive = probabilities
            .iter()
            .map(|value| f64::from(*value))
            .sum::<f64>();
        let square = probabilities
            .iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>();
        let denominator = probabilities
            .len()
            .checked_mul(probabilities.len().saturating_sub(1))
            .ok_or_else(|| NodeError::decode(invalid("probability pair count overflow")))?;
        let expected_random = (positive * positive - square).max(0.0) / denominator as f64;
        let descriptor = self.window.descriptor();
        if result.configuration_digest != configuration_digest(self.config)
            || result.mark_id != *self.config.mark_id()
            || result.limits != self.config.limits()
            || result.inference.permutations_requested != self.config.permutations()
            || result.inference.seed != self.config.seed()
            || result.inference.alpha.to_bits() != self.config.alpha().to_bits()
            || result.coordinate_frame_id != *self.input.coordinate_frame_id()
            || result.measurement_status
                != table.measurement_status(&result.mark_id).ok_or_else(|| {
                    NodeError::decode(invalid("decoded probability mark is absent"))
                })?
            || !nearly_equal(result.effective_positive_mass, positive)
            || !nearly_equal(
                result.effective_negative_mass,
                probabilities.len() as f64 - positive,
            )
            || !nearly_equal(result.expected_random_label_connection, expected_random)
            || result.geometry.point_count != self.input.pattern().len()
            || result.window.logical_digest != descriptor.logical_digest.to_string()
            || result.window.area_um2.to_bits() != descriptor.area_um2.to_bits()
            || result.window.perimeter_um.to_bits() != descriptor.perimeter_um.to_bits()
            || result.curve.len() != self.config.radii_um().len()
            || result
                .curve
                .iter()
                .zip(self.config.radii_um())
                .any(|(point, radius)| point.radius_um.to_bits() != radius.to_bits())
        {
            return Err(NodeError::decode(invalid(
                "decoded probability pair result does not match its cache-bound request",
            )));
        }
        Ok(result)
    }

    fn output_kind(&self) -> &'static str {
        RESULT_KIND
    }
}

crate::workflow_node::impl_workflow_node!(ProbabilityPairAnalysisNode<'_> => ProbabilityPairResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    mark_id: &'a str,
    radii_um: &'a [f64],
    permutations: usize,
    seed: u64,
    alpha: f64,
    limits: LimitsWire,
    logical_digest: String,
}

fn config_artifact(config: &ProbabilityPairConfig) -> Result<ArtifactRef, NodeError> {
    let encoded = serde_json::to_vec(&ConfigArtifact {
        mark_id: config.mark_id().as_str(),
        radii_um: config.radii_um(),
        permutations: config.permutations(),
        seed: config.seed(),
        alpha: config.alpha(),
        limits: config.limits().store(),
        logical_digest: configuration_digest(config).to_string(),
    })
    .map_err(NodeError::input)?;
    ArtifactRef::from_bytes(CONFIG_KIND, &encoded).map_err(NodeError::input)
}

mirror! {
    ResultWire {
        mark_id: ScalarMarkId,
        measurement_status: MeasurementStatus,
        coordinate_frame_id: CoordinateFrameId,
        window: ClassicalWindowSummary,
        normalization: MarkNormalization,
        effective_positive_mass: f64,
        effective_negative_mass: f64,
        expected_random_label_connection: f64,
        geometry: ProbabilityPairGeometrySummary,
        configuration_digest: ContentDigest,
        limits: ProbabilityPairLimits,
        curve: Vec<ProbabilityPairPoint>,
        inference: ProbabilityPairInferenceSummary,
    } for ProbabilityPairResult,
    format "marklab.probability-pair/1" else "unsupported probability pair result format"
}

mirror! {
    PointWire {
        radius_um: f64,
        shell_lower_um: f64,
        status: ProbabilityPairPointStatus,
        directed_pairs_in_shell: usize,
        expected_positive_pairs_in_shell: f64,
        connection_probability: Option<f64>,
        connection_inference_eligible: bool,
        lower_connection: Option<f64>,
        upper_connection: Option<f64>,
    } for ProbabilityPairPoint
}

stored_names! {
    ProbabilityPairPointStatus else "invalid probability pair point status" {
        Available => "available",
        NoPairsInShell => "no_pairs_in_shell",
    }
}

mirror! {
    InferenceWire {
        null_model: MarkNullModel,
        permutation_unit: MarkPermutationUnit,
        probability_mode: ProbabilityContributionMode,
        #[serde(with = "crate::result_vocabulary::AlternativeWire")]
        alternative: marklab_cohort::InferenceAlternative,
        multiplicity: MultiplicityCorrection,
        connection: Option<ProbabilityPairComponentInference>,
        permutations_requested: usize,
        seed: u64,
        alpha: f64,
        permutation_pair_evaluations: usize,
    } for ProbabilityPairInferenceSummary
}

fn validate_result(result: &ProbabilityPairResult) -> io::Result<()> {
    if result.normalization
        != MarkNormalization::ExpectedPositivePositivePairsPerEligibleDirectedPair
        || !result.effective_positive_mass.is_finite()
        || result.effective_positive_mass <= 0.0
        || !result.effective_negative_mass.is_finite()
        || result.effective_negative_mass <= 0.0
        || result.geometry.point_count < 2
        || !nearly_equal(
            result.effective_positive_mass + result.effective_negative_mass,
            result.geometry.point_count as f64,
        )
        || result.geometry.directed_pair_count > result.limits.maximum_directed_pairs
        || result.geometry.edge_correction != EdgeCorrection::StandardBorderReducedSample
        || result.geometry.estimated_storage_bytes > result.limits.maximum_retained_bytes
        || result.curve.is_empty()
        || result.curve.len() > result.limits.maximum_radii
        || result.inference.permutations_requested == 0
        || result.inference.permutation_pair_evaluations
            > result.limits.maximum_permutation_pair_evaluations
        || result.inference.null_model != MarkNullModel::RandomLabeling
        || result.inference.permutation_unit != MarkPermutationUnit::CompleteProbabilityRow
        || result.inference.probability_mode
            != ProbabilityContributionMode::ExactExpectedContributions
        || result.inference.alternative != marklab_cohort::InferenceAlternative::TwoSided
        || result.inference.multiplicity != MultiplicityCorrection::SingleConnectionErlFamily
        || !result.inference.alpha.is_finite()
        || result.inference.alpha <= 0.0
        || result.inference.alpha >= 1.0
        || (result.inference.permutations_requested.saturating_add(1) as f64)
            * result.inference.alpha
            < 1.0
        || result.inference.permutation_pair_evaluations
            != result
                .geometry
                .directed_pair_count
                .saturating_mul(result.inference.permutations_requested)
        || !unit_interval(result.expected_random_label_connection)
    {
        return Err(invalid("invalid probability pair result metadata"));
    }
    let mut previous = 0.0;
    let mut eligible = 0;
    for point in &result.curve {
        if !point.radius_um.is_finite()
            || point.radius_um <= previous
            || point.shell_lower_um.to_bits() != previous.to_bits()
            || !point.expected_positive_pairs_in_shell.is_finite()
            || point.expected_positive_pairs_in_shell < 0.0
            || point.expected_positive_pairs_in_shell > point.directed_pairs_in_shell as f64
        {
            return Err(invalid("invalid probability pair curve identity"));
        }
        previous = point.radius_um;
        match point.status {
            ProbabilityPairPointStatus::Available => {
                let Some(connection) = point.connection_probability else {
                    return Err(invalid("available probability connection lacks a value"));
                };
                if point.directed_pairs_in_shell == 0
                    || !nearly_equal(
                        connection,
                        point.expected_positive_pairs_in_shell
                            / point.directed_pairs_in_shell as f64,
                    )
                    || !unit_interval(connection)
                {
                    return Err(invalid("invalid expected probability connection identity"));
                }
            }
            ProbabilityPairPointStatus::NoPairsInShell => {
                if point.directed_pairs_in_shell != 0
                    || point.expected_positive_pairs_in_shell != 0.0
                    || point.connection_probability.is_some()
                {
                    return Err(invalid("empty probability shell contains a value"));
                }
            }
        }
        eligible += validate_envelope(point)?;
    }
    validate_component(
        result.inference.connection.as_ref(),
        eligible,
        result.inference.permutations_requested,
    )
}

fn validate_envelope(point: &ProbabilityPairPoint) -> io::Result<usize> {
    if point.connection_inference_eligible {
        if point.connection_probability.is_none()
            || !point.lower_connection.is_some_and(unit_interval)
            || !point.upper_connection.is_some_and(unit_interval)
            || point.lower_connection > point.upper_connection
        {
            return Err(invalid("invalid probability pair envelope"));
        }
        Ok(1)
    } else if point.lower_connection.is_some() || point.upper_connection.is_some() {
        Err(invalid(
            "ineligible probability pair radius contains an envelope",
        ))
    } else {
        Ok(0)
    }
}

fn validate_component(
    value: Option<&ProbabilityPairComponentInference>,
    eligible: usize,
    permutations: usize,
) -> io::Result<()> {
    match value {
        Some(value)
            if eligible > 0
                && value.eligible_radius_count == eligible
                && unit_interval(value.p_global)
                && value.p_global >= 1.0 / permutations.saturating_add(1) as f64
                && unit_interval(value.erl_depth)
                && unit_interval(value.critical_depth) =>
        {
            Ok(())
        }
        None if eligible == 0 => Ok(()),
        _ => Err(invalid("invalid probability pair component inference")),
    }
}
