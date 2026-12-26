use crate::result_vocabulary::{
    EdgeCorrection, MarkNormalization, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
    ProbabilityContributionMode,
};
use crate::workflow_codec::{invalid, nearly_equal, unit_interval};
use crate::workflow_node::{
    json_artifact, radii_match, validate_envelope, window_matches, MarkCurve, MarkCurveEstimator,
    NodeKind, TypedNode,
};
use std::io;

use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::{ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::mark_curve_wire::{mirror, stored_names, validate_component, LimitsWire, Stored};
use crate::{
    marks::{
        DeclaredScalarPatternInput, MarkTable, ProbabilityPairComponentInference,
        ProbabilityPairConfig, ProbabilityPairGeometrySummary, ProbabilityPairInferenceSummary,
        ProbabilityPairLimits, ProbabilityPairPoint, ProbabilityPairPointStatus,
        ProbabilityPairResult, ScalarMarkId,
    },
    probability_pair::{configuration_digest, effective_masses},
    spatial::ClassicalWindowSummary,
    spatial_config::resolvable_inference,
    ObservationWindow2D,
};

const NODE_KIND: &str = "probability_mark_connection";
const CONFIG_KIND: &str = "application/vnd.marklab.probability-pair-config+json;version=1";
const RESULT_KIND: &str = "application/vnd.marklab.probability-pair-result+json;version=2";
const EXECUTION_POLICY: &[u8] = b"serial;exact-rstar;retained-directed-pairs;standard-border;expected-positive-positive;complete-probability-row-random-labeling;erl";
const IMPLEMENTATION: &str = "probability-pair-analysis-node-v4";

pub struct ProbabilityPairAnalysisNode<'a> {
    node: TypedNode<MarkCurve<'a, ProbabilityPairConfig>>,
}

impl<'a> ProbabilityPairAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a ProbabilityPairConfig,
    ) -> Result<Self, NodeError> {
        let node = MarkCurve {
            input,
            window,
            config,
        }
        .register(project, id)?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl MarkCurveEstimator for MarkCurve<'_, ProbabilityPairConfig> {
    type Curve = ProbabilityPairResult;
    const KIND: NodeKind = NodeKind::fixed(NODE_KIND, 1, EXECUTION_POLICY);
    const IMPLEMENTATION: &'static str = IMPLEMENTATION;
    const RESULT_KIND: &'static str = RESULT_KIND;

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError> {
        config_artifact(self.config)
    }

    fn analyze(&self) -> Result<Self::Curve, NodeError> {
        crate::marks::probability_mark_connection(self.input, self.window, self.config)
            .map_err(NodeError::execution)
    }

    fn validate(result: &Self::Curve) -> io::Result<()> {
        validate_result(result)
    }

    fn validate_binding(&self, table: &MarkTable, result: &Self::Curve) -> Result<(), NodeError> {
        let probabilities = table
            .probability_values(self.config.mark_id())
            .ok_or_else(|| NodeError::decode(invalid("cache-bound probability mark is absent")))?;
        let (positive, negative, ordered_pairs) = effective_masses(probabilities);
        let denominator = probabilities
            .len()
            .checked_mul(probabilities.len().saturating_sub(1))
            .ok_or_else(|| NodeError::decode(invalid("probability pair count overflow")))?;
        let expected_random = ordered_pairs / denominator as f64;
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
            || !nearly_equal(result.effective_negative_mass, negative)
            || !nearly_equal(result.expected_random_label_connection, expected_random)
            || result.geometry.point_count != self.input.pattern().len()
            || !window_matches(&result.window, self.window)
            || !radii_match(
                result.curve.iter().map(|point| point.radius_um),
                self.config.radii_um(),
            )
        {
            return Err(NodeError::decode(invalid(
                "decoded probability pair result does not match its cache-bound request",
            )));
        }
        Ok(())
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
    json_artifact(
        CONFIG_KIND,
        &ConfigArtifact {
            mark_id: config.mark_id().as_str(),
            radii_um: config.radii_um(),
            permutations: config.permutations(),
            seed: config.seed(),
            alpha: config.alpha(),
            limits: config.limits().store(),
            logical_digest: configuration_digest(config).to_string(),
        },
    )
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
        || result.inference.permutation_pair_evaluations
            > result.limits.maximum_permutation_pair_evaluations
        || result.inference.null_model != MarkNullModel::RandomLabeling
        || result.inference.permutation_unit != MarkPermutationUnit::CompleteProbabilityRow
        || result.inference.probability_mode
            != ProbabilityContributionMode::ExactExpectedContributions
        || result.inference.alternative != marklab_cohort::InferenceAlternative::TwoSided
        || result.inference.multiplicity != MultiplicityCorrection::SingleConnectionErlFamily
        || !resolvable_inference(
            result.inference.permutations_requested,
            result.inference.alpha,
        )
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
        eligible += validate_envelope(
            point.connection_inference_eligible,
            point.connection_probability,
            [point.lower_connection, point.upper_connection],
            unit_interval,
            "invalid probability pair envelope",
            "ineligible probability pair radius contains an envelope",
        )?;
    }
    validate_component(
        result.inference.connection.as_ref(),
        eligible,
        result.inference.permutations_requested,
        "invalid probability pair component inference",
    )
}
