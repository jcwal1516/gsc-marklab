use crate::result_vocabulary::{
    EdgeCorrection, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection, WeightFunction,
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
    continuous_mark_correlation::mark_statistics,
    mark_weighted_k::configuration_digest,
    marked_workflow::pattern_artifact,
    marks::{
        DeclaredScalarPatternInput, MarkWeightedKComponentInference, MarkWeightedKConfig,
        MarkWeightedKGeometrySummary, MarkWeightedKInferenceSummary, MarkWeightedKLimits,
        MarkWeightedKPoint, MarkWeightedKPointStatus, MarkWeightedKResult, ScalarMarkId,
    },
    spatial::ClassicalWindowSummary,
    ObservationWindow2D,
};

const NODE_KIND: &str = "continuous_mark_weighted_k";
const CONFIG_KIND: &str = "application/vnd.marklab.mark-weighted-k-config+json;version=1";
const RESULT_KIND: &str = "application/vnd.marklab.mark-weighted-k-result+json;version=2";
const EXECUTION_POLICY: &[u8] = b"serial;exact-rstar;retained-directed-pairs;cumulative-standard-border;product-over-global-mean-squared;unweighted-k-baseline;complete-continuous-row-random-labeling;erl";
const IMPLEMENTATION: &str = "mark-weighted-k-analysis-node-v3";

/// Exact typed mark-weighted K node with store-verified MarkTable provenance.
pub struct MarkWeightedKAnalysisNode<'a> {
    node: TypedNode<MarkWeightedKAnalysis<'a>>,
}

struct MarkWeightedKAnalysis<'a> {
    input: &'a DeclaredScalarPatternInput<'a>,
    window: &'a ObservationWindow2D,
    config: &'a MarkWeightedKConfig,
}

impl<'a> MarkWeightedKAnalysisNode<'a> {
    /// Bind exact marks, window, weight, edge policy, null controls, and limits.
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a MarkWeightedKConfig,
    ) -> Result<Self, NodeError> {
        input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let pattern = pattern_artifact(input.pattern())?;
        let declared = input.declared_artifact_ref().map_err(NodeError::input)?;
        let window_ref = window_artifact(window)?;
        let config_ref = config_artifact(config)?;
        let configuration_digest = config_ref.digest();
        let analysis = MarkWeightedKAnalysis {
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

impl NodeAnalysis for MarkWeightedKAnalysis<'_> {
    type Output = MarkWeightedKResult;
    type Inputs = [ArtifactRef; 4];

    fn semantic_input_artifacts(&self) -> &[marklab_project::ArtifactId] {
        self.input.semantic_artifact_ids()
    }

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        let config = || config_artifact(self.config);
        crate::workflow_node::verify_declared_window_inputs(inputs, self.input, self.window, config)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        crate::marks::continuous_mark_weighted_k(self.input, self.window, self.config)
            .map_err(NodeError::execution)
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        validate_result(output).map_err(NodeError::encoding)?;
        crate::workflow_node::pretty_json(&output.store())
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let wire: ResultWire = serde_json::from_slice(bytes).map_err(NodeError::decode)?;
        let result = MarkWeightedKResult::load(wire).map_err(NodeError::decode)?;
        validate_result(&result).map_err(NodeError::decode)?;
        let table = self
            .input
            .mark_table()
            .ok_or_else(|| NodeError::decode(invalid("typed MarkTable is absent")))?;
        let marks = table
            .continuous_values(self.config.mark_id())
            .ok_or_else(|| NodeError::decode(invalid("cache-bound continuous mark is absent")))?;
        let (mean, variance, expected) = mark_statistics(marks).map_err(NodeError::decode)?;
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
                    NodeError::decode(invalid("decoded continuous mark is absent"))
                })?
            || !nearly_equal(result.global_mark_mean, mean)
            || !nearly_equal(result.global_mark_population_variance, variance)
            || !nearly_equal(result.expected_random_label_weight, expected)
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
                "decoded mark-weighted K result does not match its cache-bound request",
            )));
        }
        Ok(result)
    }

    fn output_kind(&self) -> &'static str {
        RESULT_KIND
    }
}

crate::workflow_node::impl_workflow_node!(MarkWeightedKAnalysisNode<'_> => MarkWeightedKResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    mark_id: &'a str,
    radii_um: &'a [f64],
    weight_function: WeightFunction,
    edge_correction: EdgeCorrection,
    permutations: usize,
    seed: u64,
    alpha: f64,
    limits: LimitsWire,
    logical_digest: String,
}

fn config_artifact(config: &MarkWeightedKConfig) -> Result<ArtifactRef, NodeError> {
    let encoded = serde_json::to_vec(&ConfigArtifact {
        mark_id: config.mark_id().as_str(),
        radii_um: config.radii_um(),
        weight_function: WeightFunction::ProductOverGlobalArithmeticMeanSquared,
        edge_correction: EdgeCorrection::StandardBorderReducedSample,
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
        unit: String,
        coordinate_frame_id: CoordinateFrameId,
        window: ClassicalWindowSummary,
        weight_function: WeightFunction,
        edge_correction: EdgeCorrection,
        global_mark_mean: f64,
        global_mark_population_variance: f64,
        expected_random_label_weight: f64,
        geometry: MarkWeightedKGeometrySummary,
        configuration_digest: ContentDigest,
        limits: MarkWeightedKLimits,
        curve: Vec<MarkWeightedKPoint>,
        inference: MarkWeightedKInferenceSummary,
    } for MarkWeightedKResult,
    format "marklab.mark-weighted-k/1" else "unsupported mark-weighted K result format"
}

mirror! {
    GeometryWire {
        point_count: usize,
        directed_pair_count: usize,
        geometry_digest: ContentDigest,
        pair_plan_digest: ContentDigest,
        estimated_storage_bytes: usize,
    } for MarkWeightedKGeometrySummary
}

mirror! {
    PointWire {
        radius_um: f64,
        status: MarkWeightedKPointStatus,
        eligible_centers: usize,
        directed_pairs: usize,
        mark_product_sum: f64,
        normalized_weight_sum: f64,
        weighted_k: Option<f64>,
        unweighted_k: Option<f64>,
        expected_random_label_weighted_k: Option<f64>,
        theoretical_k: f64,
        inference_eligible: bool,
        lower_weighted_k: Option<f64>,
        upper_weighted_k: Option<f64>,
    } for MarkWeightedKPoint
}

stored_names! {
    MarkWeightedKPointStatus else "invalid mark-weighted K point status" {
        Available => "available",
        NoEligibleCenters => "no_eligible_centers",
    }
}

mirror! {
    InferenceWire {
        null_model: MarkNullModel,
        permutation_unit: MarkPermutationUnit,
        #[serde(with = "crate::result_vocabulary::AlternativeWire")]
        alternative: marklab_cohort::InferenceAlternative,
        multiplicity: MultiplicityCorrection,
        weighted_k: Option<MarkWeightedKComponentInference>,
        permutations_requested: usize,
        seed: u64,
        alpha: f64,
        permutation_pair_evaluations: usize,
    } for MarkWeightedKInferenceSummary
}

fn validate_result(result: &MarkWeightedKResult) -> io::Result<()> {
    if result.mark_id.as_str() != "nucleus_area_um2"
        || result.unit != "square_micrometer"
        || result.weight_function != WeightFunction::ProductOverGlobalArithmeticMeanSquared
        || result.edge_correction != EdgeCorrection::StandardBorderReducedSample
        || !positive_finite(result.global_mark_mean)
        || !positive_finite(result.global_mark_population_variance)
        || !positive_finite(result.expected_random_label_weight)
        || result.expected_random_label_weight > 1.0
        || result.geometry.point_count < 2
        || result.geometry.directed_pair_count > result.limits.maximum_directed_pairs
        || result.geometry.estimated_storage_bytes > result.limits.maximum_retained_bytes
        || result.curve.is_empty()
        || result.curve.len() > result.limits.maximum_radii
        || result.inference.permutations_requested == 0
        || result.inference.permutation_pair_evaluations
            != result
                .geometry
                .directed_pair_count
                .saturating_mul(result.inference.permutations_requested)
        || result.inference.permutation_pair_evaluations
            > result.limits.maximum_permutation_pair_evaluations
        || result.inference.null_model != MarkNullModel::RandomLabeling
        || result.inference.permutation_unit != MarkPermutationUnit::CompleteContinuousMarkRow
        || result.inference.alternative != marklab_cohort::InferenceAlternative::TwoSided
        || result.inference.multiplicity != MultiplicityCorrection::SingleWeightedKErlFamily
        || !(result.inference.alpha.is_finite()
            && result.inference.alpha > 0.0
            && result.inference.alpha < 1.0)
        || (result.inference.permutations_requested.saturating_add(1) as f64)
            * result.inference.alpha
            < 1.0
    {
        return Err(invalid("invalid mark-weighted K metadata"));
    }
    let normalization = result.global_mark_mean * result.global_mark_mean;
    let mut previous = 0.0;
    let mut eligible = 0;
    for point in &result.curve {
        if !point.radius_um.is_finite()
            || point.radius_um <= previous
            || point.directed_pairs > result.geometry.directed_pair_count
            || point.eligible_centers > result.geometry.point_count
            || !nonnegative_finite(point.mark_product_sum)
            || !nonnegative_finite(point.normalized_weight_sum)
            || !nearly_equal(
                point.normalized_weight_sum,
                point.mark_product_sum / normalization,
            )
            || !nearly_equal(
                point.theoretical_k,
                std::f64::consts::PI * point.radius_um.powi(2),
            )
        {
            return Err(invalid("invalid mark-weighted K curve identity"));
        }
        previous = point.radius_um;
        match point.status {
            MarkWeightedKPointStatus::Available => {
                let denominator = result
                    .geometry
                    .point_count
                    .checked_mul(point.eligible_centers)
                    .ok_or_else(|| invalid("mark-weighted K count overflow"))?;
                let (Some(weighted), Some(unweighted), Some(expected)) = (
                    point.weighted_k,
                    point.unweighted_k,
                    point.expected_random_label_weighted_k,
                ) else {
                    return Err(invalid("available mark-weighted K lacks a value"));
                };
                if denominator == 0
                    || !nonnegative_finite(weighted)
                    || !nonnegative_finite(unweighted)
                    || !nonnegative_finite(expected)
                    || !nearly_equal(
                        weighted,
                        result.window.area_um2 * point.normalized_weight_sum / denominator as f64,
                    )
                    || !nearly_equal(
                        unweighted,
                        result.window.area_um2 * point.directed_pairs as f64 / denominator as f64,
                    )
                    || !nearly_equal(expected, unweighted * result.expected_random_label_weight)
                {
                    return Err(invalid("invalid mark-weighted K formula"));
                }
            }
            MarkWeightedKPointStatus::NoEligibleCenters => {
                if point.eligible_centers != 0
                    || point.directed_pairs != 0
                    || point.mark_product_sum != 0.0
                    || point.weighted_k.is_some()
                    || point.unweighted_k.is_some()
                    || point.expected_random_label_weighted_k.is_some()
                {
                    return Err(invalid("unavailable mark-weighted K contains a value"));
                }
            }
        }
        if point.inference_eligible != point.weighted_k.is_some() {
            return Err(invalid("invalid mark-weighted K inference eligibility"));
        }
        eligible += validate_envelope(point)?;
    }
    validate_component(
        result.inference.weighted_k.as_ref(),
        eligible,
        result.inference.permutations_requested,
    )
}

fn validate_envelope(point: &MarkWeightedKPoint) -> io::Result<usize> {
    if point.inference_eligible {
        if point.weighted_k.is_none()
            || !point.lower_weighted_k.is_some_and(nonnegative_finite)
            || !point.upper_weighted_k.is_some_and(nonnegative_finite)
            || point.lower_weighted_k > point.upper_weighted_k
        {
            return Err(invalid("invalid mark-weighted K envelope"));
        }
        Ok(1)
    } else if point.lower_weighted_k.is_some() || point.upper_weighted_k.is_some() {
        Err(invalid("ineligible mark-weighted K contains an envelope"))
    } else {
        Ok(0)
    }
}

fn validate_component(
    value: Option<&MarkWeightedKComponentInference>,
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
        _ => Err(invalid("invalid mark-weighted K inference")),
    }
}

fn positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
fn nonnegative_finite(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}
