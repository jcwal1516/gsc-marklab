use crate::result_vocabulary::{
    EdgeCorrection, MarkNormalization, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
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
    continuous_mark_correlation::{configuration_digest, mark_statistics},
    marked_workflow::pattern_artifact,
    marks::{
        ContinuousMarkCorrelationComponentInference, ContinuousMarkCorrelationConfig,
        ContinuousMarkCorrelationGeometrySummary, ContinuousMarkCorrelationInferenceSummary,
        ContinuousMarkCorrelationLimits, ContinuousMarkCorrelationPoint,
        ContinuousMarkCorrelationPointStatus, ContinuousMarkCorrelationResult,
        DeclaredScalarPatternInput, ScalarMarkId,
    },
    spatial::ClassicalWindowSummary,
    ObservationWindow2D,
};

const NODE_KIND: &str = "continuous_mark_correlation";
const CONFIG_KIND: &str =
    "application/vnd.marklab.continuous-mark-correlation-config+json;version=1";
const RESULT_KIND: &str =
    "application/vnd.marklab.continuous-mark-correlation-result+json;version=2";
const EXECUTION_POLICY: &[u8] = b"serial;exact-rstar;retained-directed-pairs;standard-border;global-arithmetic-mean-product;complete-continuous-row-random-labeling;erl";
const IMPLEMENTATION: &str = "continuous-mark-correlation-analysis-node-v3";

/// Exact typed continuous mark-correlation node with store-verified MarkTable provenance.
pub struct ContinuousMarkCorrelationAnalysisNode<'a> {
    node: TypedNode<ContinuousMarkCorrelationAnalysis<'a>>,
}

struct ContinuousMarkCorrelationAnalysis<'a> {
    input: &'a DeclaredScalarPatternInput<'a>,
    window: &'a ObservationWindow2D,
    config: &'a ContinuousMarkCorrelationConfig,
}

impl<'a> ContinuousMarkCorrelationAnalysisNode<'a> {
    /// Bind exact typed marks, physical window, normalization, null controls, and limits.
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a ContinuousMarkCorrelationConfig,
    ) -> Result<Self, NodeError> {
        input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let pattern = pattern_artifact(input.pattern())?;
        let declared = input.declared_artifact_ref().map_err(NodeError::input)?;
        let window_ref = window_artifact(window)?;
        let config_ref = config_artifact(config)?;
        let configuration_digest = config_ref.digest();
        let analysis = ContinuousMarkCorrelationAnalysis {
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

impl NodeAnalysis for ContinuousMarkCorrelationAnalysis<'_> {
    type Output = ContinuousMarkCorrelationResult;
    type Inputs = [ArtifactRef; 4];

    fn semantic_input_artifacts(&self) -> &[marklab_project::ArtifactId] {
        self.input.semantic_artifact_ids()
    }

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        let config = || config_artifact(self.config);
        crate::workflow_node::verify_declared_window_inputs(inputs, self.input, self.window, config)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        crate::marks::continuous_mark_correlation(self.input, self.window, self.config)
            .map_err(NodeError::execution)
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        validate_result(output).map_err(NodeError::encoding)?;
        crate::workflow_node::pretty_json(&output.store())
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let wire: ResultWire = serde_json::from_slice(bytes).map_err(NodeError::decode)?;
        let result = ContinuousMarkCorrelationResult::load(wire).map_err(NodeError::decode)?;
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
            || !nearly_equal(result.expected_random_label_correlation, expected)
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
                "decoded continuous mark-correlation result does not match its cache-bound request",
            )));
        }
        Ok(result)
    }

    fn output_kind(&self) -> &'static str {
        RESULT_KIND
    }
}

crate::workflow_node::impl_workflow_node!(ContinuousMarkCorrelationAnalysisNode<'_> => ContinuousMarkCorrelationResult);

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    mark_id: &'a str,
    radii_um: &'a [f64],
    normalization: MarkNormalization,
    permutations: usize,
    seed: u64,
    alpha: f64,
    limits: LimitsWire,
    logical_digest: String,
}

fn config_artifact(config: &ContinuousMarkCorrelationConfig) -> Result<ArtifactRef, NodeError> {
    let encoded = serde_json::to_vec(&ConfigArtifact {
        mark_id: config.mark_id().as_str(),
        radii_um: config.radii_um(),
        normalization: MarkNormalization::GlobalArithmeticMeanProduct,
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
        normalization: MarkNormalization,
        global_mark_mean: f64,
        global_mark_population_variance: f64,
        expected_random_label_correlation: f64,
        geometry: ContinuousMarkCorrelationGeometrySummary,
        configuration_digest: ContentDigest,
        limits: ContinuousMarkCorrelationLimits,
        curve: Vec<ContinuousMarkCorrelationPoint>,
        inference: ContinuousMarkCorrelationInferenceSummary,
    } for ContinuousMarkCorrelationResult,
    format "marklab.continuous-mark-correlation/1"
        else "unsupported continuous mark-correlation result format"
}

mirror! {
    PointWire {
        radius_um: f64,
        shell_lower_um: f64,
        status: ContinuousMarkCorrelationPointStatus,
        directed_pairs_in_shell: usize,
        mark_product_sum_in_shell: f64,
        correlation: Option<f64>,
        inference_eligible: bool,
        lower_correlation: Option<f64>,
        upper_correlation: Option<f64>,
    } for ContinuousMarkCorrelationPoint
}

stored_names! {
    ContinuousMarkCorrelationPointStatus else "invalid continuous mark-correlation point status" {
        Available => "available",
        NoPairsInShell => "no_pairs_in_shell",
    }
}

mirror! {
    InferenceWire {
        null_model: MarkNullModel,
        permutation_unit: MarkPermutationUnit,
        #[serde(with = "crate::result_vocabulary::AlternativeWire")]
        alternative: marklab_cohort::InferenceAlternative,
        multiplicity: MultiplicityCorrection,
        correlation: Option<ContinuousMarkCorrelationComponentInference>,
        permutations_requested: usize,
        seed: u64,
        alpha: f64,
        permutation_pair_evaluations: usize,
    } for ContinuousMarkCorrelationInferenceSummary
}

fn validate_result(result: &ContinuousMarkCorrelationResult) -> io::Result<()> {
    if result.mark_id.as_str() != "nucleus_area_um2"
        || result.unit != "square_micrometer"
        || result.normalization != MarkNormalization::GlobalArithmeticMeanProduct
        || !result.global_mark_mean.is_finite()
        || result.global_mark_mean <= 0.0
        || !result.global_mark_population_variance.is_finite()
        || result.global_mark_population_variance <= 0.0
        || !result.expected_random_label_correlation.is_finite()
        || result.expected_random_label_correlation <= 0.0
        || result.expected_random_label_correlation > 1.0
        || result.geometry.point_count < 2
        || result.geometry.directed_pair_count > result.limits.maximum_directed_pairs
        || result.geometry.edge_correction != EdgeCorrection::StandardBorderReducedSample
        || result.geometry.estimated_storage_bytes > result.limits.maximum_retained_bytes
        || result.curve.is_empty()
        || result.curve.len() > result.limits.maximum_radii
        || result.inference.permutations_requested == 0
        || result.inference.permutation_pair_evaluations
            > result.limits.maximum_permutation_pair_evaluations
        || result.inference.null_model != MarkNullModel::RandomLabeling
        || result.inference.permutation_unit != MarkPermutationUnit::CompleteContinuousMarkRow
        || result.inference.alternative != marklab_cohort::InferenceAlternative::TwoSided
        || result.inference.multiplicity != MultiplicityCorrection::SingleCorrelationErlFamily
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
    {
        return Err(invalid(
            "invalid continuous mark-correlation result metadata",
        ));
    }
    let normalization = result.global_mark_mean * result.global_mark_mean;
    let mut previous = 0.0;
    let mut eligible = 0;
    for point in &result.curve {
        if !point.radius_um.is_finite()
            || point.radius_um <= previous
            || point.shell_lower_um.to_bits() != previous.to_bits()
            || !point.mark_product_sum_in_shell.is_finite()
            || point.mark_product_sum_in_shell < 0.0
        {
            return Err(invalid(
                "invalid continuous mark-correlation curve identity",
            ));
        }
        previous = point.radius_um;
        match point.status {
            ContinuousMarkCorrelationPointStatus::Available => {
                let Some(correlation) = point.correlation else {
                    return Err(invalid("available continuous correlation lacks a value"));
                };
                if point.directed_pairs_in_shell == 0
                    || !correlation.is_finite()
                    || correlation < 0.0
                    || !nearly_equal(
                        correlation,
                        point.mark_product_sum_in_shell
                            / point.directed_pairs_in_shell as f64
                            / normalization,
                    )
                {
                    return Err(invalid(
                        "invalid normalized continuous correlation identity",
                    ));
                }
            }
            ContinuousMarkCorrelationPointStatus::NoPairsInShell => {
                if point.directed_pairs_in_shell != 0
                    || point.mark_product_sum_in_shell != 0.0
                    || point.correlation.is_some()
                {
                    return Err(invalid(
                        "empty continuous correlation shell contains a value",
                    ));
                }
            }
        }
        eligible += validate_envelope(point)?;
    }
    validate_component(
        result.inference.correlation.as_ref(),
        eligible,
        result.inference.permutations_requested,
    )
}

fn validate_envelope(point: &ContinuousMarkCorrelationPoint) -> io::Result<usize> {
    if point.inference_eligible {
        if point.correlation.is_none()
            || !point.lower_correlation.is_some_and(nonnegative_finite)
            || !point.upper_correlation.is_some_and(nonnegative_finite)
            || point.lower_correlation > point.upper_correlation
        {
            return Err(invalid("invalid continuous mark-correlation envelope"));
        }
        Ok(1)
    } else if point.lower_correlation.is_some() || point.upper_correlation.is_some() {
        Err(invalid(
            "ineligible continuous correlation radius contains an envelope",
        ))
    } else {
        Ok(0)
    }
}

fn validate_component(
    value: Option<&ContinuousMarkCorrelationComponentInference>,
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
        _ => Err(invalid("invalid continuous mark-correlation inference")),
    }
}

fn nonnegative_finite(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}
