use crate::result_vocabulary::{
    EdgeCorrection, MarkNormalization, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
};
use crate::workflow_codec::{invalid, nearly_equal};
use crate::workflow_node::{
    json_artifact, nonnegative_finite, radii_match, validate_envelope, window_matches, MarkCurve,
    MarkCurveEstimator, NodeKind, TypedNode,
};
use std::io;

use marklab_data::{CoordinateFrameId, MeasurementStatus};
use marklab_project::{ArtifactRef, ContentDigest, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::mark_curve_wire::{mirror, stored_names, validate_component, LimitsWire, Stored};
use crate::{
    continuous_mark_correlation::{configuration_digest, mark_statistics},
    marks::{
        ContinuousMarkCorrelationComponentInference, ContinuousMarkCorrelationConfig,
        ContinuousMarkCorrelationGeometrySummary, ContinuousMarkCorrelationInferenceSummary,
        ContinuousMarkCorrelationLimits, ContinuousMarkCorrelationPoint,
        ContinuousMarkCorrelationPointStatus, ContinuousMarkCorrelationResult,
        DeclaredScalarPatternInput, MarkTable, ScalarMarkId,
    },
    spatial::ClassicalWindowSummary,
    spatial_config::resolvable_inference,
    ObservationWindow2D,
};

const NODE_KIND: &str = "continuous_mark_correlation";
const CONFIG_KIND: &str =
    "application/vnd.marklab.continuous-mark-correlation-config+json;version=1";
const RESULT_KIND: &str =
    "application/vnd.marklab.continuous-mark-correlation-result+json;version=2";
const EXECUTION_POLICY: &[u8] = b"serial;exact-rstar;retained-directed-pairs;standard-border;global-arithmetic-mean-product;complete-continuous-row-random-labeling;erl";
const IMPLEMENTATION: &str = "continuous-mark-correlation-analysis-node-v3";

pub struct ContinuousMarkCorrelationAnalysisNode<'a> {
    node: TypedNode<MarkCurve<'a, ContinuousMarkCorrelationConfig>>,
}

impl<'a> ContinuousMarkCorrelationAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a ContinuousMarkCorrelationConfig,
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

impl MarkCurveEstimator for MarkCurve<'_, ContinuousMarkCorrelationConfig> {
    type Curve = ContinuousMarkCorrelationResult;
    const KIND: NodeKind = NodeKind::fixed(NODE_KIND, 1, EXECUTION_POLICY);
    const IMPLEMENTATION: &'static str = IMPLEMENTATION;
    const RESULT_KIND: &'static str = RESULT_KIND;

    fn config_artifact(&self) -> Result<ArtifactRef, NodeError> {
        config_artifact(self.config)
    }

    fn analyze(&self) -> Result<Self::Curve, NodeError> {
        crate::marks::continuous_mark_correlation(self.input, self.window, self.config)
            .map_err(NodeError::execution)
    }

    fn validate(result: &Self::Curve) -> io::Result<()> {
        validate_result(result)
    }

    fn validate_binding(&self, table: &MarkTable, result: &Self::Curve) -> Result<(), NodeError> {
        let marks = table
            .continuous_values(self.config.mark_id())
            .ok_or_else(|| NodeError::decode(invalid("cache-bound continuous mark is absent")))?;
        let (mean, variance, expected) = mark_statistics(marks).map_err(NodeError::decode)?;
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
            || !window_matches(&result.window, self.window)
            || !radii_match(
                result.curve.iter().map(|point| point.radius_um),
                self.config.radii_um(),
            )
        {
            return Err(NodeError::decode(invalid(
                "decoded continuous mark-correlation result does not match its cache-bound request",
            )));
        }
        Ok(())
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
    json_artifact(
        CONFIG_KIND,
        &ConfigArtifact {
            mark_id: config.mark_id().as_str(),
            radii_um: config.radii_um(),
            normalization: MarkNormalization::GlobalArithmeticMeanProduct,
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
        || result.inference.permutation_pair_evaluations
            > result.limits.maximum_permutation_pair_evaluations
        || result.inference.null_model != MarkNullModel::RandomLabeling
        || result.inference.permutation_unit != MarkPermutationUnit::CompleteContinuousMarkRow
        || result.inference.alternative != marklab_cohort::InferenceAlternative::TwoSided
        || result.inference.multiplicity != MultiplicityCorrection::SingleCorrelationErlFamily
        || !resolvable_inference(
            result.inference.permutations_requested,
            result.inference.alpha,
        )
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
        eligible += validate_envelope(
            point.inference_eligible,
            point.correlation,
            [point.lower_correlation, point.upper_correlation],
            nonnegative_finite,
            "invalid continuous mark-correlation envelope",
            "ineligible continuous correlation radius contains an envelope",
        )?;
    }
    validate_component(
        result.inference.correlation.as_ref(),
        eligible,
        result.inference.permutations_requested,
        "invalid continuous mark-correlation inference",
    )
}
