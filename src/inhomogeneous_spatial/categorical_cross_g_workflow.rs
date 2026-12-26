use crate::result_vocabulary::{EdgeCorrection, InhomogeneousNullModel, SpatialRandomizationUnit};
use crate::workflow_codec::{invalid, invalid_owned};
use crate::workflow_node::{adapter_identity, json_artifact, NodeAnalysis, NodeKind, TypedNode};
use std::{borrow::Cow, io};

use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    common::level_code,
    cross_pair_correlation::input_artifacts,
    marks::{DeclaredScalarPatternInput, ScalarMarkId},
    scalar_mark::COMPARTMENT_MARK_ID,
    spatial::{PairCorrelationKernel, PairCorrelationPointStatus},
    ObservationWindow2D,
};

use super::{
    categorical_cross_g::{
        configuration_digest, inhomogeneous_categorical_cross_pair_correlation, matching_rows,
        subset_pattern,
    },
    codec::{validate_inference, validate_intensity_summary},
    InhomogeneousCategoricalCrossEdgeCorrection,
    InhomogeneousCategoricalCrossPairCorrelationConfig,
    InhomogeneousCategoricalCrossPairCorrelationPoint,
    InhomogeneousCategoricalCrossPairCorrelationResult, InhomogeneousSpatialInference,
    InhomogeneousSpatialLimits,
};

const NODE_KIND: &str = "inhomogeneous_categorical_cross_pair_correlation";
const CONFIG_KIND: &str =
    "application/vnd.marklab.inhomogeneous-categorical-cross-g-config+json;version=1";
const RESULT_KIND: &str =
    "application/vnd.marklab.inhomogeneous-categorical-cross-g-result+json;version=1";
const POLICY: &[u8] = b"serial;typed-categorical-rows;gaussian-2d-type-specific-leave-one-out;cell-centred-window-quadrature;epanechnikov;standard-border-radius-plus-pair-bandwidth-type-specific-inverse-intensity-ratio;independent-fixed-gridded-type-specific-inhomogeneous-binomial;erl";

pub struct InhomogeneousCategoricalCrossPairCorrelationAnalysisNode<'a> {
    node: TypedNode<InhomogeneousCategoricalCrossPairCorrelationAnalysis<'a>>,
}

struct InhomogeneousCategoricalCrossPairCorrelationAnalysis<'a> {
    input: &'a DeclaredScalarPatternInput<'a>,
    window: &'a ObservationWindow2D,
    config: &'a InhomogeneousCategoricalCrossPairCorrelationConfig,
}

impl<'a> InhomogeneousCategoricalCrossPairCorrelationAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a InhomogeneousCategoricalCrossPairCorrelationConfig,
    ) -> Result<Self, NodeError> {
        input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let inputs = input_artifacts(input, window, config_artifact(config)?)?;
        let configuration_digest = inputs[3].digest();
        let cross_fit = config.intensity_config().cross_fit_folds().map_or_else(
            || "type-specific-leave-one-out".to_owned(),
            |folds| format!("type-specific-balanced-cell-id-rank-{folds}-fold"),
        );
        let mut implementation_version = if config.intensity_config().cross_fit_folds().is_some() {
            "inhomogeneous-categorical-cross-g-node-v4"
        } else {
            "inhomogeneous-categorical-cross-g-node-v3"
        };
        let correction = edge_correction_name(config.edge_correction());
        if correction == "translation" {
            implementation_version = if config.intensity_config().cross_fit_folds().is_some() {
                "inhomogeneous-categorical-cross-g-node-v4-translation-rectangle-v2"
            } else {
                "inhomogeneous-categorical-cross-g-node-v3-translation-rectangle-v2"
            };
        }
        let execution_policy = if config.intensity_config().cross_fit_folds().is_some()
            || correction != "standard_border"
        {
            Cow::Owned(format!("serial;typed-categorical-rows;gaussian-2d-{cross_fit};cell-centred-window-quadrature;epanechnikov;{correction}-type-specific-inverse-intensity;independent-fixed-gridded-type-specific-inhomogeneous-binomial;erl").into_bytes())
        } else {
            Cow::Borrowed(POLICY)
        };
        let kind = NodeKind {
            kind: NODE_KIND,
            version: 1,
            execution_policy,
        };
        let analysis = InhomogeneousCategoricalCrossPairCorrelationAnalysis {
            input,
            window,
            config,
        };
        let node = TypedNode::register(
            project,
            id,
            kind,
            analysis,
            inputs,
            configuration_digest,
            adapter_identity(&format!(
                "{implementation_version};erl=finite-sample-v2;empty-kernel=zero"
            )),
        )?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl NodeAnalysis for InhomogeneousCategoricalCrossPairCorrelationAnalysis<'_> {
    type Output = InhomogeneousCategoricalCrossPairCorrelationResult;
    type Inputs = [ArtifactRef; 4];

    fn semantic_input_artifacts(&self) -> &[marklab_project::ArtifactId] {
        self.input.semantic_artifact_ids()
    }

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        let current = input_artifacts(self.input, self.window, config_artifact(self.config)?)?;
        crate::workflow_node::verify_inputs(inputs, current)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        inhomogeneous_categorical_cross_pair_correlation(self.input, self.window, self.config)
            .map_err(NodeError::execution)
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        encode_result(output, self.input, self.window, self.config).map_err(NodeError::encoding)
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let output = crate::exact_float_json::decode(bytes).map_err(NodeError::decode)?;
        validate(&output, self.input, self.window, self.config).map_err(NodeError::decode)?;
        Ok(output)
    }

    fn output_kind(&self) -> &'static str {
        RESULT_KIND
    }
}

crate::workflow_node::impl_workflow_node!(InhomogeneousCategoricalCrossPairCorrelationAnalysisNode<'_> => InhomogeneousCategoricalCrossPairCorrelationResult);

pub(crate) fn encode_result(
    output: &InhomogeneousCategoricalCrossPairCorrelationResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &InhomogeneousCategoricalCrossPairCorrelationConfig,
) -> io::Result<Box<[u8]>> {
    validate(output, input, window, config)?;
    crate::exact_float_json::encode(output)
}

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    radii_um: &'a [f64],
    intensity_bandwidth_um: f64,
    pair_bandwidth_um: f64,
    source_level: &'a str,
    target_level: &'a str,
    integration_grid: [usize; 2],
    simulations: usize,
    seed: u64,
    alpha: f64,
    minimum_intensity_per_um2: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    cross_fit_folds: Option<usize>,
    limits: InhomogeneousSpatialLimits,
    logical_digest: String,
    edge_correction: &'static str,
}

fn config_artifact(
    config: &InhomogeneousCategoricalCrossPairCorrelationConfig,
) -> Result<ArtifactRef, NodeError> {
    let intensity = config.intensity_config();
    json_artifact(
        CONFIG_KIND,
        &ConfigArtifact {
            radii_um: intensity.radii_um(),
            intensity_bandwidth_um: intensity.bandwidth_um(),
            pair_bandwidth_um: config.pair_bandwidth_um(),
            source_level: config.source_level(),
            target_level: config.target_level(),
            integration_grid: intensity.integration_grid(),
            simulations: intensity.simulations(),
            seed: intensity.seed(),
            alpha: intensity.alpha(),
            minimum_intensity_per_um2: intensity.minimum_intensity_per_um2(),
            cross_fit_folds: intensity.cross_fit_folds(),
            limits: intensity.limits(),
            logical_digest: configuration_digest(config).to_string(),
            edge_correction: edge_correction_name(config.edge_correction()),
        },
    )
}

fn validate(
    result: &InhomogeneousCategoricalCrossPairCorrelationResult,
    input: &DeclaredScalarPatternInput<'_>,
    window: &ObservationWindow2D,
    config: &InhomogeneousCategoricalCrossPairCorrelationConfig,
) -> io::Result<()> {
    let mark_id = ScalarMarkId::new(COMPARTMENT_MARK_ID).map_err(invalid_owned)?;
    let table = input
        .mark_table()
        .ok_or_else(|| invalid("typed MarkTable is absent"))?;
    let levels = table
        .categorical_levels(&mark_id)
        .ok_or_else(|| invalid("categorical levels are absent"))?;
    let codes = table
        .categorical_values(&mark_id)
        .ok_or_else(|| invalid("categorical values are absent"))?;
    let absent_level = || invalid("categorical level is absent");
    let source_code = level_code(levels, config.source_level()).ok_or_else(absent_level)?;
    let target_code = level_code(levels, config.target_level()).ok_or_else(absent_level)?;
    let source_rows = matching_rows(codes, source_code).map_err(invalid_owned)?;
    let target_rows = matching_rows(codes, target_code).map_err(invalid_owned)?;
    let source_pattern = subset_pattern(input.pattern(), &source_rows).map_err(invalid_owned)?;
    let target_pattern = subset_pattern(input.pattern(), &target_rows).map_err(invalid_owned)?;
    let intensity = config.intensity_config();
    let expected_status = table
        .measurement_status(&mark_id)
        .ok_or_else(|| invalid("measurement status is absent"))?;
    if result.mark_id != COMPARTMENT_MARK_ID
        || result.measurement_status != expected_status
        || result.coordinate_frame_id != input.coordinate_frame_id().as_str()
        || result.window.logical_digest != window.descriptor().logical_digest.to_string()
        || result.source_level != config.source_level()
        || result.target_level != config.target_level()
        || result.source_count != source_rows.len()
        || result.target_count != target_rows.len()
        || result.source_rows != source_rows
        || result.target_rows != target_rows
        || result.kernel != PairCorrelationKernel::Epanechnikov
        || result.pair_bandwidth_um.to_bits() != config.pair_bandwidth_um().to_bits()
        || result.intensity_bandwidth_um.to_bits() != intensity.bandwidth_um().to_bits()
        || result.edge_correction != expected_edge_correction(config.edge_correction())
        || result.configuration_digest != configuration_digest(config).to_string()
        || result.estimated_storage_bytes > intensity.limits().maximum_retained_bytes
        || result.observed_pair_visits > result.total_pair_visits
        || result.total_pair_visits > intensity.limits().maximum_pair_visits
        || result.intensity_evaluations > intensity.limits().maximum_intensity_evaluations
        || result.limits != intensity.limits()
        || result.curve.len() != intensity.radii_um().len()
        || !validate_edge_work(result, config.edge_correction())
        || result.inference.null_model
            != InhomogeneousNullModel::IndependentFixedGriddedTypeSpecificInhomogeneousBinomial
        || result.inference.randomization_unit
            != SpatialRandomizationUnit::IndependentSourceAndTargetLocationPatternsConditionedOnTypeCounts
        || result.inference.simulations_completed != intensity.simulations()
        || result.inference.seed != intensity.seed()
        || result.inference.alpha.to_bits() != intensity.alpha().to_bits()
        || result.inference.null_draws > intensity.limits().maximum_null_draws
    {
        return Err(invalid("result does not match its cache-bound request"));
    }
    validate_intensity_summary(&result.source_intensity, &source_pattern, window, intensity)?;
    validate_intensity_summary(&result.target_intensity, &target_pattern, window, intensity)?;
    validate_curve(
        &result.curve,
        &result.inference,
        intensity.radii_um(),
        config.edge_correction(),
    )
}

fn validate_curve(
    curve: &[InhomogeneousCategoricalCrossPairCorrelationPoint],
    inference: &InhomogeneousSpatialInference,
    radii: &[f64],
    correction: InhomogeneousCategoricalCrossEdgeCorrection,
) -> io::Result<()> {
    for (point, radius) in curve.iter().zip(radii) {
        let status_consistent = match point.status {
            PairCorrelationPointStatus::Available => {
                point.eligible_source_centers > 0
                    && point.directed_source_target_pairs_in_support > 0
                    && point.inverse_intensity_kernel_sum > 0.0
                    && point.eligible_source_inverse_intensity_sum > 0.0
                    && point.cross_g.is_some()
            }
            PairCorrelationPointStatus::NoEligibleCenters => {
                point.eligible_source_centers == 0
                    && point.directed_source_target_pairs_in_support == 0
                    && point.inverse_intensity_kernel_sum.to_bits() == 0.0_f64.to_bits()
                    && point.eligible_source_inverse_intensity_sum.to_bits() == 0.0_f64.to_bits()
                    && point.cross_g.is_none()
            }
            PairCorrelationPointStatus::NoPairsInKernelSupport => {
                point.eligible_source_centers > 0
                    && point.directed_source_target_pairs_in_support == 0
                    && point.inverse_intensity_kernel_sum.to_bits() == 0.0_f64.to_bits()
                    && point.eligible_source_inverse_intensity_sum > 0.0
                    && point.cross_g.is_none_or(|value| value == 0.0)
            }
        };
        if !status_consistent
            || point.radius_um.to_bits() != radius.to_bits()
            || !point.inverse_intensity_kernel_sum.is_finite()
            || !point.eligible_source_inverse_intensity_sum.is_finite()
            || point
                .cross_g
                .is_some_and(|value| !value.is_finite() || value < 0.0)
            || point.theoretical_cross_g.to_bits() != 1.0_f64.to_bits()
            || point.lower_cross_g.is_some_and(|value| !value.is_finite())
            || point.upper_cross_g.is_some_and(|value| !value.is_finite())
            || point
                .edge_measure_sum
                .is_some_and(|value| !value.is_finite() || value < 0.0)
            || match correction {
                InhomogeneousCategoricalCrossEdgeCorrection::StandardBorder => {
                    point.edge_measure_sum.is_some()
                }
                InhomogeneousCategoricalCrossEdgeCorrection::Translation(_)
                | InhomogeneousCategoricalCrossEdgeCorrection::Isotropic(_) => {
                    point.edge_measure_sum.is_none()
                }
            }
            || point.lower_cross_g.is_some() != point.upper_cross_g.is_some()
            || point.inference_eligible
                != (point.lower_cross_g.is_some() && point.upper_cross_g.is_some())
        {
            return Err(invalid("cross-g curve is inconsistent or non-finite"));
        }
    }
    validate_inference(
        inference,
        curve
            .iter()
            .filter(|point| point.inference_eligible)
            .count(),
    )
}

fn edge_correction_name(correction: InhomogeneousCategoricalCrossEdgeCorrection) -> &'static str {
    match correction {
        InhomogeneousCategoricalCrossEdgeCorrection::StandardBorder => "standard_border",
        InhomogeneousCategoricalCrossEdgeCorrection::Translation(_) => "translation",
        InhomogeneousCategoricalCrossEdgeCorrection::Isotropic(_) => "isotropic",
    }
}

fn expected_edge_correction(
    correction: InhomogeneousCategoricalCrossEdgeCorrection,
) -> EdgeCorrection {
    match correction {
        InhomogeneousCategoricalCrossEdgeCorrection::StandardBorder => {
            EdgeCorrection::StandardBorderRadiusPlusPairBandwidthTypeSpecificInverseIntensityRatio
        }
        InhomogeneousCategoricalCrossEdgeCorrection::Translation(_) => {
            EdgeCorrection::TranslationExactPolygonTypeSpecificInverseIntensity
        }
        InhomogeneousCategoricalCrossEdgeCorrection::Isotropic(_) => {
            EdgeCorrection::IsotropicVisibleArcTypeSpecificInverseIntensity
        }
    }
}

fn validate_edge_work(
    result: &InhomogeneousCategoricalCrossPairCorrelationResult,
    correction: InhomogeneousCategoricalCrossEdgeCorrection,
) -> bool {
    match (correction, result.edge_work.as_ref()) {
        (InhomogeneousCategoricalCrossEdgeCorrection::StandardBorder, None) => true,
        (InhomogeneousCategoricalCrossEdgeCorrection::Translation(limits), Some(work)) => {
            work.correction == EdgeCorrection::Translation
                && work.pair_visits <= limits.maximum_pair_visits
                && work.geometry_evaluations <= limits.maximum_overlap_evaluations
                && work.geometry_candidate_work <= limits.maximum_overlap_candidate_work
                && work.geometry_membership_queries == 0
                && work.maximum_geometry_output_size <= limits.maximum_overlap_output_vertices
        }
        (InhomogeneousCategoricalCrossEdgeCorrection::Isotropic(limits), Some(work)) => {
            work.correction == EdgeCorrection::Isotropic
                && work.pair_visits <= limits.maximum_pair_visits
                && work.geometry_evaluations <= limits.maximum_visible_arc_evaluations
                && work.geometry_candidate_work <= limits.maximum_arc_segment_tests
                && work.geometry_membership_queries <= limits.maximum_arc_membership_queries
        }
        _ => false,
    }
}
