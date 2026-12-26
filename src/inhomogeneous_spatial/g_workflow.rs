use crate::result_vocabulary::{EdgeCorrection, InhomogeneousNullModel, SpatialRandomizationUnit};
use crate::workflow_codec::invalid;
use crate::workflow_node::{adapter_identity, json_artifact, NodeAnalysis, NodeKind, TypedNode};
use std::{borrow::Cow, io};

use marklab_project::{ArtifactRef, MarklabProject};
use marklab_workflow::{NodeError, NodeId, NodeSpec};
use serde::Serialize;

use crate::{
    marked_workflow::pattern_artifact,
    spatial::{PairCorrelationKernel, PairCorrelationPointStatus},
    ObservationWindow2D, Pattern,
};

use super::{
    analyze_inhomogeneous_pair_correlation,
    codec::{validate_inference, validate_intensity_summary},
    g::g_configuration_digest,
    workflow::window_artifact,
    InhomogeneousPairCorrelationConfig, InhomogeneousPairCorrelationPoint,
    InhomogeneousPairCorrelationResult, InhomogeneousSpatialInference, InhomogeneousSpatialLimits,
};

const NODE_KIND: &str = "inhomogeneous_pair_correlation";
const CONFIG_KIND: &str =
    "application/vnd.marklab.inhomogeneous-pair-correlation-config+json;version=1";
const RESULT_KIND: &str =
    "application/vnd.marklab.inhomogeneous-pair-correlation-result+json;version=1";
const POLICY: &[u8] = b"serial;gaussian-2d;leave-one-out-n-over-n-minus-one;cell-centred-window-quadrature;epanechnikov;standard-border-radius-plus-pair-bandwidth-inverse-intensity-ratio;fixed-gridded-inhomogeneous-binomial;erl";

pub struct InhomogeneousPairCorrelationAnalysisNode<'a> {
    node: TypedNode<InhomogeneousPairCorrelationAnalysis<'a>>,
}

struct InhomogeneousPairCorrelationAnalysis<'a> {
    pattern: &'a Pattern,
    window: &'a ObservationWindow2D,
    config: &'a InhomogeneousPairCorrelationConfig,
}

impl<'a> InhomogeneousPairCorrelationAnalysisNode<'a> {
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        pattern: &'a Pattern,
        window: &'a ObservationWindow2D,
        config: &'a InhomogeneousPairCorrelationConfig,
    ) -> Result<Self, NodeError> {
        let pattern_ref = pattern_artifact(pattern)?;
        let window_ref = window_artifact(window)?;
        let config_ref = config_artifact(config)?;
        let configuration_digest = config_ref.digest();
        let execution_policy = match config.intensity_config().cross_fit_folds() {
            Some(folds) => Cow::Owned(format!("serial;gaussian-2d;balanced-cell-id-rank-{folds}-fold;cell-centred-window-quadrature;epanechnikov;standard-border-radius-plus-pair-bandwidth-inverse-intensity-ratio;fixed-gridded-inhomogeneous-binomial;erl").into_bytes()),
            None => Cow::Borrowed(POLICY),
        };
        let analysis = InhomogeneousPairCorrelationAnalysis {
            pattern,
            window,
            config,
        };
        let node = TypedNode::register(
            project,
            id,
            NodeKind {
                kind: NODE_KIND,
                version: 1,
                execution_policy,
            },
            analysis,
            [pattern_ref, window_ref, config_ref],
            configuration_digest,
            adapter_identity("inhomogeneous-pair-correlation-node-v4"),
        )?;
        Ok(Self { node })
    }

    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl NodeAnalysis for InhomogeneousPairCorrelationAnalysis<'_> {
    type Output = InhomogeneousPairCorrelationResult;
    type Inputs = [ArtifactRef; 3];

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        let current = [
            pattern_artifact(self.pattern)?,
            window_artifact(self.window)?,
            config_artifact(self.config)?,
        ];
        crate::workflow_node::verify_inputs(inputs, current)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        analyze_inhomogeneous_pair_correlation(self.pattern, self.window, self.config)
            .map_err(NodeError::execution)
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        encode_pair_correlation_result(output, self.pattern, self.window, self.config)
            .map_err(NodeError::encoding)
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let output = crate::exact_float_json::decode(bytes).map_err(NodeError::decode)?;
        validate(&output, self.pattern, self.window, self.config).map_err(NodeError::decode)?;
        Ok(output)
    }

    fn output_kind(&self) -> &'static str {
        RESULT_KIND
    }
}

crate::workflow_node::impl_workflow_node!(InhomogeneousPairCorrelationAnalysisNode<'_> => InhomogeneousPairCorrelationResult);

pub(crate) fn encode_pair_correlation_result(
    output: &InhomogeneousPairCorrelationResult,
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &InhomogeneousPairCorrelationConfig,
) -> io::Result<Box<[u8]>> {
    validate(output, pattern, window, config)?;
    crate::exact_float_json::encode(output)
}

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    radii_um: &'a [f64],
    intensity_bandwidth_um: f64,
    pair_bandwidth_um: f64,
    integration_grid: [usize; 2],
    simulations: usize,
    seed: u64,
    alpha: f64,
    minimum_intensity_per_um2: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    cross_fit_folds: Option<usize>,
    limits: InhomogeneousSpatialLimits,
    logical_digest: String,
}

fn config_artifact(config: &InhomogeneousPairCorrelationConfig) -> Result<ArtifactRef, NodeError> {
    let intensity = config.intensity_config();
    json_artifact(
        CONFIG_KIND,
        &ConfigArtifact {
            radii_um: intensity.radii_um(),
            intensity_bandwidth_um: intensity.bandwidth_um(),
            pair_bandwidth_um: config.pair_bandwidth_um(),
            integration_grid: intensity.integration_grid(),
            simulations: intensity.simulations(),
            seed: intensity.seed(),
            alpha: intensity.alpha(),
            minimum_intensity_per_um2: intensity.minimum_intensity_per_um2(),
            cross_fit_folds: intensity.cross_fit_folds(),
            limits: intensity.limits(),
            logical_digest: g_configuration_digest(config).to_string(),
        },
    )
}

fn validate(
    result: &InhomogeneousPairCorrelationResult,
    pattern: &Pattern,
    window: &ObservationWindow2D,
    config: &InhomogeneousPairCorrelationConfig,
) -> io::Result<()> {
    let intensity = config.intensity_config();
    let descriptor = window.descriptor();
    if result.case_id != pattern.meta.case_id
        || result.timepoint != pattern.meta.timepoint
        || result.window.logical_digest != descriptor.logical_digest.to_string()
        || result.window.area_um2.to_bits() != descriptor.area_um2.to_bits()
        || result.kernel != PairCorrelationKernel::Epanechnikov
        || result.pair_bandwidth_um.to_bits() != config.pair_bandwidth_um().to_bits()
        || result.intensity_bandwidth_um.to_bits() != intensity.bandwidth_um().to_bits()
        || result.edge_correction
            != EdgeCorrection::StandardBorderRadiusPlusPairBandwidthInverseIntensityRatio
        || result.configuration_digest != g_configuration_digest(config).to_string()
        || result.limits != intensity.limits()
        || result.estimated_storage_bytes > intensity.limits().maximum_retained_bytes
        || result.observed_pair_visits > result.total_pair_visits
        || result.total_pair_visits > intensity.limits().maximum_pair_visits
        || result.intensity_evaluations > intensity.limits().maximum_intensity_evaluations
        || result.curve.len() != intensity.radii_um().len()
        || result.inference.null_model != InhomogeneousNullModel::FixedGriddedInhomogeneousBinomial
        || result.inference.randomization_unit
            != SpatialRandomizationUnit::WholeLocationPatternConditionedOnCount
        || result.inference.simulations_completed != intensity.simulations()
        || result.inference.seed != intensity.seed()
        || result.inference.alpha.to_bits() != intensity.alpha().to_bits()
        || result.inference.null_draws > intensity.limits().maximum_null_draws
    {
        return Err(invalid("result does not match its cache-bound request"));
    }
    validate_intensity_summary(&result.intensity, pattern, window, intensity)?;
    validate_g_curve(&result.curve, &result.inference, intensity.radii_um())
}

pub(super) fn validate_g_curve(
    curve: &[InhomogeneousPairCorrelationPoint],
    inference: &InhomogeneousSpatialInference,
    radii_um: &[f64],
) -> io::Result<()> {
    for (point, radius) in curve.iter().zip(radii_um) {
        let status_consistent = match point.status {
            PairCorrelationPointStatus::Available => {
                point.eligible_centers > 0
                    && point.directed_pairs_in_support > 0
                    && point.inverse_intensity_kernel_sum > 0.0
                    && point.eligible_center_inverse_intensity_sum > 0.0
                    && point.g.is_some()
            }
            PairCorrelationPointStatus::NoEligibleCenters => {
                point.eligible_centers == 0
                    && point.directed_pairs_in_support == 0
                    && point.inverse_intensity_kernel_sum.to_bits() == 0.0_f64.to_bits()
                    && point.eligible_center_inverse_intensity_sum.to_bits() == 0.0_f64.to_bits()
                    && point.g.is_none()
            }
            PairCorrelationPointStatus::NoPairsInKernelSupport => {
                point.eligible_centers > 0
                    && point.directed_pairs_in_support == 0
                    && point.inverse_intensity_kernel_sum.to_bits() == 0.0_f64.to_bits()
                    && point.eligible_center_inverse_intensity_sum > 0.0
                    && point.g.is_none_or(|value| value == 0.0)
            }
        };
        if !status_consistent
            || point.radius_um.to_bits() != radius.to_bits()
            || !point.inverse_intensity_kernel_sum.is_finite()
            || !point.eligible_center_inverse_intensity_sum.is_finite()
            || point
                .g
                .is_some_and(|value| !value.is_finite() || value < 0.0)
            || point.theoretical_g.to_bits() != 1.0_f64.to_bits()
            || point.lower_g.is_some_and(|value| !value.is_finite())
            || point.upper_g.is_some_and(|value| !value.is_finite())
            || point.lower_g.is_some() != point.upper_g.is_some()
            || point.inference_eligible != (point.lower_g.is_some() && point.upper_g.is_some())
        {
            return Err(invalid(
                "inhomogeneous g curve is inconsistent or non-finite",
            ));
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
