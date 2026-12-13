use crate::edge_corrected::document::{self, valid_digest, Analysis, Limits, Point, Statistic};
use crate::result_vocabulary::{
    ArcMeasureOwner, DuplicatePointPolicy, EdgeCorrection, PairTraversal, SpatialExecutionMode,
};
use serde::{Deserialize, Serialize};

use crate::{
    errors::{MarklabError, Result},
    spatial::{
        IsotropicPairCorrelationConfig, IsotropicPairCorrelationResult, IsotropicWorkflowIdentity,
        PairCorrelationKernel,
    },
};

use super::analysis::isotropic_pair_correlation_configuration_digest;

/// Stable standalone format identifier.
pub const ISOTROPIC_PAIR_CORRELATION_FORMAT: &str = "marklab.isotropic_pair_correlation";
/// Current standalone format version.
pub const ISOTROPIC_PAIR_CORRELATION_FORMAT_VERSION: &str = "1";

/// Strict standalone document for exact isotropic homogeneous g.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IsotropicPairCorrelationResultDocument {
    format: String,
    format_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    workflow: Option<IsotropicWorkflowIdentity>,
    analysis: IsotropicPairCorrelationResult,
}

impl IsotropicPairCorrelationResultDocument {
    /// Wrap and semantically validate a typed result.
    pub fn new(analysis: IsotropicPairCorrelationResult) -> Result<Self> {
        let document = Self {
            format: ISOTROPIC_PAIR_CORRELATION_FORMAT.into(),
            format_version: ISOTROPIC_PAIR_CORRELATION_FORMAT_VERSION.into(),
            workflow: None,
            analysis,
        };
        document.validate()?;
        Ok(document)
    }
    /// Decode and semantically validate strict version-one JSON.
    pub fn from_json(text: &str) -> Result<Self> {
        document::decode(text, "isotropic pair-correlation", Self::validate)
    }
    /// Borrow the typed analysis.
    pub fn analysis(&self) -> &IsotropicPairCorrelationResult {
        &self.analysis
    }
    /// Consume the document and return the typed analysis.
    pub fn into_analysis(self) -> IsotropicPairCorrelationResult {
        self.analysis
    }
    /// Attach exact durable workflow identity.
    pub fn with_workflow_identity(mut self, workflow: IsotropicWorkflowIdentity) -> Result<Self> {
        self.workflow = Some(workflow);
        self.validate()?;
        Ok(self)
    }
    /// Borrow durable workflow identity when present.
    pub fn workflow(&self) -> Option<&IsotropicWorkflowIdentity> {
        self.workflow.as_ref()
    }
    /// Encode deterministic human-readable JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        self.validate()?;
        document::stable_pretty_json(self, "isotropic g", "isotropic g")
    }

    fn validate(&self) -> Result<()> {
        document::validate_header(
            (&self.format, &self.format_version),
            (
                ISOTROPIC_PAIR_CORRELATION_FORMAT,
                ISOTROPIC_PAIR_CORRELATION_FORMAT_VERSION,
            ),
            self.workflow.as_ref().map(|workflow| {
                (
                    workflow.cache_key.as_str(),
                    workflow.output_artifact_digest.as_str(),
                    workflow.output_artifact_bytes,
                )
            }),
            "format differs",
            "workflow identity invalid",
        )?;
        validate_analysis(&self.analysis)
    }
}

fn validate_analysis(analysis: &IsotropicPairCorrelationResult) -> Result<()> {
    let geometry = &analysis.geometry;
    let configuration = &analysis.configuration;
    let limits = configuration.limits;
    let null = &analysis.null_design;
    if analysis.correction != EdgeCorrection::Isotropic
        || analysis.kernel != PairCorrelationKernel::Epanechnikov
        || !analysis.bandwidth_um.is_finite()
        || analysis.bandwidth_um <= 0.0
        || analysis.randomization_unit
            != crate::spatial::ClassicalRandomizationUnit::WholeLocationPattern
        || !valid_digest(&geometry.logical_digest)
        || geometry.execution_mode != SpatialExecutionMode::Exact
        || geometry.duplicate_policy != DuplicatePointPolicy::Reject
        || geometry.visible_arc_owner != ArcMeasureOwner::ObservationWindow2dSegmentCirclePartition
        || geometry.pair_traversal
            != PairTraversal::ExactStreamingUnorderedCompactSupportPairsWithTwoDirectedArcWeights
        || configuration.radius_count != analysis.curve.len()
        || !valid_digest(&configuration.logical_digest)
    {
        return schema("isotropic estimator identity or configuration is invalid");
    }
    document::validate_analysis(
        Analysis {
            limits: Limits::Isotropic(limits),
            statistic: Statistic::PairCorrelation {
                bandwidth: analysis.bandwidth_um,
            },
            window: &analysis.window,
            null,
            inference: analysis.inference.as_ref(),
            point_count: geometry.point_count,
            maximum_radius: geometry.maximum_query_radius_um,
            observed_pairs: geometry.observed_pair_visits,
            total_pairs: geometry.total_pair_visits,
            observed_evaluations: geometry.observed_visible_arc_evaluations,
            total_evaluations: geometry.total_visible_arc_evaluations,
            total_work: geometry.total_arc_segment_tests,
            auxiliary_work: geometry.total_arc_membership_queries,
            maximum_angles: geometry.maximum_boundary_intersection_angles,
            csr_draws: analysis.csr_candidate_draws,
            curve_count: analysis.curve.len(),
            estimated_storage_bytes: geometry.estimated_storage_bytes,
        },
        analysis.curve.iter().map(|point| Point {
            radius: point.radius_um,
            pairs: point.directed_pairs_in_support,
            evaluations: point.visible_arc_evaluations,
            measure: point.visible_arc_fraction_sum,
            weight: point.inverse_visible_arc_weighted_kernel_sum,
            value: point.g,
            l: None,
            theoretical: point.theoretical_g,
            theoretical_l: 0.0,
            lower: point.lower_g,
            upper: point.upper_g,
            status: Some(point.status),
            eligible: point.inference_eligible,
        }),
    )?;
    let config = IsotropicPairCorrelationConfig::new(
        analysis.curve.iter().map(|point| point.radius_um).collect(),
        analysis.bandwidth_um,
        null.simulations,
        null.seed,
        null.alpha,
        limits,
    )
    .map_err(|error| MarklabError::Schema(error.to_string()))?;
    if configuration.logical_digest
        != isotropic_pair_correlation_configuration_digest(&config).to_string()
    {
        return schema("isotropic configuration digest differs");
    }
    Ok(())
}

fn schema<T>(reason: &str) -> Result<T> {
    Err(MarklabError::Schema(reason.into()))
}
