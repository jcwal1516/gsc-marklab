use crate::result_vocabulary::{
    EdgeCorrection, MarkNullModel, MarkPermutationUnit, MultiplicityCorrection,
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
    categorical_pair::{configuration_digest, CategoricalPairConfig},
    marked_workflow::pattern_artifact,
    marks::{
        CategoricalPairComponentInference, CategoricalPairGeometrySummary,
        CategoricalPairInferenceSummary, CategoricalPairLimits, CategoricalPairPoint,
        CategoricalPairPointStatus, CategoricalPairResult, DeclaredScalarPatternInput,
        ScalarMarkId,
    },
    scalar_mark::COMPARTMENT_MARK_ID,
    spatial::ClassicalWindowSummary,
    ObservationWindow2D,
};

const NODE_KIND: &str = "categorical_mark_connection_cross_k";
const CONFIG_KIND: &str = "application/vnd.marklab.categorical-pair-config+json;version=1";
const RESULT_KIND: &str = "application/vnd.marklab.categorical-pair-result+json;version=3";
const EXECUTION_POLICY: &[u8] = b"serial;exact-rstar;retained-directed-pairs;standard-border-cross-k-l;complete-row-random-labeling;two-component-erl";
const IMPLEMENTATION: &str = "categorical-pair-analysis-node-v4";

/// Exact typed categorical pair workflow node with store-verified MarkTable provenance.
pub struct CategoricalPairAnalysisNode<'a> {
    node: TypedNode<CategoricalPairAnalysis<'a>>,
}

struct CategoricalPairAnalysis<'a> {
    input: &'a DeclaredScalarPatternInput<'a>,
    window: &'a ObservationWindow2D,
    config: &'a CategoricalPairConfig,
}

impl<'a> CategoricalPairAnalysisNode<'a> {
    /// Bind exact typed marks, physical window, level pair, null controls, and limits.
    pub fn new(
        project: &mut MarklabProject,
        id: NodeId,
        input: &'a DeclaredScalarPatternInput<'a>,
        window: &'a ObservationWindow2D,
        config: &'a CategoricalPairConfig,
    ) -> Result<Self, NodeError> {
        input
            .revalidate_project(project)
            .map_err(NodeError::input)?;
        let pattern = pattern_artifact(input.pattern())?;
        let declared = input.declared_artifact_ref().map_err(NodeError::input)?;
        let window_ref = window_artifact(window)?;
        let config_ref = config_artifact(config)?;
        let configuration_digest = config_ref.digest();
        let analysis = CategoricalPairAnalysis {
            input,
            window,
            config,
        };
        let node = TypedNode::register(
            project,
            id,
            NodeKind::fixed(NODE_KIND, 2, EXECUTION_POLICY),
            analysis,
            [pattern, declared, window_ref, config_ref],
            configuration_digest,
            adapter_identity(IMPLEMENTATION),
        )?;
        Ok(Self { node })
    }

    /// Return the exact versioned node specification.
    pub fn spec(&self) -> &NodeSpec {
        self.node.spec()
    }
}

impl NodeAnalysis for CategoricalPairAnalysis<'_> {
    type Output = CategoricalPairResult;
    type Inputs = [ArtifactRef; 4];

    fn semantic_input_artifacts(&self) -> &[marklab_project::ArtifactId] {
        self.input.semantic_artifact_ids()
    }

    fn verify_input_content(&self, inputs: &[ArtifactRef]) -> Result<(), NodeError> {
        let config = || config_artifact(self.config);
        crate::workflow_node::verify_declared_window_inputs(inputs, self.input, self.window, config)
    }

    fn execute(&self) -> Result<Self::Output, NodeError> {
        crate::marks::categorical_mark_connection_cross_k(self.input, self.window, self.config)
            .map_err(NodeError::execution)
    }

    fn encode_output(&self, output: &Self::Output) -> Result<Box<[u8]>, NodeError> {
        encode_result(output).map_err(NodeError::encoding)
    }

    fn decode_output(&self, bytes: &[u8]) -> Result<Self::Output, NodeError> {
        let wire: ResultWire = serde_json::from_slice(bytes).map_err(NodeError::decode)?;
        let result = CategoricalPairResult::load(wire).map_err(NodeError::decode)?;
        validate_result(&result).map_err(NodeError::decode)?;
        let table = self
            .input
            .mark_table()
            .ok_or_else(|| NodeError::decode(invalid("typed MarkTable is absent")))?;
        let mark_id = ScalarMarkId::new(COMPARTMENT_MARK_ID).map_err(NodeError::decode)?;
        let levels = table
            .categorical_levels(&mark_id)
            .ok_or_else(|| NodeError::decode(invalid("decoded categorical levels are absent")))?;
        let codes = table
            .categorical_values(&mark_id)
            .ok_or_else(|| NodeError::decode(invalid("decoded categorical values are absent")))?;
        let source_code = levels
            .iter()
            .position(|level| level == self.config.source_level())
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| NodeError::decode(invalid("cache-bound source level is absent")))?;
        let target_code = levels
            .iter()
            .position(|level| level == self.config.target_level())
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| NodeError::decode(invalid("cache-bound target level is absent")))?;
        let descriptor = self.window.descriptor();
        let expected_status = table
            .measurement_status(&result.mark_id)
            .ok_or_else(|| NodeError::decode(invalid("decoded categorical mark is absent")))?;
        let mismatch = if result.configuration_digest != configuration_digest(self.config) {
            Some("configuration digest")
        } else if result.source_level != self.config.source_level() {
            Some("source level")
        } else if result.target_level != self.config.target_level() {
            Some("target level")
        } else if result.limits != self.config.limits() {
            Some("resource limits")
        } else if result.inference.permutations_requested != self.config.permutations() {
            Some("permutation count")
        } else if result.inference.seed != self.config.seed() {
            Some("seed")
        } else if result.inference.alpha.to_bits() != self.config.alpha().to_bits() {
            Some("alpha")
        } else if result.coordinate_frame_id != *self.input.coordinate_frame_id() {
            Some("coordinate frame")
        } else if result.mark_id != mark_id {
            Some("mark identity")
        } else if result.measurement_status != expected_status {
            Some("measurement status")
        } else if result.source_count != codes.iter().filter(|code| **code == source_code).count() {
            Some("source count")
        } else if result.target_count != codes.iter().filter(|code| **code == target_code).count() {
            Some("target count")
        } else if result.geometry.point_count != self.input.pattern().len() {
            Some("point count")
        } else if result.window.logical_digest != descriptor.logical_digest.to_string() {
            Some("window digest")
        } else if !nearly_equal(result.window.area_um2, descriptor.area_um2) {
            Some("window area")
        } else if !nearly_equal(result.window.perimeter_um, descriptor.perimeter_um) {
            Some("window perimeter")
        } else if result.curve.len() != self.config.radii_um().len() {
            Some("radius count")
        } else if result
            .curve
            .iter()
            .zip(self.config.radii_um())
            .any(|(point, radius)| point.radius_um.to_bits() != radius.to_bits())
        {
            Some("radius axis")
        } else {
            None
        };
        if let Some(mismatch) = mismatch {
            return Err(NodeError::decode(invalid(format!(
                "decoded categorical pair {mismatch} does not match its cache-bound request"
            ))));
        }
        Ok(result)
    }

    fn output_kind(&self) -> &'static str {
        RESULT_KIND
    }
}

crate::workflow_node::impl_workflow_node!(CategoricalPairAnalysisNode<'_> => CategoricalPairResult);

pub(crate) fn encode_result(output: &CategoricalPairResult) -> io::Result<Box<[u8]>> {
    validate_result(output)?;
    serde_json::to_vec_pretty(&output.store())
        .map(Vec::into_boxed_slice)
        .map_err(io::Error::other)
}

#[derive(Serialize)]
struct ConfigArtifact<'a> {
    radii_um: &'a [f64],
    source_level: &'a str,
    target_level: &'a str,
    permutations: usize,
    seed: u64,
    alpha: f64,
    limits: LimitsWire,
    logical_digest: String,
}

fn config_artifact(config: &CategoricalPairConfig) -> Result<ArtifactRef, NodeError> {
    let encoded = serde_json::to_vec(&ConfigArtifact {
        radii_um: config.radii_um(),
        source_level: config.source_level(),
        target_level: config.target_level(),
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
        source_level: String,
        target_level: String,
        source_count: usize,
        target_count: usize,
        expected_random_label_connection: f64,
        geometry: CategoricalPairGeometrySummary,
        configuration_digest: ContentDigest,
        limits: CategoricalPairLimits,
        curve: Vec<CategoricalPairPoint>,
        inference: CategoricalPairInferenceSummary,
    } for CategoricalPairResult,
    format "marklab.categorical-pair/2" else "unsupported categorical pair result format"
}

mirror! {
    PointWire {
        radius_um: f64,
        shell_lower_um: f64,
        status: CategoricalPairPointStatus,
        eligible_source_centers: usize,
        directed_source_target_pairs: usize,
        directed_pairs_in_shell: usize,
        source_target_pairs_in_shell: usize,
        connection_probability: Option<f64>,
        cross_k: Option<f64>,
        cross_l: Option<f64>,
        theoretical_cross_k: f64,
        theoretical_cross_l: f64,
        connection_inference_eligible: bool,
        lower_connection: Option<f64>,
        upper_connection: Option<f64>,
        cross_k_inference_eligible: bool,
        lower_cross_k: Option<f64>,
        upper_cross_k: Option<f64>,
        lower_cross_l: Option<f64>,
        upper_cross_l: Option<f64>,
    } for CategoricalPairPoint
}

stored_names! {
    CategoricalPairPointStatus else "invalid categorical pair point status" {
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
        connection: Option<CategoricalPairComponentInference>,
        cross_k: Option<CategoricalPairComponentInference>,
        permutations_requested: usize,
        seed: u64,
        alpha: f64,
        permutation_pair_evaluations: usize,
    } for CategoricalPairInferenceSummary
}

fn validate_result(result: &CategoricalPairResult) -> io::Result<()> {
    if result.mark_id.as_str() != COMPARTMENT_MARK_ID
        || result.source_level == result.target_level
        || result.source_count == 0
        || result.target_count == 0
        || result.source_count.saturating_add(result.target_count) > result.geometry.point_count
        || result.geometry.point_count < result.source_count.max(result.target_count)
        || result.geometry.directed_pair_count > result.limits.maximum_directed_pairs
        || result.geometry.edge_correction != EdgeCorrection::StandardBorderReducedSample
        || result.geometry.estimated_storage_bytes > result.limits.maximum_retained_bytes
        || result.curve.is_empty()
        || result.curve.len() > result.limits.maximum_radii
        || result.inference.permutations_requested == 0
        || result.inference.permutation_pair_evaluations
            > result.limits.maximum_permutation_pair_evaluations
        || result.inference.null_model != MarkNullModel::RandomLabeling
        || result.inference.permutation_unit != MarkPermutationUnit::CompleteCategoricalRow
        || result.inference.alternative != marklab_cohort::InferenceAlternative::TwoSided
        || result.inference.multiplicity != MultiplicityCorrection::SeparateComponentwiseErlFamilies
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
        return Err(invalid("invalid categorical pair result metadata"));
    }
    let mut previous = 0.0;
    let mut connection_eligible = 0;
    let mut cross_k_eligible = 0;
    for point in &result.curve {
        if !point.radius_um.is_finite()
            || point.radius_um <= previous
            || point.shell_lower_um.to_bits() != previous.to_bits()
            || point.source_target_pairs_in_shell > point.directed_pairs_in_shell
            || point.directed_source_target_pairs > result.geometry.directed_pair_count
            || !nearly_equal(
                point.theoretical_cross_k,
                std::f64::consts::PI * point.radius_um.powi(2),
            )
            || !nearly_equal(point.theoretical_cross_l, point.radius_um)
        {
            return Err(invalid("invalid categorical pair curve identity"));
        }
        previous = point.radius_um;
        match point.status {
            CategoricalPairPointStatus::Available => {
                let Some(connection) = point.connection_probability else {
                    return Err(invalid("available connection lacks a value"));
                };
                if point.directed_pairs_in_shell == 0
                    || !nearly_equal(
                        connection,
                        point.source_target_pairs_in_shell as f64
                            / point.directed_pairs_in_shell as f64,
                    )
                {
                    return Err(invalid("invalid mark-connection identity"));
                }
            }
            CategoricalPairPointStatus::NoPairsInShell => {
                if point.directed_pairs_in_shell != 0 || point.connection_probability.is_some() {
                    return Err(invalid("empty connection shell contains a value"));
                }
            }
        }
        if let Some(cross_k) = point.cross_k {
            let Some(cross_l) = point.cross_l else {
                return Err(invalid("directed cross-L is missing with cross-K"));
            };
            if point.eligible_source_centers == 0 {
                return Err(invalid("directed cross-K has no eligible source"));
            }
            let denominator = point
                .eligible_source_centers
                .checked_mul(result.target_count)
                .ok_or_else(|| invalid("categorical pair count overflow"))?;
            let expected = result.window.area_um2 * point.directed_source_target_pairs as f64
                / denominator as f64;
            if !cross_k.is_finite()
                || cross_k < 0.0
                || !nearly_equal(cross_k, expected)
                || !cross_l.is_finite()
                || cross_l < 0.0
                || !nearly_equal(cross_l, (cross_k / std::f64::consts::PI).sqrt())
            {
                return Err(invalid("invalid directed cross-K/L value"));
            }
        } else if point.eligible_source_centers != 0 || point.cross_l.is_some() {
            return Err(invalid("directed cross-K/L availability is inconsistent"));
        }
        connection_eligible += validate_envelope(
            point.connection_inference_eligible,
            point.lower_connection,
            point.upper_connection,
            point.connection_probability,
        )?;
        cross_k_eligible += validate_envelope(
            point.cross_k_inference_eligible,
            point.lower_cross_k,
            point.upper_cross_k,
            point.cross_k,
        )?;
        match (
            point.cross_k_inference_eligible,
            point.lower_cross_k,
            point.upper_cross_k,
            point.lower_cross_l,
            point.upper_cross_l,
        ) {
            (true, Some(lower_k), Some(upper_k), Some(lower_l), Some(upper_l))
                if lower_k >= 0.0
                    && upper_k >= 0.0
                    && nearly_equal(lower_l, (lower_k / std::f64::consts::PI).sqrt())
                    && nearly_equal(upper_l, (upper_k / std::f64::consts::PI).sqrt()) => {}
            (false, None, None, None, None) => {}
            _ => return Err(invalid("invalid directed cross-L envelope")),
        }
    }
    let expected_connection_denominator = result
        .geometry
        .point_count
        .checked_mul(result.geometry.point_count.saturating_sub(1))
        .ok_or_else(|| invalid("categorical pair count overflow"))?;
    let expected_connection = result.source_count as f64 * result.target_count as f64
        / expected_connection_denominator as f64;
    if !nearly_equal(result.expected_random_label_connection, expected_connection) {
        return Err(invalid("invalid random-label connection expectation"));
    }
    validate_component(
        result.inference.connection.as_ref(),
        connection_eligible,
        result.inference.permutations_requested,
    )?;
    validate_component(
        result.inference.cross_k.as_ref(),
        cross_k_eligible,
        result.inference.permutations_requested,
    )?;
    Ok(())
}

fn validate_envelope(
    eligible: bool,
    lower: Option<f64>,
    upper: Option<f64>,
    observed: Option<f64>,
) -> io::Result<usize> {
    if eligible {
        if observed.is_none()
            || !lower.is_some_and(f64::is_finite)
            || !upper.is_some_and(f64::is_finite)
            || lower > upper
        {
            return Err(invalid("invalid categorical pair envelope"));
        }
        Ok(1)
    } else if lower.is_some() || upper.is_some() {
        Err(invalid(
            "ineligible categorical pair radius contains an envelope",
        ))
    } else {
        Ok(0)
    }
}

fn validate_component(
    value: Option<&CategoricalPairComponentInference>,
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
        _ => Err(invalid("invalid categorical pair component inference")),
    }
}
