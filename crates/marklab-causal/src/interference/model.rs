use marklab_core::backend::ClaimStatus;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

pub(super) const COMPILED_ASSUMPTIONS: [&str; 6] = [
    "treatment_precedes_outcome",
    "baseline_covariates_are_pre_treatment",
    "all_units_eligible",
    "interference_graph_prespecified",
    "assignment_randomized_independently_by_cluster",
    "fixed_outcomes_under_randomization_test_null",
];

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaselineCovariate {
    pub name: String,
    pub value: f64,
    pub measurement_time: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalUnit {
    pub unit_id: String,
    pub cluster_id: String,
    pub treatment: bool,
    pub treatment_time: f64,
    pub outcome: f64,
    pub outcome_time: f64,
    pub eligible: bool,
    pub baseline_covariates: Vec<BaselineCovariate>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InterferenceEdge {
    pub left_unit: String,
    pub right_unit: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterAssignment {
    pub cluster_id: String,
    pub treated_units: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointBinaryExposure {
    pub own_treated: bool,
    pub neighbor_any_treated: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RandomizedInterferenceSpec {
    pub design_provenance: String,
    pub graph_provenance: String,
    pub units: Vec<CausalUnit>,
    pub graph_edges: Vec<InterferenceEdge>,
    pub cluster_assignments: Vec<ClusterAssignment>,
    pub test_exposure_high: JointBinaryExposure,
    pub test_exposure_low: JointBinaryExposure,
    pub permutations: usize,
    pub seed: u64,
    pub maximum_assignment_states: u64,
    pub maximum_unit_assignment_evaluations: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ObservedUnitExposure {
    pub unit_id: String,
    pub own_treated: bool,
    pub neighbor_any_treated: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointExposureProbabilities {
    pub untreated_neighbor_untreated: f64,
    pub untreated_neighbor_treated: f64,
    pub treated_neighbor_untreated: f64,
    pub treated_neighbor_treated: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct UnitExposureProbabilities {
    pub unit_id: String,
    pub probabilities: JointExposureProbabilities,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExposureMeanEstimate {
    pub exposure: JointBinaryExposure,
    pub eligible_units: usize,
    pub observed_units: usize,
    pub ht_mean: Option<f64>,
    pub hajek_mean: Option<f64>,
    pub exact_fixed_outcome_ht_sd: Option<f64>,
    pub status: ExposureMeanStatus,
}

marklab_core::vocabulary_enum! {
    pub enum ExposureMeanStatus {
        Estimated => "estimated",
        HtOnlyNoObservedHajekDenominator => "ht_only_no_observed_hajek_denominator",
        UnavailableNoPositivity => "unavailable_no_positivity",
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExposureContrast {
    pub name: ExposureContrastName,
    pub high: JointBinaryExposure,
    pub low: JointBinaryExposure,
    pub estimate: Option<f64>,
    pub status: ExposureContrastStatus,
}

marklab_core::vocabulary_enum! {
    pub enum ExposureContrastName {
        DirectNeighborUntreated => "direct_neighbor_untreated",
        DirectNeighborTreated => "direct_neighbor_treated",
        SpilloverUntreated => "spillover_untreated",
        SpilloverTreated => "spillover_treated",
        TotalJoint => "total_joint",
    }
}

marklab_core::vocabulary_enum! {
    pub enum ExposureContrastStatus {
        Estimated => "estimated",
        UnavailableObservedExposureDenominator => "unavailable_observed_exposure_denominator",
    }
}

/// `remote = "Self"` derives inherent functions, which the trait impls below call.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, remote = "Self")]
pub struct InterferenceRandomizationResult {
    pub high: JointBinaryExposure,
    pub low: JointBinaryExposure,
    pub statistic: String,
    pub observed: f64,
    pub null_values: Vec<f64>,
    pub extreme_permutations: usize,
    pub p_value: f64,
    pub alternative: String,
}

impl Serialize for InterferenceRandomizationResult {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for InterferenceRandomizationResult {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let result = Self::deserialize(deserializer)?;
        if result.statistic != "horvitz_thompson_exposure_mean_difference"
            || result.alternative != "two_sided_inclusive_plus_one"
        {
            return Err(serde::de::Error::custom(
                "unexpected randomized-interference test identity",
            ));
        }
        Ok(result)
    }
}

/// `remote = "Self"` derives inherent functions, which the trait impls below call.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, remote = "Self")]
pub struct RandomizedInterferenceResult {
    pub format: String,
    pub version: u32,
    pub analysis_level: String,
    pub null_family: String,
    pub randomization_unit: String,
    pub unit_count: usize,
    pub cluster_count: usize,
    pub design_provenance: String,
    pub graph_provenance: String,
    pub assignment_mechanism: String,
    pub exposure_mapping: String,
    pub compiled_assumptions: Vec<String>,
    pub assignment_states: u64,
    pub observed_exposures: Vec<ObservedUnitExposure>,
    pub exposure_probabilities: Vec<UnitExposureProbabilities>,
    pub exposure_means: Vec<ExposureMeanEstimate>,
    pub contrasts: Vec<ExposureContrast>,
    pub randomization_test: InterferenceRandomizationResult,
    pub unit_assignment_evaluations: u64,
    pub random_seed_namespace: String,
    pub claim_status: ClaimStatus,
}

impl Serialize for RandomizedInterferenceResult {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for RandomizedInterferenceResult {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let result = Self::deserialize(deserializer)?;
        if result.format != "marklab.randomized_binary_interference"
            || result.analysis_level != "clustered_units"
            || result.null_family != "randomized_interference_fixed_outcomes"
            || result.randomization_unit != "complete_cluster_assignment_state"
            || result.assignment_mechanism != "complete_randomization_within_cluster"
            || result.exposure_mapping != "binary_any_treated_neighbor"
            || result.compiled_assumptions != COMPILED_ASSUMPTIONS
            || result.random_seed_namespace != "randomized_binary_interference_v1_chacha20"
            || result.claim_status != ClaimStatus::RandomizedDesignMechanicsOnly
        {
            return Err(serde::de::Error::custom(
                "unexpected randomized-interference result identity",
            ));
        }
        Ok(result)
    }
}

#[derive(Debug, Error)]
pub enum CausalError {
    #[error("invalid causal design: {0}")]
    Invalid(String),
    #[error("causal-design resource limit exceeded: {0}")]
    Resource(String),
    #[error("causal-design numerical failure: {0}")]
    Numerical(String),
}
