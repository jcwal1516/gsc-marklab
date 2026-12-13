use std::path::PathBuf;

use marklab_cohort::{
    BlockedEnergyDistanceResult, BlockedFunctionalPermutationResult, BlockedMmdPermutationResult,
    EnergyDistanceResult, EnergyMetric, FunctionalPermutationResult, InferenceNullFamily,
    InferencePermutationUnit, MaxTPermutationResult, MmdEstimator, MmdKernel, MmdPermutationResult,
    PairedMaxTPermutationResult, PairedPatientPermutationResult, PatientPermutationResult,
};
use serde::{Deserialize, Serialize};

use super::{CliAlternative, CliFunctionalStatistic};

#[derive(Debug, Serialize)]
pub(super) struct PermutationOutput {
    format: &'static str,
    version: u32,
    input: PathBuf,
    design: DesignSummary,
    patients: PatientSummary,
    groups: GroupSummaries,
    effect_group_a_minus_group_b: f64,
    studentized_statistic: f64,
    p_value: f64,
    permutations: usize,
    seed: u64,
    alternative: CliAlternative,
}

impl PermutationOutput {
    pub(super) fn from_result(
        input: PathBuf,
        alternative: CliAlternative,
        result: PatientPermutationResult,
    ) -> Self {
        Self {
            format: "marklab.cohort_permutation",
            version: 1,
            input,
            design: DesignSummary {
                randomization_unit: "patient",
                blocked: result.blocked,
                block_count: result.block_count,
            },
            patients: PatientSummary {
                total: result.patient_count,
            },
            groups: GroupSummaries {
                group_a: GroupSummary {
                    label: result.group_a.label,
                    patient_count: result.group_a.patient_count,
                    mean: result.group_a.mean,
                },
                group_b: GroupSummary {
                    label: result.group_b.label,
                    patient_count: result.group_b.patient_count,
                    mean: result.group_b.mean,
                },
            },
            effect_group_a_minus_group_b: result.effect_group_a_minus_group_b,
            studentized_statistic: result.studentized_statistic,
            p_value: result.p_value,
            permutations: result.permutations_requested,
            seed: result.seed,
            alternative,
        }
    }
}

#[derive(Debug, Serialize)]
struct DesignSummary {
    randomization_unit: &'static str,
    blocked: bool,
    block_count: usize,
}

#[derive(Debug, Serialize)]
struct PatientSummary {
    total: usize,
}

#[derive(Debug, Serialize)]
struct GroupSummaries {
    group_a: GroupSummary,
    group_b: GroupSummary,
}

#[derive(Debug, Serialize)]
struct GroupSummary {
    label: String,
    patient_count: usize,
    mean: f64,
}

#[derive(Debug, Serialize)]
pub(super) struct PairedPermutationOutput {
    format: &'static str,
    version: u32,
    input: PathBuf,
    design: PairedDesignSummary,
    pairs: PairSummary,
    conditions: ConditionSummaries,
    effect_condition_b_minus_condition_a: f64,
    studentized_statistic: f64,
    p_value: f64,
    permutations: usize,
    seed: u64,
    alternative: CliAlternative,
}

impl PairedPermutationOutput {
    pub(super) fn from_result(
        input: PathBuf,
        alternative: CliAlternative,
        result: PairedPatientPermutationResult,
    ) -> Self {
        let null_family = match result.inference_design.null_family() {
            InferenceNullFamily::PairedSignFlip => "paired_sign_flip",
            _ => unreachable!("paired permutation returned another null family"),
        };
        let permutation_unit = match result.inference_design.permutation_unit() {
            InferencePermutationUnit::CompletePatientPairDifference => {
                "complete_patient_pair_difference"
            }
            _ => unreachable!("paired permutation returned another permutation unit"),
        };
        Self {
            format: "marklab.cohort_paired_permutation",
            version: 1,
            input,
            design: PairedDesignSummary {
                randomization_unit: "patient_pair",
                operation: "sign_flip",
                null_family,
                permutation_unit,
            },
            pairs: PairSummary {
                completed: result.pair_count,
            },
            conditions: ConditionSummaries {
                condition_a: ConditionSummary {
                    label: result.condition_a.label,
                    mean: result.condition_a.mean,
                },
                condition_b: ConditionSummary {
                    label: result.condition_b.label,
                    mean: result.condition_b.mean,
                },
            },
            effect_condition_b_minus_condition_a: result.effect_condition_b_minus_condition_a,
            studentized_statistic: result.studentized_statistic,
            p_value: result.p_value,
            permutations: result.permutations_requested,
            seed: result.seed,
            alternative,
        }
    }
}

#[derive(Debug, Serialize)]
struct PairedDesignSummary {
    randomization_unit: &'static str,
    operation: &'static str,
    null_family: &'static str,
    permutation_unit: &'static str,
}

#[derive(Debug, Serialize)]
struct PairSummary {
    completed: usize,
}

#[derive(Debug, Serialize)]
pub(super) struct PairedMaxTOutput {
    format: &'static str,
    version: u32,
    input: PathBuf,
    design: PairedMaxTDesignSummary,
    pairs: PairSummary,
    conditions: PairedMaxTConditionLabels,
    endpoints: Vec<PairedMaxTEndpointOutput>,
    alpha: f64,
    critical_value: f64,
    permutations: usize,
    seed: u64,
}

impl PairedMaxTOutput {
    pub(super) fn from_result(input: PathBuf, result: PairedMaxTPermutationResult) -> Self {
        match result.inference_design.null_family() {
            InferenceNullFamily::PairedSignFlip => {}
            _ => unreachable!("paired Max-T returned another null family"),
        }
        match result.inference_design.permutation_unit() {
            InferencePermutationUnit::CompletePatientPairDifferenceVector => {}
            _ => unreachable!("paired Max-T returned another permutation unit"),
        }
        Self {
            format: "marklab.cohort_paired_max_t",
            version: 1,
            input,
            design: PairedMaxTDesignSummary {
                randomization_unit: "patient_pair",
                null_family: "paired_sign_flip",
                permutation_unit: "complete_patient_pair_difference_vector",
                multiplicity: "complete_endpoint_family_max_t",
                correction: result.correction.as_str(),
            },
            pairs: PairSummary {
                completed: result.pair_count,
            },
            conditions: PairedMaxTConditionLabels {
                condition_a: result.condition_a,
                condition_b: result.condition_b,
            },
            endpoints: result
                .endpoints
                .into_iter()
                .map(|endpoint| PairedMaxTEndpointOutput {
                    endpoint: endpoint.endpoint,
                    effect_condition_b_minus_condition_a: endpoint
                        .effect_condition_b_minus_condition_a,
                    studentized_statistic: endpoint.studentized_statistic,
                    adjusted_p_value: endpoint.adjusted_p_value,
                })
                .collect(),
            alpha: result.alpha,
            critical_value: result.critical_value,
            permutations: result.permutations_requested,
            seed: result.seed,
        }
    }
}

#[derive(Debug, Serialize)]
struct PairedMaxTDesignSummary {
    randomization_unit: &'static str,
    null_family: &'static str,
    permutation_unit: &'static str,
    multiplicity: &'static str,
    correction: &'static str,
}

#[derive(Debug, Serialize)]
struct PairedMaxTConditionLabels {
    condition_a: String,
    condition_b: String,
}

#[derive(Debug, Serialize)]
struct PairedMaxTEndpointOutput {
    endpoint: String,
    effect_condition_b_minus_condition_a: f64,
    studentized_statistic: f64,
    adjusted_p_value: f64,
}

#[derive(Debug, Serialize)]
struct ConditionSummaries {
    condition_a: ConditionSummary,
    condition_b: ConditionSummary,
}

#[derive(Debug, Serialize)]
struct ConditionSummary {
    label: String,
    mean: f64,
}

#[derive(Debug, Serialize)]
pub(super) struct FunctionalPermutationOutput {
    format: &'static str,
    version: u32,
    input: PathBuf,
    design: PopulationDesignSummary,
    groups: FunctionalGroupSummary,
    axis: Vec<f64>,
    group_a_mean: Vec<f64>,
    group_b_mean: Vec<f64>,
    observed_difference: Vec<f64>,
    statistic: CliFunctionalStatistic,
    observed_statistic: f64,
    p_value: f64,
    permutations: usize,
    seed: u64,
}

impl FunctionalPermutationOutput {
    pub(super) fn from_result(
        input: PathBuf,
        statistic: CliFunctionalStatistic,
        result: FunctionalPermutationResult,
    ) -> Self {
        Self {
            format: "marklab.cohort_functional_permutation",
            version: 1,
            input,
            design: PopulationDesignSummary::new(None),
            groups: FunctionalGroupSummary {
                group_a_patients: result.group_a_count,
                group_b_patients: result.group_b_count,
            },
            axis: result.axis,
            group_a_mean: result.group_a_mean,
            group_b_mean: result.group_b_mean,
            observed_difference: result.observed_difference,
            statistic,
            observed_statistic: result.observed_statistic,
            p_value: result.p_value,
            permutations: result.permutations_requested,
            seed: result.seed,
        }
    }

    pub(super) fn from_blocked_result(
        input: PathBuf,
        statistic: CliFunctionalStatistic,
        blocked: BlockedFunctionalPermutationResult,
    ) -> Self {
        let (result, design) = blocked.into_parts();
        let mut output = Self::from_result(input, statistic, result);
        output.design = PopulationDesignSummary::new(Some(design.block_count()));
        output
    }
}

/// Patient-population design of the functional, MMD and energy outputs; `null_family` and
/// `block_count` appear only for a blocked design.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PopulationDesignSummary {
    pub(crate) randomization_unit: String,
    pub(crate) blocked: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) null_family: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) block_count: Option<usize>,
}

impl PopulationDesignSummary {
    /// The design of a patient-label permutation, blocked when `block_count` is given.
    fn new(block_count: Option<usize>) -> Self {
        Self {
            randomization_unit: "patient".into(),
            blocked: block_count.is_some(),
            null_family: block_count.map(|_| "population_independence".into()),
            block_count,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FunctionalGroupSummary {
    pub(crate) group_a_patients: usize,
    pub(crate) group_b_patients: usize,
}

/// The `marklab.cohort_max_t` result of the direct and the project Max-T command.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MaxTOutput {
    pub(crate) format: String,
    pub(crate) version: u32,
    pub(crate) input: PathBuf,
    pub(crate) design: MaxTDesignSummary,
    pub(crate) groups: FunctionalGroupSummary,
    pub(crate) endpoints: Vec<MaxTEndpointOutput>,
    pub(crate) alpha: f64,
    pub(crate) critical_value: f64,
    pub(crate) permutations: usize,
    pub(crate) seed: u64,
}

impl MaxTOutput {
    pub(crate) fn from_result(
        input: PathBuf,
        result: MaxTPermutationResult,
        blocked: bool,
    ) -> Self {
        Self {
            format: "marklab.cohort_max_t".into(),
            version: 1,
            input,
            design: MaxTDesignSummary {
                randomization_unit: "patient".into(),
                correction: result.correction.as_str().into(),
                blocked: blocked.then_some(true),
                null_family: blocked.then_some("population_independence".into()),
                block_count: blocked.then_some(result.inference_design.block_count()),
            },
            groups: FunctionalGroupSummary {
                group_a_patients: result.group_a_count,
                group_b_patients: result.group_b_count,
            },
            endpoints: result
                .endpoints
                .into_iter()
                .map(|endpoint| MaxTEndpointOutput {
                    endpoint: endpoint.endpoint,
                    effect_group_a_minus_group_b: endpoint.effect_group_a_minus_group_b,
                    studentized_statistic: endpoint.studentized_statistic,
                    adjusted_p_value: endpoint.adjusted_p_value,
                })
                .collect(),
            alpha: result.alpha,
            critical_value: result.critical_value,
            permutations: result.permutations_requested,
            seed: result.seed,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MaxTDesignSummary {
    pub(crate) randomization_unit: String,
    pub(crate) correction: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) blocked: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) null_family: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) block_count: Option<usize>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MaxTEndpointOutput {
    pub(crate) endpoint: String,
    pub(crate) effect_group_a_minus_group_b: f64,
    pub(crate) studentized_statistic: f64,
    pub(crate) adjusted_p_value: f64,
}

/// The `marklab.cohort_mmd` result of the direct and the project MMD command.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MmdOutput {
    pub(crate) format: String,
    pub(crate) version: u32,
    pub(crate) input: PathBuf,
    pub(crate) design: PopulationDesignSummary,
    pub(crate) groups: FunctionalGroupSummary,
    pub(crate) feature_count: usize,
    pub(crate) kernel: MmdKernelOutput,
    pub(crate) estimator: String,
    pub(crate) mmd_squared: f64,
    pub(crate) p_value: f64,
    pub(crate) permutations: usize,
    pub(crate) seed: u64,
}

impl MmdOutput {
    pub(crate) fn from_result(input: PathBuf, result: MmdPermutationResult) -> Self {
        Self {
            format: "marklab.cohort_mmd".into(),
            version: 1,
            input,
            design: PopulationDesignSummary::new(None),
            groups: FunctionalGroupSummary {
                group_a_patients: result.group_a_count,
                group_b_patients: result.group_b_count,
            },
            feature_count: result.feature_count,
            kernel: MmdKernelOutput {
                kind: mmd_kernel_name(result.kernel).into(),
                bandwidth: mmd_kernel_bandwidth(result.kernel),
            },
            estimator: mmd_estimator_name(result.estimator).into(),
            mmd_squared: result.mmd_squared,
            p_value: result.p_value,
            permutations: result.permutations_requested,
            seed: result.seed,
        }
    }

    pub(crate) fn from_blocked_result(
        input: PathBuf,
        blocked: BlockedMmdPermutationResult,
    ) -> Self {
        let (result, design) = blocked.into_parts();
        let mut output = Self::from_result(input, result);
        output.design = PopulationDesignSummary::new(Some(design.block_count()));
        output
    }
}

/// The MMD kernel; `bandwidth` is serialized as `null` for the linear kernel.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MmdKernelOutput {
    pub(crate) kind: String,
    pub(crate) bandwidth: Option<f64>,
}

pub(crate) fn mmd_kernel_name(kernel: MmdKernel) -> &'static str {
    match kernel {
        MmdKernel::Linear => "linear",
        MmdKernel::Rbf { .. } => "rbf",
    }
}

pub(crate) fn mmd_kernel_bandwidth(kernel: MmdKernel) -> Option<f64> {
    match kernel {
        MmdKernel::Linear => None,
        MmdKernel::Rbf { bandwidth } => Some(bandwidth),
    }
}

pub(crate) fn mmd_estimator_name(estimator: MmdEstimator) -> &'static str {
    match estimator {
        MmdEstimator::Unbiased => "unbiased",
        MmdEstimator::Biased => "biased",
    }
}

/// The `marklab.cohort_energy` result of the direct and the project energy command.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EnergyOutput {
    pub(crate) format: String,
    pub(crate) version: u32,
    pub(crate) input: PathBuf,
    pub(crate) design: PopulationDesignSummary,
    pub(crate) groups: FunctionalGroupSummary,
    pub(crate) feature_count: usize,
    pub(crate) metric: String,
    pub(crate) energy_distance: f64,
    pub(crate) p_value: f64,
    pub(crate) permutations: usize,
    pub(crate) seed: u64,
}

impl EnergyOutput {
    pub(crate) fn from_result(input: PathBuf, result: EnergyDistanceResult) -> Self {
        Self {
            format: "marklab.cohort_energy".into(),
            version: 1,
            input,
            design: PopulationDesignSummary::new(None),
            groups: FunctionalGroupSummary {
                group_a_patients: result.group_a_count,
                group_b_patients: result.group_b_count,
            },
            feature_count: result.feature_count,
            metric: energy_metric_name(result.metric).into(),
            energy_distance: result.energy_distance,
            p_value: result.p_value,
            permutations: result.permutations_requested,
            seed: result.seed,
        }
    }

    pub(crate) fn from_blocked_result(
        input: PathBuf,
        blocked: BlockedEnergyDistanceResult,
    ) -> Self {
        let (result, design) = blocked.into_parts();
        let mut output = Self::from_result(input, result);
        output.design = PopulationDesignSummary::new(Some(design.block_count()));
        output
    }
}

pub(crate) fn energy_metric_name(metric: EnergyMetric) -> &'static str {
    match metric {
        EnergyMetric::Euclidean => "euclidean",
    }
}
