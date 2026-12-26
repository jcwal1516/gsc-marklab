use std::{borrow::Cow, io};

use marklab_cohort::{MmdKernel, MmdPermutationSpec};
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;

use super::{
    cli_schema::{CohortMmdLimits, CohortMmdProjectArgs},
    cohort_fingerprints::{
        Analysis, Method, PreparedInput, Requirements, MAXIMUM_ELEMENTS, MAXIMUM_EVALUATIONS,
    },
    durable::{Codec, NodeContract},
    result_check::invalid,
    CliError,
};
use crate::cli_error::memory_budget;
use crate::cohort::{
    mmd_output,
    output::{mmd_estimator_name, mmd_kernel_bandwidth, mmd_kernel_name, MmdOutput},
};

const OUTPUT_KIND: &str = "application/vnd.marklab.cohort-mmd+json;version=2";
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-cohort-mmd-node-v2";

pub(super) fn run(args: CohortMmdProjectArgs) -> Result<(), CliError> {
    let CohortMmdProjectArgs {
        project,
        input,
        group_a,
        group_b,
        kernel,
        bandwidth,
        estimator,
        permutations,
        seed,
        limits,
        out,
    } = args;
    let memory_bytes = memory_budget(limits.memory_budget_mib)?;
    if limits.maximum_patients == 0
        || limits.maximum_features == 0
        || limits.maximum_kernel_elements == 0
        || limits.maximum_mmd_evaluations == 0
        || memory_bytes == 0
    {
        return Err(CliError::Input(
            "cohort MMD patient, feature, kernel-work, permutation-work, and memory limits must be positive"
                .into(),
        ));
    }
    if limits.maximum_kernel_elements > MAXIMUM_ELEMENTS
        || limits.maximum_mmd_evaluations > MAXIMUM_EVALUATIONS
    {
        return Err(CliError::Input(
            "cohort MMD declared work limits exceed the fixed production ceilings".into(),
        ));
    }
    let kernel = kernel
        .with_bandwidth(bandwidth)
        .map_err(|message| CliError::Input(message.into()))?;
    let prepared =
        Method::Mmd(limits, kernel).load(input, memory_bytes, &group_a, &group_b, permutations)?;
    let spec = MmdPermutationSpec {
        group_a,
        group_b,
        kernel,
        estimator: estimator.into(),
        permutations,
        seed,
    };
    let contract = contract(&prepared, &spec, limits);
    prepared.run(
        &project,
        &out,
        contract,
        spec,
        |analysis| {
            mmd_output(analysis.input_path.clone(), &analysis.input, &analysis.spec)
                .map_err(NodeError::execution)
        },
        |analysis, output| validate(analysis, output).map_err(NodeError::decode),
    )
}

pub(super) fn retained_bytes(
    source_bytes: usize,
    requirements: &Requirements,
) -> Result<usize, CliError> {
    let patients = requirements.patient_count;
    let features = requirements.feature_count;
    let kernel_elements = requirements.elements;
    let matrix = usize::try_from(kernel_elements)
        .ok()
        .and_then(|value| value.checked_mul(8))
        .ok_or_else(|| CliError::Input("MMD kernel memory overflowed".into()))?;
    let analysis = source_bytes
        .checked_add(patients.saturating_mul(512 + features.saturating_mul(16)))
        .and_then(|value| value.checked_add(features.saturating_mul(256)))
        .ok_or_else(|| CliError::Input("MMD analysis memory overflowed".into()))?;
    analysis
        .checked_mul(2)
        .and_then(|value| value.checked_add(matrix))
        .and_then(|value| value.checked_add(patients.saturating_mul(128)))
        .ok_or_else(|| CliError::Input("MMD retained-memory estimate overflowed".into()))
}

fn contract(
    prepared: &PreparedInput,
    spec: &MmdPermutationSpec,
    limits: CohortMmdLimits,
) -> NodeContract {
    let CohortMmdLimits {
        maximum_patients,
        maximum_features,
        maximum_kernel_elements,
        maximum_mmd_evaluations,
        memory_budget_mib,
    } = limits;
    let kernel = mmd_kernel_name(spec.kernel);
    let estimator = mmd_estimator_name(spec.estimator);
    let bandwidth_identity = match spec.kernel {
        MmdKernel::Linear => "none".into(),
        MmdKernel::Rbf { bandwidth } => bandwidth.to_bits().to_string(),
    };
    let configuration_digest = ContentDigest::from_framed([
        b"marklab-cohort-mmd-configuration-v1".as_slice(),
        prepared.input_path_json.as_slice(),
        spec.group_a.as_bytes(),
        spec.group_b.as_bytes(),
        kernel.as_bytes(),
        bandwidth_identity.as_bytes(),
        estimator.as_bytes(),
        spec.permutations.to_string().as_bytes(),
        spec.seed.to_string().as_bytes(),
        maximum_patients.to_string().as_bytes(),
        maximum_features.to_string().as_bytes(),
        maximum_kernel_elements.to_string().as_bytes(),
        maximum_mmd_evaluations.to_string().as_bytes(),
        memory_budget_mib.to_string().as_bytes(),
    ]);
    let execution_policy = format!(
        "serial;patient-label-permutation;optional-exact-exchangeability-blocks;inclusive-plus-one-high-tail;kernel={kernel};bandwidth_bits={bandwidth_identity};estimator={estimator};permutations={};seed={};maximum_patients={maximum_patients};maximum_features={maximum_features};maximum_kernel_elements={maximum_kernel_elements};maximum_mmd_evaluations={maximum_mmd_evaluations};memory_budget_mib={memory_budget_mib}",
        spec.permutations, spec.seed
    )
    .into_bytes();
    NodeContract {
        id: "cohort-mmd",
        kind: "cohort_mmd",
        version: 1,
        configuration_digest,
        execution_policy: Cow::Owned(execution_policy),
        implementation_identity: IMPLEMENTATION_IDENTITY,
        output_kind: OUTPUT_KIND,
        codec: Codec::ExactFloatJson,
    }
}

fn validate(analysis: &Analysis<MmdPermutationSpec>, output: &MmdOutput) -> io::Result<()> {
    if serde_json::to_vec(&output.input).ok().as_deref()
        != Some(analysis.input_path_json.as_slice())
        || output.format != "marklab.cohort_mmd"
        || output.version != 1
        || !analysis
            .requirements
            .matches(&output.design, &output.groups, output.feature_count)
        || output.kernel.kind != mmd_kernel_name(analysis.spec.kernel)
        || !same_optional_float(
            output.kernel.bandwidth,
            mmd_kernel_bandwidth(analysis.spec.kernel),
        )
        || output.estimator != mmd_estimator_name(analysis.spec.estimator)
        || !output.mmd_squared.is_finite()
        || !output.p_value.is_finite()
        || output.p_value <= 0.0
        || output.p_value > 1.0
        || output.permutations != analysis.spec.permutations
        || output.seed != analysis.spec.seed
        || analysis.requirements.elements > MAXIMUM_ELEMENTS
        || analysis.requirements.evaluations > MAXIMUM_EVALUATIONS
    {
        return Err(invalid("decoded cohort MMD result differs"));
    }
    let lattice = output.p_value * (analysis.spec.permutations + 1) as f64;
    if !lattice.is_finite() || lattice < 1.0 - 1e-9 || (lattice - lattice.round()).abs() > 1e-9 {
        return Err(invalid("decoded cohort MMD p-value differs"));
    }
    Ok(())
}

fn same_optional_float(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
        (None, None) => true,
        _ => false,
    }
}
