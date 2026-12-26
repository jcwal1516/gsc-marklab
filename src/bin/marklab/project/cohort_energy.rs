use std::{borrow::Cow, io};

use marklab_cohort::EnergyDistanceSpec;
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;

use super::{
    cli_schema::{CohortEnergyLimits, CohortEnergyProjectArgs},
    cohort_fingerprints::{
        Analysis, Method, PreparedInput, Requirements, MAXIMUM_ELEMENTS, MAXIMUM_EVALUATIONS,
    },
    durable::{Codec, NodeContract},
    result_check::invalid,
    CliError,
};
use crate::cli_error::memory_budget;
use crate::codecs::fingerprints::FingerprintInput;
use crate::cohort::{
    energy_output,
    output::{energy_metric_name, EnergyOutput},
};

const OUTPUT_KIND: &str = "application/vnd.marklab.cohort-energy+json;version=2";
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-cohort-energy-node-v2";

pub(super) fn run(args: CohortEnergyProjectArgs) -> Result<(), CliError> {
    let CohortEnergyProjectArgs {
        project,
        input,
        group_a,
        group_b,
        metric,
        permutations,
        seed,
        limits,
        out,
    } = args;
    let memory_bytes = memory_budget(limits.memory_budget_mib)?;
    if limits.maximum_patients < 4
        || limits.maximum_features == 0
        || limits.maximum_distance_elements == 0
        || limits.maximum_distance_elements > MAXIMUM_ELEMENTS
        || limits.maximum_energy_evaluations == 0
        || limits.maximum_energy_evaluations > MAXIMUM_EVALUATIONS
        || memory_bytes == 0
    {
        return Err(CliError::Input(
            "cohort energy resource limits must be positive and remain within fixed ceilings"
                .into(),
        ));
    }
    let prepared =
        Method::Energy(limits).load(input, memory_bytes, &group_a, &group_b, permutations)?;
    let spec = EnergyDistanceSpec {
        group_a,
        group_b,
        metric: metric.into(),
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
            energy_output(analysis.input_path.clone(), &analysis.input, &analysis.spec)
                .map_err(NodeError::execution)
        },
        |analysis, output| validate(analysis, output).map_err(NodeError::decode),
    )
}

pub(super) fn retained_bytes(
    source_bytes: usize,
    parsed: &FingerprintInput,
    requirements: &Requirements,
) -> Result<usize, CliError> {
    let values = requirements
        .patient_count
        .checked_mul(requirements.feature_count)
        .and_then(|value| value.checked_mul(2 * std::mem::size_of::<f64>()))
        .ok_or_else(|| CliError::Input("energy fingerprint memory overflowed".into()))?;
    let matrix = usize::try_from(requirements.elements)
        .ok()
        .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| CliError::Input("energy distance memory overflowed".into()))?;
    source_bytes
        .checked_add(values)
        .and_then(|value| value.checked_add(matrix))
        .and_then(|value| value.checked_add(requirements.patient_count.saturating_mul(1024)))
        .and_then(|value| value.checked_add(requirements.feature_count.saturating_mul(256)))
        .and_then(|value| {
            value.checked_add(
                parsed
                    .blocks
                    .as_ref()
                    .map_or(0, |blocks| blocks.len().saturating_mul(256)),
            )
        })
        .and_then(|value| value.checked_add(32 * 1024))
        .ok_or_else(|| CliError::Input("energy retained-memory estimate overflowed".into()))
}

fn contract(
    prepared: &PreparedInput,
    spec: &EnergyDistanceSpec,
    limits: CohortEnergyLimits,
) -> NodeContract {
    let CohortEnergyLimits {
        maximum_patients,
        maximum_features,
        maximum_distance_elements,
        maximum_energy_evaluations,
        memory_budget_mib,
    } = limits;
    let metric = energy_metric_name(spec.metric);
    let blocked = prepared.requirements.block_count.is_some().to_string();
    let configuration_digest = ContentDigest::from_framed([
        b"marklab-cohort-energy-configuration-v1".as_slice(),
        prepared.input_path_json.as_slice(),
        spec.group_a.as_bytes(),
        spec.group_b.as_bytes(),
        metric.as_bytes(),
        spec.permutations.to_string().as_bytes(),
        spec.seed.to_string().as_bytes(),
        blocked.as_bytes(),
        maximum_patients.to_string().as_bytes(),
        maximum_features.to_string().as_bytes(),
        maximum_distance_elements.to_string().as_bytes(),
        maximum_energy_evaluations.to_string().as_bytes(),
        memory_budget_mib.to_string().as_bytes(),
    ]);
    let execution_policy = format!(
        "serial;patient-population-unit;group-label-permutation;metric={metric};blocked={blocked};maximum_patients={maximum_patients};maximum_features={maximum_features};maximum_distance_elements={maximum_distance_elements};maximum_energy_evaluations={maximum_energy_evaluations};memory_budget_mib={memory_budget_mib}"
    )
    .into_bytes();
    NodeContract {
        id: "cohort-energy",
        kind: "cohort_energy",
        version: 1,
        configuration_digest,
        execution_policy: Cow::Owned(execution_policy),
        implementation_identity: IMPLEMENTATION_IDENTITY,
        output_kind: OUTPUT_KIND,
        codec: Codec::ExactFloatJson,
    }
}

fn validate(analysis: &Analysis<EnergyDistanceSpec>, output: &EnergyOutput) -> io::Result<()> {
    let minimum_p = 1.0 / (analysis.spec.permutations + 1) as f64;
    let lattice = output.p_value * (analysis.spec.permutations + 1) as f64;
    let output_path_identity = serde_json::to_vec(&output.input)
        .map_err(|error| invalid(format!("decoded input path is invalid: {error}")))?;
    if output.format != "marklab.cohort_energy"
        || output.version != 1
        || output_path_identity != analysis.input_path_json
        || !analysis
            .requirements
            .matches(&output.design, &output.groups, output.feature_count)
        || output.metric != energy_metric_name(analysis.spec.metric)
        || !output.energy_distance.is_finite()
        || !output.p_value.is_finite()
        || !(minimum_p..=1.0).contains(&output.p_value)
        || (lattice - lattice.round()).abs() > 1e-9
        || output.permutations != analysis.spec.permutations
        || output.seed != analysis.spec.seed
        || analysis.requirements.evaluations > MAXIMUM_EVALUATIONS
    {
        return Err(invalid("decoded cohort energy result differs"));
    }
    Ok(())
}
