use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    io,
    path::PathBuf,
};

use marklab_cohort::MaxTPermutationSpec;
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;

use super::cli_schema::{CohortMaxTLimits, CohortMaxTProjectArgs};
use super::{
    durable::{self, Codec, NodeContract, Source, SourceNode},
    CliError, MAXIMUM_RESULT_BYTES,
};
use crate::cli_error::require_identifier;
use crate::cohort::{
    input::{decode_max_t_patients, readable_decoder_error, MaxTInput},
    max_t_permutation,
    output::MaxTOutput,
};

const INPUT_KIND: &str = "application/vnd.marklab.source.patient-endpoint-vectors-csv;version=1";
const OUTPUT_KIND: &str = "application/vnd.marklab.cohort-max-t+json;version=2";
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-cohort-max-t-node-v2";
const FIXED_MAXIMUM_PATIENT_ENDPOINT_CELLS: u64 = 100_000_000;
const FIXED_MAXIMUM_MAX_T_EVALUATIONS: u64 = 100_000_000;

pub(super) fn run(args: CohortMaxTProjectArgs) -> Result<(), CliError> {
    let CohortMaxTProjectArgs {
        project: project_path,
        input: input_path,
        group_a,
        group_b,
        permutations,
        seed,
        alpha,
        step_down,
        limits,
        out: output_path,
    } = args;
    let CohortMaxTLimits {
        maximum_patients,
        maximum_endpoints,
        maximum_patient_endpoint_cells,
        maximum_permutation_endpoint_evaluations,
        memory_budget_mib,
    } = limits;
    const LABEL: &str = "cohort Max-T input";
    let memory_bytes = memory_budget_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| CliError::Input("--memory-budget-mib is too large".into()))?;
    if maximum_patients == 0
        || maximum_endpoints == 0
        || maximum_patient_endpoint_cells == 0
        || maximum_permutation_endpoint_evaluations == 0
        || memory_bytes == 0
    {
        return Err(CliError::Input(
            "cohort Max-T patient, endpoint, cell-work, permutation-work, and memory limits must be positive"
                .into(),
        ));
    }
    if maximum_patient_endpoint_cells > FIXED_MAXIMUM_PATIENT_ENDPOINT_CELLS
        || maximum_permutation_endpoint_evaluations > FIXED_MAXIMUM_MAX_T_EVALUATIONS
    {
        return Err(CliError::Input(
            "cohort Max-T declared work limits exceed the fixed production ceilings".into(),
        ));
    }
    let input_path_json = serde_json::to_vec(&input_path)
        .map_err(|error| CliError::Input(format!("input path is not serializable: {error}")))?;
    let input_bytes = super::read_bounded(&input_path, memory_bytes, "cohort Max-T input")?;
    let source = Source::from_bytes(input_path.clone(), INPUT_KIND, &input_bytes)?;
    let parsed = decode_max_t_patients(input_bytes.as_slice()).map_err(readable_decoder_error)?;
    let requirements = preflight(&parsed, &group_a, &group_b, permutations, alpha, limits)?;
    let retained = retained_bytes(
        input_bytes.len(),
        requirements.patient_count,
        requirements.endpoint_names.len(),
        permutations,
    )?;
    if retained > memory_bytes {
        return Err(CliError::Input(format!(
            "cohort Max-T retained-memory estimate {retained} exceeds budget {memory_bytes}"
        )));
    }
    source.ensure_unchanged(LABEL)?;
    drop(input_bytes);

    let (analysis, contract) = CohortMaxT::new(
        input_path,
        input_path_json,
        parsed,
        MaxTPermutationSpec {
            group_a,
            group_b,
            permutations,
            seed,
            alpha,
        },
        step_down,
        requirements,
        limits,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        analysis,
        CohortMaxT::execute,
        |analysis, output| analysis.validate(output).map_err(NodeError::decode),
    )?;

    let run = durable::execute_node(
        &project_path,
        &node,
        ("marklab.cohort_max_t", 1),
        MAXIMUM_RESULT_BYTES,
    )?;
    durable::publish("cohort-max-t", &output_path, &run.output, run.cache_status)
}

#[derive(Clone)]
struct Requirements {
    patient_count: usize,
    endpoint_names: Vec<String>,
    group_a_count: usize,
    group_b_count: usize,
    blocked: bool,
    block_count: Option<usize>,
    patient_endpoint_cells: u64,
    permutation_endpoint_evaluations: u64,
}

fn preflight(
    input: &MaxTInput,
    group_a: &str,
    group_b: &str,
    permutations: usize,
    alpha: f64,
    limits: CohortMaxTLimits,
) -> Result<Requirements, CliError> {
    let CohortMaxTLimits {
        maximum_patients,
        maximum_endpoints,
        maximum_patient_endpoint_cells,
        maximum_permutation_endpoint_evaluations,
        ..
    } = limits;
    require_identifier("group label", group_a)?;
    require_identifier("group label", group_b)?;
    if group_a == group_b {
        return Err(CliError::Input("group labels must be distinct".into()));
    }
    if permutations == 0 || permutations > 1_000_000 {
        return Err(CliError::Input(
            "permutations must be between 1 and 1000000".into(),
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(CliError::Input(
            "Max-T alpha must be finite and strictly between zero and one".into(),
        ));
    }
    let patients = &input.patients;
    if patients.is_empty() || patients.len() > 1_000_000 {
        return Err(CliError::Input(
            "Max-T requires 1 to 1000000 patient vectors".into(),
        ));
    }
    if patients.len() > maximum_patients {
        return Err(CliError::Input(format!(
            "cohort Max-T patient count exceeds maximum_patients {maximum_patients}"
        )));
    }
    let endpoints = &patients[0].endpoints;
    if endpoints.is_empty()
        || endpoints.len() > maximum_endpoints
        || endpoints.iter().collect::<HashSet<_>>().len() != endpoints.len()
    {
        return Err(CliError::Input(format!(
            "cohort Max-T endpoints must be unique, complete, nonempty, and within maximum_endpoints {maximum_endpoints}"
        )));
    }
    for endpoint in endpoints {
        require_identifier("cohort Max-T endpoint name", endpoint)?;
    }
    let mut patient_ids = HashSet::new();
    let mut group_a_count = 0;
    let mut group_b_count = 0;
    // In the order and words of the direct command's check in `marklab_cohort`.
    for patient in patients {
        require_identifier("cohort Max-T patient_id", &patient.patient_id)?;
        if !patient_ids.insert(patient.patient_id.as_str()) {
            return Err(CliError::Input(format!(
                "duplicate patient vector: {}",
                patient.patient_id
            )));
        }
        if patient.group == group_a {
            group_a_count += 1;
        } else if patient.group == group_b {
            group_b_count += 1;
        } else {
            return Err(CliError::Input(format!(
                "patient {} has undeclared group {:?}",
                patient.patient_id, patient.group
            )));
        }
        if patient.endpoints != *endpoints || patient.values.len() != endpoints.len() {
            return Err(CliError::Input(format!(
                "patient {} does not have the exact complete endpoint family",
                patient.patient_id
            )));
        }
        if patient.values.iter().any(|value| !value.is_finite()) {
            return Err(CliError::Input(format!(
                "patient {} has a non-finite endpoint value",
                patient.patient_id
            )));
        }
    }
    if group_a_count < 2 || group_b_count < 2 {
        return Err(CliError::Input(
            "each group must contain at least two patients".into(),
        ));
    }
    let block_count = if let Some(assignments) = &input.blocks {
        if assignments.len() != patients.len() {
            return Err(CliError::Input(
                "blocked endpoint design requires exactly one assignment per patient".into(),
            ));
        }
        let by_patient = assignments
            .iter()
            .map(|assignment| (assignment.patient_id(), assignment.block()))
            .collect::<BTreeMap<_, _>>();
        let mut groups_by_block = BTreeMap::<&str, (bool, bool)>::new();
        if by_patient.len() != patients.len() {
            return Err(CliError::Input(
                "blocked endpoint assignments do not match exact patients".into(),
            ));
        }
        for patient in patients {
            let Some(block) = by_patient.get(patient.patient_id.as_str()).copied() else {
                return Err(CliError::Input(
                    "blocked endpoint assignments do not match exact patients".into(),
                ));
            };
            let entry = groups_by_block.entry(block).or_default();
            if patient.group == group_a {
                entry.0 = true;
            } else {
                entry.1 = true;
            }
        }
        if !groups_by_block.values().any(|groups| groups.0 && groups.1) {
            return Err(CliError::Input(
                "fingerprint blocks are fully confounded with group".into(),
            ));
        }
        Some(groups_by_block.len())
    } else {
        None
    };
    let patient_endpoint_cells = (patients.len() as u64)
        .checked_mul(endpoints.len() as u64)
        .ok_or_else(|| CliError::Input("Max-T patient-endpoint cells overflowed".into()))?;
    if patient_endpoint_cells > maximum_patient_endpoint_cells {
        return Err(CliError::Input(format!(
            "Max-T requires {patient_endpoint_cells} patient-endpoint cells, exceeding maximum_patient_endpoint_cells {maximum_patient_endpoint_cells}"
        )));
    }
    let permutation_endpoint_evaluations = patient_endpoint_cells
        .checked_mul(permutations as u64 + 1)
        .ok_or_else(|| CliError::Input("Max-T permutation work overflowed".into()))?;
    if permutation_endpoint_evaluations > maximum_permutation_endpoint_evaluations {
        return Err(CliError::Input(format!(
            "Max-T requires {permutation_endpoint_evaluations} patient-by-endpoint-by-permutation evaluations, exceeding maximum_permutation_endpoint_evaluations {maximum_permutation_endpoint_evaluations}"
        )));
    }
    Ok(Requirements {
        patient_count: patients.len(),
        endpoint_names: endpoints.clone(),
        group_a_count,
        group_b_count,
        blocked: input.blocks.is_some(),
        block_count,
        patient_endpoint_cells,
        permutation_endpoint_evaluations,
    })
}

fn retained_bytes(
    source_bytes: usize,
    patients: usize,
    endpoints: usize,
    permutations: usize,
) -> Result<usize, CliError> {
    let analysis = source_bytes
        .checked_add(patients.saturating_mul(512 + endpoints.saturating_mul(16)))
        .and_then(|value| value.checked_add(endpoints.saturating_mul(256)))
        .ok_or_else(|| CliError::Input("Max-T analysis memory overflowed".into()))?;
    analysis
        .checked_mul(2)
        .and_then(|value| value.checked_add(permutations.saturating_mul(16)))
        .and_then(|value| value.checked_add(patients.saturating_mul(128)))
        .and_then(|value| value.checked_add(endpoints.saturating_mul(256)))
        .ok_or_else(|| CliError::Input("Max-T retained-memory estimate overflowed".into()))
}

struct CohortMaxT {
    input_path: PathBuf,
    input_path_json: Vec<u8>,
    input: MaxTInput,
    analysis: MaxTPermutationSpec,
    step_down: bool,
    requirements: Requirements,
}

impl CohortMaxT {
    fn new(
        input_path: PathBuf,
        input_path_json: Vec<u8>,
        input: MaxTInput,
        analysis: MaxTPermutationSpec,
        step_down: bool,
        requirements: Requirements,
        limits: CohortMaxTLimits,
    ) -> Result<(Self, NodeContract), CliError> {
        let CohortMaxTLimits {
            maximum_patients,
            maximum_endpoints,
            maximum_patient_endpoint_cells,
            maximum_permutation_endpoint_evaluations,
            memory_budget_mib,
        } = limits;
        let correction = if step_down {
            "step_down_max_t"
        } else {
            "single_step_max_t"
        };
        let alpha_bits = analysis.alpha.to_bits().to_string();
        let configuration_digest = ContentDigest::from_framed([
            b"marklab-cohort-max-t-configuration-v1".as_slice(),
            input_path_json.as_slice(),
            analysis.group_a.as_bytes(),
            analysis.group_b.as_bytes(),
            analysis.permutations.to_string().as_bytes(),
            analysis.seed.to_string().as_bytes(),
            alpha_bits.as_bytes(),
            correction.as_bytes(),
            maximum_patients.to_string().as_bytes(),
            maximum_endpoints.to_string().as_bytes(),
            maximum_patient_endpoint_cells.to_string().as_bytes(),
            maximum_permutation_endpoint_evaluations
                .to_string()
                .as_bytes(),
            memory_budget_mib.to_string().as_bytes(),
        ]);
        let execution_policy = format!(
            "serial;whole-patient-label-permutation;optional-exact-exchangeability-blocks;complete-endpoint-family;two-sided;correction={correction};permutations={};seed={};alpha_bits={alpha_bits};maximum_patients={maximum_patients};maximum_endpoints={maximum_endpoints};maximum_patient_endpoint_cells={maximum_patient_endpoint_cells};maximum_permutation_endpoint_evaluations={maximum_permutation_endpoint_evaluations};memory_budget_mib={memory_budget_mib}",
            analysis.permutations, analysis.seed
        )
        .into_bytes();
        Ok((
            Self {
                input_path,
                input_path_json,
                input,
                analysis,
                step_down,
                requirements,
            },
            NodeContract {
                id: "cohort-max-t",
                kind: "cohort_max_t",
                version: 1,
                configuration_digest,
                execution_policy: Cow::Owned(execution_policy),
                implementation_identity: IMPLEMENTATION_IDENTITY,
                output_kind: OUTPUT_KIND,
                codec: Codec::ExactFloatJson,
            },
        ))
    }

    fn validate(&self, output: &MaxTOutput) -> io::Result<()> {
        let correction = if self.step_down {
            "step_down_max_t"
        } else {
            "single_step_max_t"
        };
        if serde_json::to_vec(&output.input).ok().as_deref()
            != Some(self.input_path_json.as_slice())
            || output.format != "marklab.cohort_max_t"
            || output.version != 1
            || output.design.randomization_unit != "patient"
            || output.design.correction != correction
            || output.design.blocked != self.requirements.blocked.then_some(true)
            || output.design.null_family.as_deref()
                != self
                    .requirements
                    .blocked
                    .then_some("population_independence")
            || output.design.block_count != self.requirements.block_count
            || output.groups.group_a_patients != self.requirements.group_a_count
            || output.groups.group_b_patients != self.requirements.group_b_count
            || output.endpoints.len() != self.requirements.endpoint_names.len()
            || output.alpha.to_bits() != self.analysis.alpha.to_bits()
            || !output.critical_value.is_finite()
            || output.critical_value < 0.0
            || output.permutations != self.analysis.permutations
            || output.seed != self.analysis.seed
            || self.requirements.patient_endpoint_cells > FIXED_MAXIMUM_PATIENT_ENDPOINT_CELLS
            || self.requirements.permutation_endpoint_evaluations > FIXED_MAXIMUM_MAX_T_EVALUATIONS
        {
            return Err(invalid("decoded cohort Max-T result differs"));
        }
        for (endpoint, expected_name) in output
            .endpoints
            .iter()
            .zip(&self.requirements.endpoint_names)
        {
            if endpoint.endpoint != *expected_name
                || !endpoint.effect_group_a_minus_group_b.is_finite()
                || !endpoint.studentized_statistic.is_finite()
                || !positive_unit_interval(endpoint.adjusted_p_value)
                || !on_permutation_lattice(endpoint.adjusted_p_value, self.analysis.permutations)
            {
                return Err(invalid("decoded cohort Max-T endpoint differs"));
            }
        }
        if self.step_down {
            let mut ordered = output.endpoints.iter().collect::<Vec<_>>();
            ordered.sort_by(|left, right| {
                right
                    .studentized_statistic
                    .abs()
                    .total_cmp(&left.studentized_statistic.abs())
                    .then_with(|| left.endpoint.cmp(&right.endpoint))
            });
            if ordered
                .windows(2)
                .any(|pair| pair[0].adjusted_p_value > pair[1].adjusted_p_value)
            {
                return Err(invalid("decoded step-down Max-T p-values are not monotone"));
            }
        }
        Ok(())
    }

    fn execute(&self) -> Result<MaxTOutput, NodeError> {
        let result = max_t_permutation(&self.input, &self.analysis, self.step_down)
            .map_err(NodeError::execution)?;
        Ok(MaxTOutput::from_result(
            self.input_path.clone(),
            result,
            self.requirements.blocked,
        ))
    }
}

fn positive_unit_interval(value: f64) -> bool {
    value.is_finite() && value > 0.0 && value <= 1.0
}

fn on_permutation_lattice(value: f64, permutations: usize) -> bool {
    let scaled = value * (permutations + 1) as f64;
    scaled.is_finite() && scaled >= 1.0 - 1e-9 && (scaled - scaled.round()).abs() <= 1e-9
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
