use crate::codecs::fingerprints::{read_fingerprints, FingerprintInput};

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    io,
    path::PathBuf,
};

use marklab_cohort::{patient_level_blocked_mmd, patient_level_mmd, MmdKernel, MmdPermutationSpec};
use marklab_project::ContentDigest;
use marklab_workflow::NodeError;

use crate::cli_error::require_identifier;
use crate::cohort::input::readable_decoder_error;
use crate::cohort::output::{mmd_estimator_name, mmd_kernel_bandwidth, mmd_kernel_name, MmdOutput};

use super::cli_schema::{CohortMmdLimits, CohortMmdProjectArgs};
use super::{
    durable::{self, Codec, NodeContract, Source, SourceNode},
    CliError, MAXIMUM_RESULT_BYTES,
};

const INPUT_KIND: &str = "application/vnd.marklab.source.patient-fingerprints-csv;version=1";
const OUTPUT_KIND: &str = "application/vnd.marklab.cohort-mmd+json;version=2";
const IMPLEMENTATION_IDENTITY: &str = "marklab-project-cohort-mmd-node-v2";
const FIXED_MAXIMUM_KERNEL_ELEMENTS: u64 = 25_000_000;
const FIXED_MAXIMUM_MMD_EVALUATIONS: u64 = 100_000_000;

pub(super) fn run(args: CohortMmdProjectArgs) -> Result<(), CliError> {
    let CohortMmdProjectArgs {
        project: project_path,
        input: input_path,
        group_a,
        group_b,
        kernel,
        bandwidth,
        estimator,
        permutations,
        seed,
        limits,
        out: output_path,
    } = args;
    let CohortMmdLimits {
        maximum_patients,
        maximum_features,
        maximum_kernel_elements,
        maximum_mmd_evaluations,
        memory_budget_mib,
    } = limits;
    const LABEL: &str = "cohort MMD input";
    let memory_bytes = memory_budget_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| CliError::Input("--memory-budget-mib is too large".into()))?;
    if maximum_patients == 0
        || maximum_features == 0
        || maximum_kernel_elements == 0
        || maximum_mmd_evaluations == 0
        || memory_bytes == 0
    {
        return Err(CliError::Input(
            "cohort MMD patient, feature, kernel-work, permutation-work, and memory limits must be positive"
                .into(),
        ));
    }
    if maximum_kernel_elements > FIXED_MAXIMUM_KERNEL_ELEMENTS
        || maximum_mmd_evaluations > FIXED_MAXIMUM_MMD_EVALUATIONS
    {
        return Err(CliError::Input(
            "cohort MMD declared work limits exceed the fixed production ceilings".into(),
        ));
    }
    let kernel_value = kernel
        .with_bandwidth(bandwidth)
        .map_err(|message| CliError::Input(message.into()))?;
    let estimator_value = estimator.into();
    let input_path_json = serde_json::to_vec(&input_path)
        .map_err(|error| CliError::Input(format!("input path is not serializable: {error}")))?;
    let input_bytes = super::read_bounded(&input_path, memory_bytes, "cohort MMD input")?;
    let source = Source::from_bytes(input_path.clone(), INPUT_KIND, &input_bytes)?;
    let parsed = read_fingerprints(input_bytes.as_slice()).map_err(readable_decoder_error)?;
    let requirements = preflight(
        &parsed,
        &group_a,
        &group_b,
        kernel_value,
        permutations,
        limits,
    )?;
    let retained = retained_bytes(
        input_bytes.len(),
        requirements.patient_count,
        requirements.feature_count,
        requirements.kernel_elements,
    )?;
    if retained > memory_bytes {
        return Err(CliError::Input(format!(
            "cohort MMD retained-memory estimate {retained} exceeds budget {memory_bytes}"
        )));
    }
    source.ensure_unchanged(LABEL)?;
    drop(input_bytes);

    let (analysis, contract) = CohortMmd::new(
        input_path,
        input_path_json,
        parsed,
        MmdPermutationSpec {
            group_a,
            group_b,
            kernel: kernel_value,
            estimator: estimator_value,
            permutations,
            seed,
        },
        requirements,
        limits,
    )?;
    let node = SourceNode::new(
        contract,
        LABEL,
        vec![source],
        analysis,
        CohortMmd::execute,
        |analysis, output| analysis.validate(output).map_err(NodeError::decode),
    )?;

    let run = durable::execute_node(
        &project_path,
        &node,
        ("marklab.cohort_mmd", 1),
        MAXIMUM_RESULT_BYTES,
    )?;
    durable::publish("cohort-mmd", &output_path, &run.output, run.cache_status)
}

#[derive(Clone)]
struct Requirements {
    patient_count: usize,
    feature_count: usize,
    group_a_count: usize,
    group_b_count: usize,
    blocked: bool,
    block_count: Option<usize>,
    kernel_elements: u64,
    mmd_evaluations: u64,
}

fn preflight(
    input: &FingerprintInput,
    group_a: &str,
    group_b: &str,
    kernel: MmdKernel,
    permutations: usize,
    limits: CohortMmdLimits,
) -> Result<Requirements, CliError> {
    let CohortMmdLimits {
        maximum_patients,
        maximum_features,
        maximum_kernel_elements,
        maximum_mmd_evaluations,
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
    if let MmdKernel::Rbf { bandwidth } = kernel {
        if !bandwidth.is_finite() || bandwidth <= 0.0 {
            return Err(CliError::Input(
                "RBF bandwidth must be finite and positive".into(),
            ));
        }
    }
    let fingerprints = &input.fingerprints;
    if fingerprints.is_empty() || fingerprints.len() > 1_000_000 {
        return Err(CliError::Input(
            "MMD requires 1 to 1000000 patient fingerprints".into(),
        ));
    }
    if fingerprints.len() > maximum_patients {
        return Err(CliError::Input(format!(
            "cohort MMD patient count exceeds maximum_patients {maximum_patients}"
        )));
    }
    let features = &fingerprints[0].features;
    if features.is_empty()
        || features.len() > maximum_features
        || features.iter().collect::<HashSet<_>>().len() != features.len()
    {
        return Err(CliError::Input(format!(
            "cohort MMD features must be unique, complete, nonempty, and within maximum_features {maximum_features}"
        )));
    }
    for feature in features {
        require_identifier("MMD feature name", feature)?;
    }
    let mut patient_ids = HashSet::new();
    let mut group_a_count = 0;
    let mut group_b_count = 0;
    // In the order and words of the direct command's check in `marklab_cohort`.
    for fingerprint in fingerprints {
        require_identifier("cohort MMD patient_id", &fingerprint.patient_id)?;
        if !patient_ids.insert(fingerprint.patient_id.as_str()) {
            return Err(CliError::Input(format!(
                "duplicate patient fingerprint: {}",
                fingerprint.patient_id
            )));
        }
        if fingerprint.group == group_a {
            group_a_count += 1;
        } else if fingerprint.group == group_b {
            group_b_count += 1;
        } else {
            return Err(CliError::Input(format!(
                "patient {} has undeclared group {:?}",
                fingerprint.patient_id, fingerprint.group
            )));
        }
        if fingerprint.features != *features || fingerprint.values.len() != features.len() {
            return Err(CliError::Input(format!(
                "patient {} does not have the exact complete feature set",
                fingerprint.patient_id
            )));
        }
        if fingerprint.values.iter().any(|value| !value.is_finite()) {
            return Err(CliError::Input(format!(
                "patient {} has a non-finite feature value",
                fingerprint.patient_id
            )));
        }
    }
    if group_a_count < 2 || group_b_count < 2 {
        return Err(CliError::Input(
            "each group must contain at least two patient fingerprints".into(),
        ));
    }
    let block_count = if let Some(assignments) = &input.blocks {
        if assignments.len() != fingerprints.len() {
            return Err(CliError::Input(
                "blocked fingerprint design requires exactly one assignment per patient".into(),
            ));
        }
        let by_patient = assignments
            .iter()
            .map(|assignment| (assignment.patient_id(), assignment.block()))
            .collect::<BTreeMap<_, _>>();
        if by_patient.len() != fingerprints.len()
            || fingerprints
                .iter()
                .any(|row| !by_patient.contains_key(row.patient_id.as_str()))
        {
            return Err(CliError::Input(
                "blocked fingerprint assignments do not match exact patients".into(),
            ));
        }
        let mut groups_by_block = BTreeMap::<&str, (bool, bool)>::new();
        for fingerprint in fingerprints {
            let block = by_patient[fingerprint.patient_id.as_str()];
            let entry = groups_by_block.entry(block).or_default();
            if fingerprint.group == group_a {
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
    let kernel_elements = (fingerprints.len() as u64)
        .checked_mul(fingerprints.len() as u64)
        .ok_or_else(|| CliError::Input("MMD kernel matrix size overflowed".into()))?;
    if kernel_elements > maximum_kernel_elements {
        return Err(CliError::Input(format!(
            "MMD kernel matrix has {kernel_elements} elements, exceeding maximum_kernel_elements {maximum_kernel_elements}"
        )));
    }
    let mmd_evaluations = kernel_elements
        .checked_mul(permutations as u64 + 1)
        .ok_or_else(|| CliError::Input("MMD permutation work overflowed".into()))?;
    if mmd_evaluations > maximum_mmd_evaluations {
        return Err(CliError::Input(format!(
            "MMD requires {mmd_evaluations} kernel-by-permutation evaluations, exceeding maximum_mmd_evaluations {maximum_mmd_evaluations}"
        )));
    }
    Ok(Requirements {
        patient_count: fingerprints.len(),
        feature_count: features.len(),
        group_a_count,
        group_b_count,
        blocked: input.blocks.is_some(),
        block_count,
        kernel_elements,
        mmd_evaluations,
    })
}

fn retained_bytes(
    source_bytes: usize,
    patients: usize,
    features: usize,
    kernel_elements: u64,
) -> Result<usize, CliError> {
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

struct CohortMmd {
    input_path: PathBuf,
    input_path_json: Vec<u8>,
    input: FingerprintInput,
    analysis: MmdPermutationSpec,
    requirements: Requirements,
}

impl CohortMmd {
    fn new(
        input_path: PathBuf,
        input_path_json: Vec<u8>,
        input: FingerprintInput,
        analysis: MmdPermutationSpec,
        requirements: Requirements,
        limits: CohortMmdLimits,
    ) -> Result<(Self, NodeContract), CliError> {
        let CohortMmdLimits {
            maximum_patients,
            maximum_features,
            maximum_kernel_elements,
            maximum_mmd_evaluations,
            memory_budget_mib,
        } = limits;
        let kernel = mmd_kernel_name(analysis.kernel);
        let estimator = mmd_estimator_name(analysis.estimator);
        let bandwidth_identity = match analysis.kernel {
            MmdKernel::Linear => "none".into(),
            MmdKernel::Rbf { bandwidth } => bandwidth.to_bits().to_string(),
        };
        let configuration_digest = ContentDigest::from_framed([
            b"marklab-cohort-mmd-configuration-v1".as_slice(),
            input_path_json.as_slice(),
            analysis.group_a.as_bytes(),
            analysis.group_b.as_bytes(),
            kernel.as_bytes(),
            bandwidth_identity.as_bytes(),
            estimator.as_bytes(),
            analysis.permutations.to_string().as_bytes(),
            analysis.seed.to_string().as_bytes(),
            maximum_patients.to_string().as_bytes(),
            maximum_features.to_string().as_bytes(),
            maximum_kernel_elements.to_string().as_bytes(),
            maximum_mmd_evaluations.to_string().as_bytes(),
            memory_budget_mib.to_string().as_bytes(),
        ]);
        let execution_policy = format!(
            "serial;patient-label-permutation;optional-exact-exchangeability-blocks;inclusive-plus-one-high-tail;kernel={kernel};bandwidth_bits={bandwidth_identity};estimator={estimator};permutations={};seed={};maximum_patients={maximum_patients};maximum_features={maximum_features};maximum_kernel_elements={maximum_kernel_elements};maximum_mmd_evaluations={maximum_mmd_evaluations};memory_budget_mib={memory_budget_mib}",
            analysis.permutations, analysis.seed
        )
        .into_bytes();
        Ok((
            Self {
                input_path,
                input_path_json,
                input,
                analysis,
                requirements,
            },
            NodeContract {
                id: "cohort-mmd",
                kind: "cohort_mmd",
                version: 1,
                configuration_digest,
                execution_policy: Cow::Owned(execution_policy),
                implementation_identity: IMPLEMENTATION_IDENTITY,
                output_kind: OUTPUT_KIND,
                codec: Codec::ExactFloatJson,
            },
        ))
    }

    fn validate(&self, output: &MmdOutput) -> io::Result<()> {
        if serde_json::to_vec(&output.input).ok().as_deref()
            != Some(self.input_path_json.as_slice())
            || output.format != "marklab.cohort_mmd"
            || output.version != 1
            || output.design.randomization_unit != "patient"
            || output.design.blocked != self.requirements.blocked
            || output.design.null_family.as_deref()
                != self
                    .requirements
                    .blocked
                    .then_some("population_independence")
            || output.design.block_count != self.requirements.block_count
            || output.groups.group_a_patients != self.requirements.group_a_count
            || output.groups.group_b_patients != self.requirements.group_b_count
            || output.feature_count != self.requirements.feature_count
            || output.kernel.kind != mmd_kernel_name(self.analysis.kernel)
            || !same_optional_float(
                output.kernel.bandwidth,
                mmd_kernel_bandwidth(self.analysis.kernel),
            )
            || output.estimator != mmd_estimator_name(self.analysis.estimator)
            || !output.mmd_squared.is_finite()
            || !output.p_value.is_finite()
            || output.p_value <= 0.0
            || output.p_value > 1.0
            || output.permutations != self.analysis.permutations
            || output.seed != self.analysis.seed
            || self.requirements.kernel_elements > FIXED_MAXIMUM_KERNEL_ELEMENTS
            || self.requirements.mmd_evaluations > FIXED_MAXIMUM_MMD_EVALUATIONS
        {
            return Err(invalid("decoded cohort MMD result differs"));
        }
        let lattice = output.p_value * (self.analysis.permutations + 1) as f64;
        if !lattice.is_finite() || lattice < 1.0 - 1e-9 || (lattice - lattice.round()).abs() > 1e-9
        {
            return Err(invalid("decoded cohort MMD p-value differs"));
        }
        Ok(())
    }

    fn execute(&self) -> Result<MmdOutput, NodeError> {
        let input_path = self.input_path.clone();
        match &self.input.blocks {
            Some(blocks) => {
                patient_level_blocked_mmd(&self.input.fingerprints, blocks, &self.analysis)
                    .map(|blocked| MmdOutput::from_blocked_result(input_path, blocked))
            }
            None => patient_level_mmd(&self.input.fingerprints, &self.analysis)
                .map(|result| MmdOutput::from_result(input_path, result)),
        }
        .map_err(NodeError::execution)
    }
}

fn same_optional_float(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
        (None, None) => true,
        _ => false,
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
