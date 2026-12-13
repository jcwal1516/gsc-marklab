//! Project admission and execution for patient fingerprint permutation tests.
use std::{
    collections::{BTreeMap, HashSet},
    io,
    path::{Path, PathBuf},
};

use marklab_cohort::MmdKernel;
use marklab_workflow::NodeError;
use serde::{de::DeserializeOwned, Serialize};

use super::{
    cli_schema::{CohortEnergyLimits, CohortMmdLimits},
    durable::{self, NodeContract, Source, SourceNode},
    CliError, MAXIMUM_RESULT_BYTES,
};
use crate::{
    cli_error::require_identifier,
    codecs::fingerprints::{read_fingerprints, FingerprintInput},
    cohort::{
        input::readable_decoder_error,
        output::{FunctionalGroupSummary, PopulationDesignSummary},
    },
};

const INPUT_KIND: &str = "application/vnd.marklab.source.patient-fingerprints-csv;version=1";
pub(super) const MAXIMUM_ELEMENTS: u64 = 25_000_000;
pub(super) const MAXIMUM_EVALUATIONS: u64 = 100_000_000;

pub(super) struct Analysis<S> {
    pub input_path: PathBuf,
    pub input_path_json: Vec<u8>,
    pub input: FingerprintInput,
    pub spec: S,
    pub requirements: Requirements,
}

pub(super) struct Requirements {
    pub patient_count: usize,
    pub feature_count: usize,
    group_a_count: usize,
    group_b_count: usize,
    pub block_count: Option<usize>,
    pub elements: u64,
    pub evaluations: u64,
}

impl Requirements {
    pub(super) fn matches(
        &self,
        design: &PopulationDesignSummary,
        groups: &FunctionalGroupSummary,
        feature_count: usize,
    ) -> bool {
        design.randomization_unit == "patient"
            && design.blocked == self.block_count.is_some()
            && design.null_family.as_deref() == self.block_count.map(|_| "population_independence")
            && design.block_count == self.block_count
            && groups.group_a_patients == self.group_a_count
            && groups.group_b_patients == self.group_b_count
            && feature_count == self.feature_count
    }
}

/// Model-specific parameters and diagnostics at the project boundary.
#[derive(Clone, Copy)]
pub(super) enum Method {
    Energy(CohortEnergyLimits),
    Mmd(CohortMmdLimits, MmdKernel),
}

impl Method {
    fn source_label(self) -> &'static str {
        match self {
            Self::Energy(_) => "cohort energy source",
            Self::Mmd(..) => "cohort MMD input",
        }
    }

    pub(super) fn load(
        self,
        input_path: PathBuf,
        memory_bytes: usize,
        group_a: &str,
        group_b: &str,
        permutations: usize,
    ) -> Result<PreparedInput, CliError> {
        // The MMD command checks path serialization before reading. Energy does so after admission.
        let path_json = match self {
            Self::Mmd(..) => Some(serde_json::to_vec(&input_path).map_err(|error| {
                CliError::Input(format!("input path is not serializable: {error}"))
            })?),
            Self::Energy(_) => None,
        };
        let name = match self {
            Self::Energy(_) => "cohort energy",
            Self::Mmd(..) => "cohort MMD",
        };
        let bytes = super::read_bounded(&input_path, memory_bytes, &format!("{name} input"))?;
        let source = Source::from_bytes(input_path, INPUT_KIND, &bytes)?;
        let input = read_fingerprints(bytes.as_slice()).map_err(readable_decoder_error)?;
        let requirements = self.preflight(&input, group_a, group_b, permutations)?;
        let retained = match self {
            Self::Energy(_) => {
                super::cohort_energy::retained_bytes(bytes.len(), &input, &requirements)?
            }
            Self::Mmd(..) => super::cohort_mmd::retained_bytes(bytes.len(), &requirements)?,
        };
        if retained > memory_bytes {
            return Err(CliError::Input(format!(
                "{name} retained-memory estimate {retained} exceeds budget {memory_bytes}"
            )));
        }
        source.ensure_unchanged(self.source_label())?;
        let input_path_json = match path_json {
            Some(json) => json,
            None => serde_json::to_vec(source.path()).map_err(|error| {
                CliError::Input(format!("input path is not JSON-serializable: {error}"))
            })?,
        };
        Ok(PreparedInput {
            source,
            input,
            input_path_json,
            requirements,
            method: self,
        })
    }

    fn check_dimensions(self, input: &FingerprintInput) -> Result<usize, CliError> {
        let fingerprints = &input.fingerprints;
        let patient_count = fingerprints.len();
        let (maximum_features, feature_label) = match self {
            Self::Energy(limits) => {
                if patient_count < 4 || patient_count > limits.maximum_patients {
                    return Err(CliError::Input(format!(
                        "fingerprint count is outside 4..=maximum_patients {}",
                        limits.maximum_patients
                    )));
                }
                (limits.maximum_features, "fingerprint feature name")
            }
            Self::Mmd(limits, kernel) => {
                if let MmdKernel::Rbf { bandwidth } = kernel {
                    if !bandwidth.is_finite() || bandwidth <= 0.0 {
                        return Err(CliError::Input(
                            "RBF bandwidth must be finite and positive".into(),
                        ));
                    }
                }
                if !(1..=1_000_000).contains(&patient_count) {
                    return Err(CliError::Input(
                        "MMD requires 1 to 1000000 patient fingerprints".into(),
                    ));
                }
                if patient_count > limits.maximum_patients {
                    return Err(CliError::Input(format!(
                        "cohort MMD patient count exceeds maximum_patients {}",
                        limits.maximum_patients
                    )));
                }
                (limits.maximum_features, "MMD feature name")
            }
        };
        let features = &fingerprints[0].features;
        if features.is_empty()
            || features.len() > maximum_features
            || features.iter().collect::<HashSet<_>>().len() != features.len()
        {
            return Err(CliError::Input(match self {
                Self::Energy(_) => format!("fingerprint features are invalid or exceed maximum_features {maximum_features}"),
                Self::Mmd(..) => format!("cohort MMD features must be unique, complete, nonempty, and within maximum_features {maximum_features}"),
            }));
        }
        for feature in features {
            require_identifier(feature_label, feature)?;
        }
        Ok(features.len())
    }

    fn check_work(self, patients: usize, permutations: usize) -> Result<(u64, u64), CliError> {
        let (maximum_elements, maximum_evaluations, size_error, work_error) = match self {
            Self::Energy(limits) => (
                limits.maximum_distance_elements,
                limits.maximum_energy_evaluations,
                "energy distance element count overflowed",
                "energy evaluation count overflowed",
            ),
            Self::Mmd(limits, _) => (
                limits.maximum_kernel_elements,
                limits.maximum_mmd_evaluations,
                "MMD kernel matrix size overflowed",
                "MMD permutation work overflowed",
            ),
        };
        let elements = (patients as u64)
            .checked_mul(patients as u64)
            .ok_or_else(|| CliError::Input(size_error.into()))?;
        if elements > maximum_elements {
            return Err(CliError::Input(match self {
                Self::Energy(_) => format!("{elements} energy distance elements exceed maximum_distance_elements {maximum_elements}"),
                Self::Mmd(..) => format!("MMD kernel matrix has {elements} elements, exceeding maximum_kernel_elements {maximum_elements}"),
            }));
        }
        let evaluations = elements
            .checked_mul(permutations as u64 + 1)
            .ok_or_else(|| CliError::Input(work_error.into()))?;
        if evaluations > maximum_evaluations {
            return Err(CliError::Input(match self {
                Self::Energy(_) => format!("{evaluations} energy evaluations exceed maximum_energy_evaluations {maximum_evaluations}"),
                Self::Mmd(..) => format!("MMD requires {evaluations} kernel-by-permutation evaluations, exceeding maximum_mmd_evaluations {maximum_evaluations}"),
            }));
        }
        Ok((elements, evaluations))
    }

    fn preflight(
        self,
        input: &FingerprintInput,
        group_a: &str,
        group_b: &str,
        permutations: usize,
    ) -> Result<Requirements, CliError> {
        let (prefix, patient_label, minimum_error) = match self {
            Self::Energy(_) => (
                "energy ",
                "fingerprint patient_id",
                "each energy group requires at least two patient fingerprints",
            ),
            Self::Mmd(..) => (
                "",
                "cohort MMD patient_id",
                "each group must contain at least two patient fingerprints",
            ),
        };
        let group_label = format!("{prefix}group label");
        require_identifier(&group_label, group_a)?;
        require_identifier(&group_label, group_b)?;
        if group_a == group_b {
            return Err(CliError::Input(format!(
                "{prefix}group labels must be distinct"
            )));
        }
        if !(1..=1_000_000).contains(&permutations) {
            return Err(CliError::Input(format!(
                "{prefix}permutations must be between 1 and 1000000"
            )));
        }
        let fingerprints = &input.fingerprints;
        let patient_count = fingerprints.len();
        let feature_count = self.check_dimensions(input)?;
        let mut patient_ids = HashSet::with_capacity(fingerprints.len());
        let mut group_a_count = 0;
        let mut group_b_count = 0;
        // In the order and words of the direct command's check in `marklab_cohort`.
        for fingerprint in fingerprints {
            require_identifier(patient_label, &fingerprint.patient_id)?;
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
            if fingerprint.features != fingerprints[0].features
                || fingerprint.values.len() != feature_count
            {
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
            return Err(CliError::Input(minimum_error.into()));
        }

        let block_count = self.block_count(input, group_a)?;
        let (elements, evaluations) = self.check_work(patient_count, permutations)?;
        Ok(Requirements {
            patient_count,
            feature_count,
            group_a_count,
            group_b_count,
            block_count,
            elements,
            evaluations,
        })
    }

    fn block_count(
        self,
        input: &FingerprintInput,
        group_a: &str,
    ) -> Result<Option<usize>, CliError> {
        let Some(assignments) = &input.blocks else {
            return Ok(None);
        };
        if matches!(self, Self::Mmd(..)) && assignments.len() != input.fingerprints.len() {
            return Err(CliError::Input(
                "blocked fingerprint design requires exactly one assignment per patient".into(),
            ));
        }
        let by_patient = assignments
            .iter()
            .map(|assignment| (assignment.patient_id(), assignment.block()))
            .collect::<BTreeMap<_, _>>();
        const MISMATCH: &str = "blocked fingerprint assignments do not match exact patients";
        if by_patient.len() != input.fingerprints.len() {
            return Err(CliError::Input(
                match self {
                    Self::Energy(_) => "blocked energy requires exactly one block per patient",
                    Self::Mmd(..) => MISMATCH,
                }
                .into(),
            ));
        }
        let mut groups = BTreeMap::<&str, (bool, bool)>::new();
        for row in &input.fingerprints {
            let block = by_patient.get(row.patient_id.as_str()).ok_or_else(|| {
                CliError::Input(match self {
                    Self::Energy(_) => {
                        format!("missing fingerprint block for patient {}", row.patient_id)
                    }
                    Self::Mmd(..) => MISMATCH.into(),
                })
            })?;
            let entry = groups.entry(*block).or_default();
            if row.group == group_a {
                entry.0 = true;
            } else {
                entry.1 = true;
            }
        }
        if !groups.values().any(|(a, b)| *a && *b) {
            return Err(CliError::Input(
                "fingerprint blocks are fully confounded with group".into(),
            ));
        }
        Ok(Some(groups.len()))
    }
}

pub(super) fn memory_budget(mib: usize) -> Result<usize, CliError> {
    mib.checked_mul(1024 * 1024)
        .ok_or_else(|| CliError::Input("--memory-budget-mib is too large".into()))
}

pub(super) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(super) struct PreparedInput {
    method: Method,
    source: Source,
    input: FingerprintInput,
    pub input_path_json: Vec<u8>,
    pub requirements: Requirements,
}

impl PreparedInput {
    pub(super) fn run<S, O: Serialize + DeserializeOwned>(
        self,
        project: &Path,
        out: &Path,
        contract: NodeContract,
        spec: S,
        execute: fn(&Analysis<S>) -> Result<O, NodeError>,
        validate: fn(&Analysis<S>, &O) -> Result<(), NodeError>,
    ) -> Result<(), CliError> {
        let name = contract.id;
        let schema = match self.method {
            Method::Energy(_) => "marklab.cohort_energy",
            Method::Mmd(..) => "marklab.cohort_mmd",
        };
        let analysis = Analysis {
            input_path: self.source.path().to_owned(),
            input_path_json: self.input_path_json,
            input: self.input,
            requirements: self.requirements,
            spec,
        };
        let node = SourceNode::new(
            contract,
            self.method.source_label(),
            vec![self.source],
            analysis,
            execute,
            validate,
        )?;
        let run = durable::execute_node(project, &node, (schema, 1), MAXIMUM_RESULT_BYTES)?;
        durable::publish(name, out, &run.output, run.cache_status)
    }
}
