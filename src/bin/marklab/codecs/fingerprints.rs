use marklab_cohort::{Fingerprint, PatientExchangeabilityBlock};

use super::patient_vectors::read_patient_vectors;
use crate::cli_error::CliError;

#[derive(Clone)]
pub(crate) struct FingerprintInput {
    pub(crate) fingerprints: Vec<Fingerprint>,
    pub(crate) blocks: Option<Vec<PatientExchangeabilityBlock>>,
}

pub(crate) fn read_fingerprints(input: impl std::io::Read) -> Result<FingerprintInput, CliError> {
    let input = read_patient_vectors(input, "feature", "fingerprint")?;
    Ok(FingerprintInput {
        fingerprints: input
            .patients
            .into_iter()
            .map(|patient| Fingerprint {
                patient_id: patient.patient_id,
                group: patient.group,
                features: patient.names,
                values: patient.values,
            })
            .collect(),
        blocks: input.blocks,
    })
}
