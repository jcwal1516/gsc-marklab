use std::path::PathBuf;

use crate::{
    common::identifier_error,
    output::read_result_document_path_or_dir,
    prepost::{compare_marked_prepost, compare_marked_prepost_for_patient},
    MarklabError, OutputWriter, PatientId, Result, ResultDocument,
};

pub(super) fn run(
    pre: PathBuf,
    post: PathBuf,
    patient_id: Option<String>,
    out: PathBuf,
) -> Result<()> {
    let declared_patient = declared_patient(patient_id)?;
    let pre_result = read_result_document_path_or_dir(&pre)?.into_marked_pattern()?;
    let post_result = read_result_document_path_or_dir(&post)?.into_marked_pattern()?;
    let delta = match &declared_patient {
        Some(patient_id) => {
            compare_marked_prepost_for_patient(&pre_result, &post_result, patient_id)
        }
        None => compare_marked_prepost(&pre_result, &post_result),
    };
    let document = ResultDocument::marked_prepost(delta);

    OutputWriter::write_comparison_transaction(&document, out, |_| Ok(()))
}

/// `--patient-id`, the caller's declaration that both analyses sample the same lesion of one
/// patient, before and after treatment.
pub(in crate::cli) fn declared_patient(value: Option<String>) -> Result<Option<PatientId>> {
    value
        .map(|value| {
            PatientId::new(value)
                .map_err(|_| MarklabError::Validation(identifier_error("--patient-id")))
        })
        .transpose()
}
