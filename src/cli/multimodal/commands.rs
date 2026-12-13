use std::path::{Path, PathBuf};

use crate::{
    common::{bounded_label, identifier_error},
    output::read_result_document_path_or_dir,
    prepost::{compare_multimodal_prepost, compare_multimodal_prepost_for_patient},
    MarklabError, MultimodalResult, OutputWriter, PatientId, Result, ResultDocument,
};

use super::super::{
    batch::{plan_output_dirs, read_manifest_rows},
    HeInputFormat, MultimodalAnalyzeRequest, MultimodalManifestRow,
};

pub(in crate::cli) fn prepost(
    pre: PathBuf,
    post: PathBuf,
    declared_patient: Option<PatientId>,
    out: PathBuf,
) -> Result<()> {
    let pre_result = read_analysis_result_path_or_dir(&pre)?;
    let post_result = read_analysis_result_path_or_dir(&post)?;
    if pre_result.registration.value().is_none() && pre_result.fused_cell_summary.value().is_none()
    {
        bail!("multimodal prepost requires a multimodal pre result");
    }
    if post_result.registration.value().is_none()
        && post_result.fused_cell_summary.value().is_none()
    {
        bail!("multimodal prepost requires a multimodal post result");
    }

    let delta = match &declared_patient {
        Some(patient_id) => {
            compare_multimodal_prepost_for_patient(&pre_result, &post_result, None, patient_id)
        }
        None => compare_multimodal_prepost(&pre_result, &post_result),
    };
    let document = ResultDocument::multimodal_prepost(delta);
    OutputWriter::write_comparison_transaction(&document, out, |staging| {
        super::analyze::write_pretty_json(
            &staging.join("pre_result_summary.json"),
            &pre_result.fused_cell_summary,
        )?;
        super::analyze::write_pretty_json(
            &staging.join("post_result_summary.json"),
            &post_result.fused_cell_summary,
        )
    })
}

pub(in crate::cli) fn batch(manifest: PathBuf, out: PathBuf) -> Result<()> {
    // Every row is read and its output resolved before any row runs, so a malformed or repeated
    // row writes nothing.
    let planned = plan_output_dirs(
        &manifest,
        &out,
        read_manifest_rows::<MultimodalManifestRow>(&manifest, "multimodal batch manifest")?,
        |row| row.id.as_str(),
    )?;
    for (row_number, row, row_out) in planned {
        if option_path_is_present(&row.pre) || option_path_is_present(&row.post) {
            let pre = required_manifest_path(&manifest, row_number, "pre", &row.pre)?;
            let post = required_manifest_path(&manifest, row_number, "post", &row.post)?;
            let declared_patient = row
                .patient_id
                .map(|value| {
                    PatientId::new(value).map_err(|_| {
                        MarklabError::Validation(identifier_error(format_args!(
                            "{} row {}: patient_id",
                            manifest.display(),
                            row_number
                        )))
                    })
                })
                .transpose()?;
            prepost(pre, post, declared_patient, row_out)?;
        } else if row.patient_id.is_some() {
            bail!(
                "{} row {}: patient_id applies only to rows with pre and post",
                manifest.display(),
                row_number
            );
        } else {
            let he_cells =
                required_manifest_path(&manifest, row_number, "he_cells", &row.he_cells)?;
            let ihc_cells =
                required_manifest_path(&manifest, row_number, "ihc_cells", &row.ihc_cells)?;
            let landmarks =
                required_manifest_path(&manifest, row_number, "landmarks", &row.landmarks)?;
            let config = required_manifest_path(&manifest, row_number, "config", &row.config)?;
            let case_id = required_manifest_id(&manifest, row_number, "case_id", row.case_id)?;
            let timepoint =
                required_manifest_id(&manifest, row_number, "timepoint", row.timepoint)?;
            let protein = required_manifest_id(&manifest, row_number, "protein", row.protein)?;
            super::analyze::run(MultimodalAnalyzeRequest {
                he_cells,
                ihc_cells,
                landmarks,
                config,
                out: row_out,
                case_id,
                timepoint,
                protein,
                he_format: HeInputFormat::HeCsv,
                cellvit_min_probability: 0.5,
            })?;
        }
    }
    Ok(())
}

/// A required manifest identifier, rejected rather than trimmed when it breaks the rule.
fn required_manifest_id(
    manifest: &Path,
    row_number: usize,
    field: &str,
    value: Option<String>,
) -> Result<String> {
    match value {
        Some(value) if bounded_label(&value) => Ok(value),
        Some(value) if !value.is_empty() => Err(MarklabError::Validation(identifier_error(
            format_args!("{} row {}: {}", manifest.display(), row_number, field),
        ))),
        _ => bail!(
            "{} row {}: {} is required",
            manifest.display(),
            row_number,
            field
        ),
    }
}

fn required_manifest_path(
    manifest: &Path,
    row_number: usize,
    field: &str,
    value: &Option<PathBuf>,
) -> Result<PathBuf> {
    match value {
        Some(path) if !path.as_os_str().is_empty() => Ok(path.clone()),
        _ => bail!(
            "{} row {}: {} is required",
            manifest.display(),
            row_number,
            field
        ),
    }
}

fn option_path_is_present(value: &Option<PathBuf>) -> bool {
    value
        .as_ref()
        .is_some_and(|path| !path.as_os_str().is_empty())
}

fn read_analysis_result_path_or_dir(path: &Path) -> Result<MultimodalResult> {
    read_result_document_path_or_dir(path)?.into_multimodal()
}
