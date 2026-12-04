use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use crate::{
    bounded_file,
    common::{bounded_label, identifier_error},
    io::{bounded_input_error, MAXIMUM_SPECIFICATION_BYTES},
    output::read_result_document_path_or_dir,
    prepost::compare_multimodal_prepost,
    MarklabError, MultimodalResult, OutputWriter, Result, ResultDocument,
};

use super::super::{
    batch_output_path, HeInputFormat, MultimodalAnalyzeRequest, MultimodalManifestRow,
};

pub(in crate::cli) fn prepost(pre: PathBuf, post: PathBuf, out: PathBuf) -> Result<()> {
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

    let delta = compare_multimodal_prepost(&pre_result, &post_result);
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
    let rows = read_manifest_rows(&manifest)?;
    let mut first_rows = HashMap::with_capacity(rows.len());
    let mut planned = Vec::with_capacity(rows.len());
    for (row_number, row) in rows {
        let row_out = batch_output_path(&out, &row.id).map_err(|error| {
            MarklabError::Validation(format!(
                "{} row {}: {error}",
                manifest.display(),
                row_number
            ))
        })?;
        if let Some(first) = first_rows.insert(row.id.clone(), row_number) {
            bail!(
                "{}: id `{}` appears in both row {first} and row {row_number}",
                manifest.display(),
                row.id
            );
        }
        planned.push((row_number, row, row_out));
    }
    for (row_number, row, row_out) in planned {
        if option_path_is_present(&row.pre) || option_path_is_present(&row.post) {
            let pre = required_manifest_path(&manifest, row_number, "pre", &row.pre)?;
            let post = required_manifest_path(&manifest, row_number, "post", &row.post)?;
            prepost(pre, post, row_out)?;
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

/// Read every manifest row with its row number (the header is row 1) within the specification
/// limit that `marklab batch` also applies to its manifest.
fn read_manifest_rows(manifest: &Path) -> Result<Vec<(usize, MultimodalManifestRow)>> {
    let bytes = bounded_file::read(manifest, MAXIMUM_SPECIFICATION_BYTES)
        .map_err(|error| bounded_input_error(manifest, "multimodal batch manifest", error))?;
    let mut reader = csv::Reader::from_reader(bytes.as_slice());
    let mut rows = Vec::new();
    for (index, row) in reader.deserialize::<MultimodalManifestRow>().enumerate() {
        rows.push((index + 2, row?));
    }
    Ok(rows)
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
