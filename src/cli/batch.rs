use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use serde::de::DeserializeOwned;

use crate::{
    bounded_file,
    io::{bounded_input_error, MAXIMUM_SPECIFICATION_BYTES},
    MarklabError, Result,
};
#[cfg(feature = "parallel")]
use crate::{AnalysisConfig, ThreadSetting};

use super::{analyze, batch_output_path, AnalyzeRequest, ManifestRow, ObservabilityOptions};

pub(super) fn run(
    manifest: PathBuf,
    config: PathBuf,
    out: PathBuf,
    threads: Option<usize>,
) -> Result<()> {
    let rows = plan_output_dirs(
        &manifest,
        &out,
        read_manifest_rows::<ManifestRow>(&manifest, "batch manifest")?,
        |row| row.id.as_str(),
    )?
    .into_iter()
    .map(|(_, row, row_out)| (row, row_out))
    .collect::<Vec<_>>();
    #[cfg(feature = "parallel")]
    let batch_threads = batch_thread_count(&config, threads)?;

    #[cfg(feature = "parallel")]
    if rows.len() > 1 && batch_threads > 1 {
        use rayon::prelude::*;

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(batch_threads)
            .thread_name(|i| format!("marklab-batch-{i}"))
            .build()
            .map_err(|error| MarklabError::Compute(error.to_string()))?;

        return pool.install(|| {
            rows.into_par_iter().try_for_each(|(row, row_out)| {
                analyze::run(AnalyzeRequest {
                    cells: row.cells,
                    mask: row.mask,
                    config: config.clone(),
                    out: row_out,
                    threads: Some(1),
                    observability: ObservabilityOptions::default(),
                    heap_profile: None,
                })
            })
        });
    }

    for (row, row_out) in rows {
        analyze::run(AnalyzeRequest {
            cells: row.cells,
            mask: row.mask,
            config: config.clone(),
            out: row_out,
            threads,
            observability: ObservabilityOptions::default(),
            heap_profile: None,
        })?;
    }
    Ok(())
}

/// Read every row of a batch manifest with its row number (the header is row 1), within the
/// specification limit both batch commands apply to their manifests.
pub(super) fn read_manifest_rows<T: DeserializeOwned>(
    manifest: &Path,
    description: &str,
) -> Result<Vec<(usize, T)>> {
    let bytes = bounded_file::read(manifest, MAXIMUM_SPECIFICATION_BYTES)
        .map_err(|error| bounded_input_error(manifest, description, error))?;
    let mut reader = ::csv::Reader::from_reader(bytes.as_slice());
    let mut rows = Vec::new();
    for (index, row) in reader.deserialize::<T>().enumerate() {
        rows.push((index + 2, row?));
    }
    Ok(rows)
}

/// Resolve every row's output directory under `out` before any row runs, so a manifest with an
/// unsafe id, or an id two rows share, writes nothing.
pub(super) fn plan_output_dirs<T>(
    manifest: &Path,
    out: &Path,
    rows: Vec<(usize, T)>,
    id: impl Fn(&T) -> &str,
) -> Result<Vec<(usize, T, PathBuf)>> {
    let mut first_rows = HashMap::with_capacity(rows.len());
    let mut planned = Vec::with_capacity(rows.len());
    for (row_number, row) in rows {
        let row_id = id(&row);
        let row_out = batch_output_path(out, row_id).map_err(|error| {
            MarklabError::Validation(format!(
                "{} row {}: {error}",
                manifest.display(),
                row_number
            ))
        })?;
        if let Some(first) = first_rows.insert(row_id.to_owned(), row_number) {
            bail!(
                "{}: id `{}` appears in both row {first} and row {row_number}",
                manifest.display(),
                row_id
            );
        }
        planned.push((row_number, row, row_out));
    }
    Ok(planned)
}

#[cfg(feature = "parallel")]
fn batch_thread_count(config: &Path, threads: Option<usize>) -> Result<usize> {
    let mut config = AnalysisConfig::from_toml_path(config)?;
    if let Some(threads) = threads {
        config.performance.threads = ThreadSetting::Count(threads);
    }
    if config.performance.strict_repro {
        return Ok(1);
    }

    let thread_count = match config.performance.threads {
        ThreadSetting::Auto => std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1),
        ThreadSetting::Count(count) => count.max(1),
    };
    Ok(thread_count)
}
