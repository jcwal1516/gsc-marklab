#[cfg(feature = "csv")]
pub mod csv;
pub mod geojson;
#[cfg(feature = "cli")]
pub mod intermediates;
#[cfg(feature = "parquet")]
pub mod parquet;
#[cfg(any(feature = "csv", feature = "parquet"))]
mod pattern_builder;
pub mod report;
#[cfg(any(feature = "csv", feature = "parquet"))]
mod row;

#[cfg(all(test, feature = "parquet"))]
mod parquet_tests;

#[cfg(any(feature = "csv", feature = "parquet"))]
pub(crate) use pattern_builder::{conflicting_slide_id, validate_decoded_row, CellRetention};
#[cfg(any(feature = "csv", feature = "parquet"))]
pub(crate) use row::DecodedCellRow;

use std::{path::Path, time::Duration};

use crate::{
    bounded_file::{self, BoundedFileError},
    data::Pattern,
    errors::{MarklabError, Result},
    geom::mask::TumorMask,
};

/// Cell tables read without a caller memory budget are capped at this size.
#[cfg(any(feature = "csv", feature = "parquet"))]
pub(crate) const MAXIMUM_CELL_TABLE_BYTES: u64 = 1024 * 1024 * 1024;
/// Configuration files, manifests and result documents are capped like other specifications.
pub(crate) const MAXIMUM_SPECIFICATION_BYTES: u64 = 16 * 1024 * 1024;

/// Called with the number of retained cells, including the one about to be retained; an error
/// stops the load at that row instead of after the whole table has been read.
pub(crate) type RetainedCellAdmission<'a> = &'a dyn Fn(usize) -> Result<()>;

/// Read a regular file of at most `maximum_bytes` as UTF-8 text.
pub(crate) fn read_bounded_text(path: &Path, maximum_bytes: u64, label: &str) -> Result<String> {
    let bytes = bounded_file::read(path, maximum_bytes)
        .map_err(|error| bounded_input_error(path, label, error))?;
    String::from_utf8(bytes).map_err(|_| {
        MarklabError::io(
            path,
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "stream did not contain valid UTF-8",
            ),
        )
    })
}

/// Map a bounded open or read failure of the `label` input at `path`.
pub(crate) fn bounded_input_error(
    path: &Path,
    label: &str,
    error: BoundedFileError,
) -> MarklabError {
    match error {
        BoundedFileError::NotRegular => {
            MarklabError::Validation(format!("{label} {} must be a regular file", path.display()))
        }
        BoundedFileError::TooLarge { limit } => MarklabError::Validation(format!(
            "{label} {} exceeds the {limit}-byte limit",
            path.display()
        )),
        BoundedFileError::Io(source) => MarklabError::io(path, source),
    }
}

/// Timings for format decoding/filtering and indexed geometry finalization.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PatternLoadDiagnostics {
    /// Time spent decoding physical rows, validating/filtering them, and building retained arrays.
    pub decode_and_filter: Duration,
    /// Time spent building the spatial index and evaluating mean nearest-neighbor distance.
    pub nearest_neighbor: Duration,
}

/// A validated domain pattern together with input-adapter timings.
#[derive(Clone, Debug, PartialEq)]
pub struct PatternLoadResult {
    pub pattern: Pattern,
    pub diagnostics: PatternLoadDiagnostics,
}

/// Filesystem input adapter that builds validated [`Pattern`] values against one tumor mask.
#[derive(Clone, Copy, Debug)]
pub struct PatternLoader<'mask> {
    mask: &'mask TumorMask,
}

impl<'mask> PatternLoader<'mask> {
    /// Bind subsequent cell-table loads to `mask`.
    pub fn new(mask: &'mask TumorMask) -> Self {
        Self { mask }
    }

    /// Decode and validate a `.csv` or `.parquet` cell table.
    pub fn load(&self, path: impl AsRef<Path>) -> Result<Pattern> {
        Ok(self.load_with_diagnostics(path)?.pattern)
    }

    /// Decode a cell table while retaining adapter-stage timings.
    pub fn load_with_diagnostics(&self, path: impl AsRef<Path>) -> Result<PatternLoadResult> {
        load_cells(path.as_ref(), self.mask, false, None)
    }

    /// Decode a cell table, stopping as soon as `admit` refuses a retained cell.
    #[cfg(feature = "cli")]
    pub(crate) fn load_within(
        &self,
        path: &Path,
        admit: RetainedCellAdmission<'_>,
    ) -> Result<PatternLoadResult> {
        load_cells(path, self.mask, false, Some(admit))
    }

    /// Load cells for the classical point-pattern commands, which accept sparse patterns,
    /// stopping as soon as `admit` refuses a retained cell.
    #[cfg(feature = "cli")]
    pub(crate) fn load_classical(
        &self,
        path: impl AsRef<Path>,
        admit: RetainedCellAdmission<'_>,
    ) -> Result<Pattern> {
        Ok(load_cells(path.as_ref(), self.mask, true, Some(admit))?.pattern)
    }
}

fn load_cells(
    path: &Path,
    mask: &TumorMask,
    allow_sparse: bool,
    admit: Option<RetainedCellAdmission<'_>>,
) -> Result<PatternLoadResult> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("csv") => load_csv_path(path, mask, allow_sparse, admit),
        Some("parquet") => load_parquet_path(path, mask, allow_sparse, admit),
        _ => Err(MarklabError::Schema(
            "cell input extension must be .parquet or .csv".into(),
        )),
    }
}

/// How `analyze` names the cell table at `path` in its messages, `"CSV"` or `"Parquet"`, by
/// extension. Fails as `analyze` does for any other extension or a reader this build leaves out.
pub(crate) fn cell_table_source_name(path: &Path) -> Result<&'static str> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("csv") if cfg!(feature = "csv") => Ok("CSV"),
        Some("csv") => Err(MarklabError::Schema(
            "CSV input support is disabled; enable the csv feature".into(),
        )),
        Some("parquet") if cfg!(feature = "parquet") => Ok("Parquet"),
        Some("parquet") => Err(MarklabError::Schema(
            "Parquet input support is disabled; enable the parquet feature".into(),
        )),
        _ => Err(MarklabError::Schema(
            "cell input extension must be .parquet or .csv".into(),
        )),
    }
}

/// Decode every row of the cell table `file`, opened from `path`, as `analyze` decodes it. A CSV
/// table fails once more than `maximum_bytes` arrive; the caller bounds a Parquet file at open.
#[cfg(any(feature = "csv", feature = "parquet"))]
pub(crate) fn visit_cell_table(
    path: &Path,
    file: std::fs::File,
    maximum_bytes: u64,
    visit: impl FnMut(DecodedCellRow, usize) -> Result<()>,
) -> Result<()> {
    let source_name = cell_table_source_name(path)?;
    #[cfg(feature = "csv")]
    if source_name == "CSV" {
        return csv::visit_decoded_file(path, file, maximum_bytes, visit);
    }
    #[cfg(not(feature = "csv"))]
    let _ = maximum_bytes;
    #[cfg(feature = "parquet")]
    if source_name == "Parquet" {
        return parquet::loader::visit_decoded_file(file, visit);
    }
    Err(MarklabError::Schema(format!(
        "{source_name} input support is disabled"
    )))
}

#[cfg(any(feature = "csv", feature = "parquet"))]
pub(crate) fn checked_probability(value: f32, column: &str) -> Result<f32> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(MarklabError::Schema(format!(
            "{column} must be finite and in [0, 1]"
        )))
    }
}

#[cfg(any(feature = "csv", feature = "parquet"))]
pub(crate) fn checked_positive(value: f32, column: &str) -> Result<f32> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MarklabError::Schema(format!(
            "{column} must be finite and greater than 0"
        )))
    }
}

#[cfg(any(feature = "csv", feature = "parquet"))]
pub(crate) fn checked_finite(value: f32, column: &str) -> Result<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MarklabError::Schema(format!("{column} must be finite")))
    }
}

#[cfg(feature = "csv")]
fn load_csv_path(
    path: &Path,
    mask: &TumorMask,
    allow_sparse: bool,
    admit: Option<RetainedCellAdmission<'_>>,
) -> Result<PatternLoadResult> {
    csv::load_pattern_csv_with_builder(
        path,
        pattern_builder::PatternBuilder::with_sparse_policy(mask, "CSV", allow_sparse)
            .with_retained_admission(admit),
    )
}

#[cfg(not(feature = "csv"))]
fn load_csv_path(
    _path: &Path,
    _mask: &TumorMask,
    _allow_sparse: bool,
    _admit: Option<RetainedCellAdmission<'_>>,
) -> Result<PatternLoadResult> {
    Err(MarklabError::Schema(
        "CSV input support is disabled; enable the csv feature".into(),
    ))
}

#[cfg(feature = "parquet")]
fn load_parquet_path(
    path: &Path,
    mask: &TumorMask,
    allow_sparse: bool,
    admit: Option<RetainedCellAdmission<'_>>,
) -> Result<PatternLoadResult> {
    parquet::loader::load_pattern_parquet_with_builder(
        path,
        pattern_builder::PatternBuilder::with_sparse_policy(mask, "Parquet", allow_sparse)
            .with_retained_admission(admit),
    )
}

#[cfg(not(feature = "parquet"))]
fn load_parquet_path(
    _path: &Path,
    _mask: &TumorMask,
    _allow_sparse: bool,
    _admit: Option<RetainedCellAdmission<'_>>,
) -> Result<PatternLoadResult> {
    Err(MarklabError::Schema(
        "Parquet input support is disabled; enable the parquet feature".into(),
    ))
}
