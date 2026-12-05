//! File-backed slides of a version 2 recipe: native CSV or Parquet cell tables read as
//! `analyze` reads them, qualified like the Python client and sorted by cell ID.

use super::model::ChannelKind;

/// A native cell-table column a declared channel may read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum NativeColumn {
    Mark,
    MarkProbability,
    TumorProbability,
    NucleusAreaUm2,
    LocalDabOd,
    LocalHematoxylinOd,
    HistologicCompartment,
    SlideRegion,
    BlockId,
    StainBatch,
}

impl NativeColumn {
    pub(super) fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "mark" => Self::Mark,
            "mark_probability" => Self::MarkProbability,
            "tumor_probability" => Self::TumorProbability,
            "nucleus_area_um2" => Self::NucleusAreaUm2,
            "local_dab_od" => Self::LocalDabOd,
            "local_hematoxylin_od" => Self::LocalHematoxylinOd,
            "histologic_compartment" => Self::HistologicCompartment,
            "slide_region" => Self::SlideRegion,
            "block_id" => Self::BlockId,
            "stain_batch" => Self::StainBatch,
            _ => return None,
        })
    }

    /// The channel kind the column's values have.
    pub(super) fn kind(self) -> ChannelKind {
        match self {
            Self::Mark => ChannelKind::Binary,
            Self::MarkProbability
            | Self::TumorProbability
            | Self::NucleusAreaUm2
            | Self::LocalDabOd
            | Self::LocalHematoxylinOd => ChannelKind::Continuous,
            Self::HistologicCompartment | Self::SlideRegion | Self::BlockId | Self::StainBatch => {
                ChannelKind::Categorical
            }
        }
    }
}

/// The channel kind as the recipe spells it.
pub(super) fn kind_name(kind: ChannelKind) -> &'static str {
    match kind {
        ChannelKind::Continuous => "continuous",
        ChannelKind::Binary => "binary",
        ChannelKind::Categorical => "categorical",
    }
}

#[cfg(any(feature = "csv", feature = "parquet"))]
pub(super) use reader::read_cell_rows;

/// Without the CSV and Parquet readers no cell table can be read.
#[cfg(not(any(feature = "csv", feature = "parquet")))]
pub(super) fn read_cell_rows(
    _slide: &super::model::CellTableSlide,
    path: &std::path::Path,
    _window: &crate::ObservationWindow2D,
    _channels: &[super::model::Channel],
    _budget: &mut super::preparation::CellBudget,
) -> crate::Result<(
    super::preparation::CellRows,
    super::preparation::FileIdentity,
)> {
    crate::io::cell_table_source_name(path)?;
    Err(crate::MarklabError::Schema(
        "cell tables need the csv or parquet feature".into(),
    ))
}

#[cfg(any(feature = "csv", feature = "parquet"))]
mod reader {
    use std::{
        collections::BTreeMap,
        fs::File,
        io::{Seek, SeekFrom},
        path::Path,
    };

    use marklab_project::ContentDigest;

    use super::NativeColumn;
    use crate::{
        bounded_file::{self, BoundedFileError, BoundedReader},
        io::{
            bounded_input_error, checked_finite, checked_positive, checked_probability,
            validate_decoded_row, visit_cell_table, CellRetention, DecodedCellRow,
            MAXIMUM_CELL_TABLE_BYTES,
        },
        MarklabError, ObservationWindow2D, Result,
    };

    use super::super::{
        model::{CellTableSlide, Channel},
        preparation::{CellBudget, CellRows, FileIdentity},
    };

    /// The rows of `slide`'s cell table at `path` that `analyze` would retain inside `window`,
    /// with cell IDs qualified as the Python client qualifies them,
    /// `"{UTF-8 byte length of slide_id}:{slide_id}:{cell_id}"`, and sorted by them, plus the
    /// table's identity. Each retained row is charged to `budget` before it is kept.
    pub(in super::super) fn read_cell_rows(
        slide: &CellTableSlide,
        path: &Path,
        window: &ObservationWindow2D,
        channels: &[Channel],
        budget: &mut CellBudget,
    ) -> Result<(CellRows, FileIdentity)> {
        let source_name = crate::io::cell_table_source_name(path)?;
        let columns = channels
            .iter()
            .map(|channel| {
                slide
                    .cells
                    .columns
                    .get(&channel.id)
                    .and_then(|column| NativeColumn::parse(column))
                    .ok_or_else(|| {
                        MarklabError::Validation(format!(
                            "channel {} has no mappable cell-table column",
                            channel.id
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let (file, identity) = open_hashed(path)?;
        let mut rows = Retained {
            source_name,
            prefix: format!("{}:{}:", slide.slide_id.len(), slide.slide_id),
            window,
            channels,
            columns,
            budget,
            retention: CellRetention::default(),
            group: None,
            slide_id: None,
            cell_ids: Vec::new(),
            coordinates: Vec::new(),
            values: vec![Vec::new(); channels.len()],
        };
        visit_cell_table(path, file, MAXIMUM_CELL_TABLE_BYTES, |row, row_number| {
            rows.push(row, row_number)
        })?;
        Ok((rows.finish()?, identity))
    }

    /// The rows of one table kept so far, in file order.
    struct Retained<'a> {
        source_name: &'static str,
        prefix: String,
        window: &'a ObservationWindow2D,
        channels: &'a [Channel],
        columns: Vec<NativeColumn>,
        budget: &'a mut CellBudget,
        retention: CellRetention,
        group: Option<[String; 3]>,
        slide_id: Option<String>,
        cell_ids: Vec<String>,
        coordinates: Vec<[f64; 2]>,
        values: Vec<Vec<Option<f64>>>,
    }

    impl Retained<'_> {
        fn push(&mut self, mut row: DecodedCellRow, row_number: usize) -> Result<()> {
            let source_name = self.source_name;
            validate_decoded_row(&mut row, source_name, row_number)?;
            let cell_id = row
                .cell_id
                .as_deref()
                .filter(|id| !id.is_empty())
                .ok_or_else(|| {
                    MarklabError::Schema(format!("{source_name} row {row_number} has no cell_id"))
                })?;
            if let Some(slide_id) = &row.slide_id {
                match &self.slide_id {
                    Some(first) if first != slide_id => {
                        return Err(MarklabError::Schema(format!(
                            "{source_name} rows carry more than one slide_id ({first} and {slide_id}); a file-backed slide's table holds one slide"
                        )))
                    }
                    Some(_) => {}
                    None => self.slide_id = Some(slide_id.clone()),
                }
            }
            let window = self.window;
            if !self.retention.retains(&row, |x, y| window.contains(x, y)) {
                return Ok(());
            }
            let group = [&row.case_id, &row.timepoint, &row.protein];
            match &self.group {
                Some(first) if first.iter().ne(group) => {
                    return Err(MarklabError::Schema(format!(
                        "{source_name} input must contain one case_id/timepoint/protein group"
                    )))
                }
                Some(_) => {}
                None => self.group = Some(group.map(String::clone)),
            }
            let qualified = format!("{}{cell_id}", self.prefix);
            self.budget
                .admit(self.cell_ids.len() + 1, qualified.len())?;
            for ((column, channel), values) in
                self.columns.iter().zip(self.channels).zip(&mut self.values)
            {
                values.push(observation(
                    *column,
                    channel,
                    &row,
                    source_name,
                    row_number,
                )?);
            }
            self.cell_ids.push(qualified);
            self.coordinates.push([row.x_um, row.y_um]);
            Ok(())
        }

        /// The kept rows sorted by qualified cell ID; a repeated ID is an error.
        fn finish(mut self) -> Result<CellRows> {
            let ids = &self.cell_ids;
            let mut order = (0..ids.len()).collect::<Vec<_>>();
            order.sort_unstable_by(|left, right| ids[*left].cmp(&ids[*right]));
            if let Some(pair) = order.windows(2).find(|pair| ids[pair[0]] == ids[pair[1]]) {
                return Err(MarklabError::Schema(format!(
                    "{} cell_id {} appears more than once",
                    self.source_name,
                    &ids[pair[0]][self.prefix.len()..]
                )));
            }
            let observations = self
                .channels
                .iter()
                .zip(&self.values)
                .map(|(channel, values)| {
                    let sorted = order.iter().map(|row| values[*row]).collect();
                    (channel.id.clone(), sorted)
                })
                .collect::<BTreeMap<_, _>>();
            Ok(CellRows {
                cell_ids: order
                    .iter()
                    .map(|row| std::mem::take(&mut self.cell_ids[*row]))
                    .collect(),
                coordinates_um: order.iter().map(|row| self.coordinates[*row]).collect(),
                observations,
            })
        }
    }

    /// Open the table, hash all of it, and rewind the same handle for decoding, so the digest
    /// covers the bytes that are decoded.
    fn open_hashed(path: &Path) -> Result<(File, FileIdentity)> {
        let limit = MAXIMUM_CELL_TABLE_BYTES;
        let mut file = bounded_file::open(path, limit)
            .map_err(|error| bounded_input_error(path, "file", error))?;
        let mut digest = ContentDigest::builder();
        let mut reader = BoundedReader::new(&file, limit);
        if let Err(source) = std::io::copy(&mut reader, &mut digest) {
            return Err(if reader.exceeded() {
                bounded_input_error(path, "file", BoundedFileError::TooLarge { limit })
            } else {
                MarklabError::io(path, source)
            });
        }
        let (digest, byte_len) = digest.finish();
        file.seek(SeekFrom::Start(0))
            .map_err(|source| MarklabError::io(path, source))?;
        Ok((file, FileIdentity { digest, byte_len }))
    }

    /// One row's value of `channel` from its native `column`; an absent value is missing.
    fn observation(
        column: NativeColumn,
        channel: &Channel,
        row: &DecodedCellRow,
        source_name: &str,
        row_number: usize,
    ) -> Result<Option<f64>> {
        let number = |value: Option<f32>, check: fn(f32, &str) -> Result<f32>, name: &str| {
            value
                .map(|value| check(value, name).map(f64::from))
                .transpose()
        };
        let level = |value: &Option<String>, name: &str| {
            value
                .as_deref()
                .map(|value| {
                    channel
                        .levels
                        .iter()
                        .position(|level| level == value)
                        .map(|code| code as f64)
                        .ok_or_else(|| {
                            MarklabError::Schema(format!(
                                "{source_name} row {row_number} {name} value {value} is not a declared level of channel {}",
                                channel.id
                            ))
                        })
                })
                .transpose()
        };
        match column {
            NativeColumn::Mark => Ok(Some(f64::from(row.mark))),
            NativeColumn::MarkProbability => number(
                row.mark_probability,
                checked_probability,
                "mark_probability",
            ),
            NativeColumn::TumorProbability => number(
                row.tumor_probability,
                checked_probability,
                "tumor_probability",
            ),
            NativeColumn::NucleusAreaUm2 => {
                number(row.nucleus_area_um2, checked_positive, "nucleus_area_um2")
            }
            NativeColumn::LocalDabOd => number(row.local_dab_od, checked_finite, "local_dab_od"),
            NativeColumn::LocalHematoxylinOd => number(
                row.local_hematoxylin_od,
                checked_finite,
                "local_hematoxylin_od",
            ),
            NativeColumn::HistologicCompartment => {
                level(&row.histologic_compartment, "histologic_compartment")
            }
            NativeColumn::SlideRegion => level(&row.slide_region, "slide_region"),
            NativeColumn::BlockId => level(&row.block_id, "block_id"),
            NativeColumn::StainBatch => level(&row.stain_batch, "stain_batch"),
        }
    }
}
