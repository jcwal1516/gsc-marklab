use std::io::{Read, Seek};

use crate::{
    compact::BoundedCompactProtocol,
    error::{invalid, truncated, unsupported, ParquetError, Result},
    format::{self, CompressionCodec, KeyValue, TSerializable, Type},
    source::{FileSource, Source},
};

pub(crate) const MAGIC: &[u8; 4] = b"PAR1";
const ENCRYPTED_MAGIC: &[u8; 4] = b"PARE";
const TRAILER_BYTES: usize = 8;
const MAXIMUM_FOOTER_BYTES: usize = 256 * 1024 * 1024;

/// The part of a footer that reading needs.
#[derive(Clone, Debug)]
pub struct ParquetMetaData {
    num_rows: i64,
    key_value_metadata: Option<Vec<KeyValue>>,
    row_groups: Vec<RowGroupMetaData>,
}

#[derive(Clone, Debug)]
pub struct RowGroupMetaData {
    num_rows: i64,
    columns: Vec<ColumnChunkMetaData>,
}

#[derive(Clone, Copy, Debug)]
pub struct ColumnChunkMetaData {
    pub(crate) physical_type: Type,
    pub(crate) codec: CompressionCodec,
    data_page_offset: i64,
    dictionary_page_offset: Option<i64>,
    compressed_size: i64,
}

impl ParquetMetaData {
    pub fn num_rows(&self) -> i64 {
        self.num_rows
    }

    pub fn key_value_metadata(&self) -> Option<&Vec<KeyValue>> {
        self.key_value_metadata.as_ref()
    }

    pub fn row_groups(&self) -> &[RowGroupMetaData] {
        &self.row_groups
    }

    pub(crate) fn into_row_groups(self) -> Vec<RowGroupMetaData> {
        self.row_groups
    }

    /// Bytes held by this value, on the heap and inline.
    pub fn memory_size(&self) -> usize {
        let entries = self.key_value_metadata.iter().flatten();
        let columns = self.row_groups.iter().map(|group| group.columns.len());
        size_of::<Self>()
            + entries
                .map(|entry| {
                    let value = entry.value.as_ref().map_or(0, String::len);
                    size_of::<KeyValue>() + entry.key.len() + value
                })
                .sum::<usize>()
            + size_of_val(self.row_groups.as_slice())
            + columns.sum::<usize>() * size_of::<ColumnChunkMetaData>()
    }
}

impl TryFrom<format::FileMetaData> for ParquetMetaData {
    type Error = ParquetError;

    fn try_from(raw: format::FileMetaData) -> Result<Self> {
        // Collecting could keep the larger allocations of the raw values alive.
        let mut row_groups = Vec::with_capacity(raw.row_groups.len());
        for group in raw.row_groups {
            let mut columns = Vec::with_capacity(group.columns.len());
            for column in group.columns {
                if column.file_path.is_some() {
                    return Err(unsupported("a column stored in another file"));
                }
                let metadata = column
                    .meta_data
                    .ok_or_else(|| unsupported("a column without plain metadata"))?;
                columns.push(ColumnChunkMetaData {
                    physical_type: metadata.type_,
                    codec: metadata.codec,
                    data_page_offset: metadata.data_page_offset,
                    dictionary_page_offset: metadata.dictionary_page_offset,
                    compressed_size: metadata.total_compressed_size,
                });
            }
            row_groups.push(RowGroupMetaData {
                num_rows: group.num_rows,
                columns,
            });
        }
        Ok(Self {
            num_rows: raw.num_rows,
            key_value_metadata: raw.key_value_metadata,
            row_groups,
        })
    }
}

impl RowGroupMetaData {
    pub fn num_rows(&self) -> i64 {
        self.num_rows
    }

    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// Leaf columns in schema order.
    pub fn columns(&self) -> &[ColumnChunkMetaData] {
        &self.columns
    }

    pub fn column(&self, index: usize) -> &ColumnChunkMetaData {
        &self.columns[index]
    }
}

impl ColumnChunkMetaData {
    pub fn data_page_offset(&self) -> i64 {
        self.data_page_offset
    }

    /// Size of all pages with their headers.
    pub fn compressed_size(&self) -> i64 {
        self.compressed_size
    }

    /// File positions of the first page and of the byte after the last page.
    pub(crate) fn range(&self) -> Result<(u64, u64)> {
        // Some writers store zero, or the first data page, for a missing dictionary page.
        let start = self
            .dictionary_page_offset
            .filter(|&offset| offset > 0 && offset < self.data_page_offset)
            .unwrap_or(self.data_page_offset);
        let start = u64::try_from(start).ok();
        let length = u64::try_from(self.compressed_size).ok();
        start
            .zip(length)
            .and_then(|(start, length)| Some((start, start.checked_add(length)?)))
            .ok_or_else(|| invalid("a column has a negative or oversized position"))
    }
}

/// Checks that the column chunks fit into the `length` bytes from file position `start`.
///
/// Chunks that are larger than their file, or that share pages, could otherwise make a small file
/// claim any amount of memory and work.
pub(crate) fn check_chunks(groups: &[RowGroupMetaData], start: u64, length: u64) -> Result<()> {
    let mut left = length;
    for chunk in groups.iter().flat_map(|group| &group.columns) {
        let (first, end) = chunk.range()?;
        let fits = first >= start && end - start <= length;
        left = left
            .checked_sub(end - first)
            .filter(|_| fits)
            .ok_or_else(|| invalid("the column chunks do not fit into the file"))?;
    }
    Ok(())
}

pub(crate) fn read_footer<R: Read + Seek>(
    source: &mut FileSource<R>,
) -> Result<format::FileMetaData> {
    let length = source.length();
    let trailer_start = length
        .checked_sub(TRAILER_BYTES as u64)
        .filter(|&start| start >= MAGIC.len() as u64)
        .ok_or_else(|| invalid("the file is too short"))?;
    let trailer = source.read_at(trailer_start, TRAILER_BYTES)?;
    let ([footer_length, magic], _) = trailer.as_chunks::<4>() else {
        return Err(truncated("the footer"));
    };
    if magic == ENCRYPTED_MAGIC {
        return Err(unsupported("an encrypted footer"));
    }
    if magic != MAGIC {
        return Err(invalid("the file does not end with the Parquet marker"));
    }
    let footer_length = u32::from_le_bytes(*footer_length) as usize;
    if footer_length > MAXIMUM_FOOTER_BYTES {
        return Err(invalid(format!("a footer of {footer_length} bytes")));
    }
    let footer_start = trailer_start
        .checked_sub(footer_length as u64)
        .ok_or_else(|| truncated("the footer"))?;
    let footer = source.read_at(footer_start, footer_length)?;
    let mut protocol = BoundedCompactProtocol::permissive(&footer);
    Ok(format::FileMetaData::read_from_in_protocol(&mut protocol)?)
}
